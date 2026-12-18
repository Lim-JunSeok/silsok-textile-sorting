"""E-039 배포 모델의 OOF·확률 보정·판정 보류 기준·전체 데이터 적합. 산출물: reports/deploy_v1/

새 모델 연구가 아니다. configs/deploy_v1.toml의 다섯 조합(이미 평가한 고정 설정)에 대해

  1) 공통 Fold의 Outer OOF(5회 적합)와 Inner OOF(Outer Fold마다 3회 적합)를 만든다. Inner OOF는 Outer 평가 행을 보지 않는다.
  2) Temperature Scaling: 평가용 T_k는 Fold k의 Inner OOF로, 배포용 T는 Outer OOF 전체로 적합한다.
  3) 판정 보류 임계값(acc95, cov80): 평가는 Inner OOF로 정해 Outer 평가 행에 적용, 배포용은 Outer OOF 전체로 정한다.
  4) 전체 데이터 적합(원단만 / 원단 + 추가 학습용 의류 6벌)과 그 모델의 의류·재측정·점검 행 예측(배포 코드 대조용 기준값).

전체 데이터로 적합한 모델의 학습 행 예측은 OOF가 아니다. OOF 파일에는 넣지 않는다.
실행: python scripts/build_deploy_artifacts.py --device cuda:0     (단위별 체크포인트, 다시 실행하면 이어서 한다)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from silsok import config, external, phase2
from silsok import features as ft
from silsok.experiment import git_commit
from silsok.metrics import group_bootstrap_ci
from silsok.source_verify import sha256_file

sys.path.insert(0, str(config.PROJECT_ROOT / 'deploy'))
import silsok_spectral as dep                                       # noqa: E402
from silsok_spectral import predictor as dep_pred                    # noqa: E402

CFG_FILE = config.CONFIG_DIR / 'deploy_v1.toml'
OUT = config.REPORTS_DIR / 'deploy_v1'
CACHE = OUT / 'cache'
ART = OUT / 'package_artifacts'
MODEL_KEY = {'tabicl': 'tabicl', 'lightgbm': 'lightgbm'}


def load_cfg() -> dict:
    with CFG_FILE.open('rb') as f:
        return tomllib.load(f)


# ----------------------------------------------------------------------------- 보정·보류

def nll(P, y) -> float:
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean())


def fit_temperature(P, y, bounds) -> float:
    r = minimize_scalar(lambda lt: nll(dep_pred.apply_temperature(P, np.exp(lt)), y), bounds=tuple(bounds), method='bounded',
                        options={'xatol': 1e-6})
    return float(np.exp(r.x))


def ece(P, y, n_bins: int = 10) -> float:
    conf, correct = P.max(axis=1), P.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    out = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def brier(P, y) -> float:
    Y = np.eye(P.shape[1])[y]
    return float(((P - Y) ** 2).sum(axis=1).mean())


def fit_threshold(score, correct, rule: str, ab: dict) -> tuple[float, bool]:
    """D-061의 규칙(scripts/run_selective_prediction.py와 같은 정의). 수락 조건은 score >= 임계값."""
    if rule == 'cov80':
        return float(np.quantile(score, 1 - ab['coverage_goal'])), True
    order = np.argsort(-score, kind='stable')
    s, c = score[order], correct[order].astype(float)
    last = np.r_[s[1:] != s[:-1], True]
    n_acc = np.flatnonzero(last) + 1
    acc = np.cumsum(c)[last] / n_acc
    ok = acc >= ab['target_accuracy']
    if ok.any():
        return float(s[last][np.flatnonzero(ok)[-1]]), True
    wide = n_acc >= ab['min_coverage_fallback'] * len(s)
    i = np.flatnonzero(wide)[np.argmax(acc[wide])]
    return float(s[last][i]), False


# ----------------------------------------------------------------------------- 교차검증

def fit_predict(key, feature, src_train, y_train, srcs_eval, n_cls, device):
    fb = ft.FeatureBuilder(feature).fit(src_train)
    model = phase2.fit_model(key, fb.transform(src_train), y_train, device)
    return [phase2.proba(model, fb.transform(s), n_cls) for s in srcs_eval], fb, model


def run_cv(model_id: str, mcfg: dict, ctx: phase2.Context, device: str) -> dict:
    """Outer OOF, Inner OOF, Fold 모델의 재측정 예측(그 MASTER가 학습에 없던 Fold). 체크포인트: cache/<model>__<target>__cv.npz"""
    stem = CACHE / f'{model_id}__{ctx.target}__cv'
    if stem.with_suffix('.npz').exists():
        return dict(np.load(stem.with_suffix('.npz'), allow_pickle=False))
    key, feature, n, K = MODEL_KEY[mcfg['backend']], mcfg['feature'], len(ctx.y), ctx.n_cls
    P_outer = np.full((n, K), np.nan)
    P_inner = np.full((config.N_OUTER_FOLDS, n, K), np.nan)        # [k]는 Outer Fold k의 학습 행에만 값이 있다
    inner_fold = np.full((config.N_OUTER_FOLDS, n), -1, dtype=np.int8)
    P_rep = np.full((len(ctx.rep), K), np.nan)
    t0 = time.time()
    for k, (train, test) in ctx.outer.items():
        rep_here = np.flatnonzero(ctx.data.outer_fold[ctx.rep_row] == k)
        assert not set(ctx.rep['split_group_id'].to_numpy()[rep_here]) & set(ctx.data.groups[train])
        evals = [ctx.src.take(test)] + ([ctx.rep_src.take(rep_here)] if len(rep_here) else [])
        out, _, _ = fit_predict(key, feature, ctx.src.take(train), ctx.y[train], evals, K, device)
        P_outer[test] = out[0]
        if len(rep_here):
            P_rep[rep_here] = out[1]
        for j, fit, val in ctx.inner(k):
            assert not set(ctx.data.groups[np.r_[fit, val]]) & set(ctx.data.groups[test])     # Outer 평가 그룹은 Inner에 없다
            (p,), _, _ = fit_predict(key, feature, ctx.src.take(fit), ctx.y[fit], [ctx.src.take(val)], K, device)
            P_inner[k, val], inner_fold[k, val] = p, j
        assert np.isfinite(P_inner[k, train]).all() and np.isnan(P_inner[k, test]).all()
        print(f'[{model_id} {ctx.target}] outer {k} 완료 ({time.time() - t0:.0f}s)', flush=True)
    assert np.isfinite(P_outer).all() and np.isfinite(P_rep).all()
    arrays = {'P_outer': P_outer, 'P_inner': P_inner, 'inner_fold': inner_fold, 'P_rep': P_rep, 'seconds': np.array(time.time() - t0)}
    phase2.atomic_write(stem.with_suffix('.npz'), lambda t: np.savez_compressed(open(t, 'wb'), **arrays))
    return arrays


def evaluate(model_id: str, ctx: phase2.Context, cv: dict, cfg: dict) -> tuple[dict, dict]:
    """지표(보정 전후, 보류)와 배포용 보정·보류 값."""
    y, K, ab, bounds = ctx.y, ctx.n_cls, cfg['abstain'], cfg['calibration']['log_t_bounds']
    P = cv['P_outer']
    pred = P.argmax(axis=1)
    labels = list(range(K))
    rec = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    yl, pl = np.array(ctx.classes)[y], np.array(ctx.classes)[pred]
    boot = group_bootstrap_ci(yl, pl, ctx.data.groups, ctx.classes, n_boot=1000)
    m = {'model_id': model_id, 'target': ctx.target, 'n_samples': len(y), 'n_masters': len(set(ctx.data.groups)),
         'accuracy': float(accuracy_score(y, pred)),
         'macro_precision': float(precision_score(y, pred, labels=labels, average='macro', zero_division=0)),
         'macro_recall': float(recall_score(y, pred, labels=labels, average='macro', zero_division=0)),
         'macro_f1': float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)),
         'macro_f1_ci_low': boot['macro_f1_ci_low'], 'macro_f1_ci_high': boot['macro_f1_ci_high'],
         'worst_class_recall': float(rec.min()), 'worst_class': ctx.classes[int(rec.argmin())],
         **{f'recall_{c}': float(v) for c, v in zip(ctx.classes, rec)}}
    # 엄밀한 보정 평가: Fold k의 T와 임계값은 그 Fold의 Inner OOF로만 정한다
    P_cal = np.empty_like(P)
    T_fold, accept = [], {r: np.zeros(len(y), dtype=bool) for r in ab['rules']}
    for k, (train, test) in ctx.outer.items():
        Pi = cv['P_inner'][k][train]
        T = fit_temperature(Pi, y[train], bounds)
        T_fold.append(T)
        P_cal[test] = dep_pred.apply_temperature(P[test], T)
        Pi_cal = dep_pred.apply_temperature(Pi, T)
        for r in ab['rules']:
            thr, _ = fit_threshold(Pi_cal.max(axis=1), Pi_cal.argmax(axis=1) == y[train], r, ab)
            accept[r][test] = P_cal[test].max(axis=1) >= thr
    assert (P_cal.argmax(axis=1) == pred).all()
    m.update({'nll_before': nll(P, y), 'nll_after': nll(P_cal, y), 'ece_before': ece(P, y), 'ece_after': ece(P_cal, y),
              'brier_before': brier(P, y), 'brier_after': brier(P_cal, y),
              'temperature_fold_min': float(min(T_fold)), 'temperature_fold_max': float(max(T_fold))})
    correct = pred == y
    for r in ab['rules']:
        a = accept[r]
        m[f'{r}_coverage'] = float(a.mean())
        m[f'{r}_selective_accuracy'] = float(correct[a].mean()) if a.any() else float('nan')
        m[f'{r}_errors_caught'] = float((~a & ~correct).sum() / max(1, (~correct).sum()))
    # 배포용: Outer OOF 전체
    T_dep = fit_temperature(P, y, bounds)
    Pd = dep_pred.apply_temperature(P, T_dep)
    thr = {}
    for r in ab['rules']:
        t, met = fit_threshold(Pd.max(axis=1), correct, r, ab)
        thr[r] = {'threshold': t, 'target_met': bool(met), 'oof_coverage': float((Pd.max(axis=1) >= t).mean()),
                  'oof_selective_accuracy': float(correct[Pd.max(axis=1) >= t].mean())}
    m['temperature_deployed'] = T_dep
    deploy = {'temperature': T_dep, 'temperature_per_fold_inner': T_fold, 'thresholds': thr, 'P_outer_calibrated_strict': P_cal,
              'confusion': confusion_matrix(y, pred, labels=labels)}
    return m, deploy


# ----------------------------------------------------------------------------- 전체 데이터 적합

def reference_table(ctx: phase2.Context) -> pd.DataFrame:
    """배포 패키지의 학습 참조 데이터. 원단 1,678행 + 추가 학습용 의류 30행. 반사율(배치별 White)과 그 행의 White − Dark."""
    d = ctx.data
    s = external.fabric_data('major3', 'per_batch')
    assert (s.sample_id == d.sample_id).all()
    major = external.fabric_data('major3', 'per_batch').y_label
    minor = d.minor5
    fab = pd.DataFrame({'sample_id': d.sample_id, 'group_id': d.groups, 'source': 'fabric', 'label_major3': major, 'label_minor5': minor,
                        'calibration_batch_no': d.batch})
    adapt = np.isin(ctx.gar['group_id'], phase2.garment_split()['adapt'])
    g = ctx.gar[adapt]
    gar = pd.DataFrame({'sample_id': g['sample_id'].to_numpy(), 'group_id': g['group_id'].to_numpy(), 'source': 'garment_adapt',
                        'label_major3': g['label_major3'].to_numpy(), 'label_minor5': g['label_minor5'].to_numpy(),
                        'calibration_batch_no': g['calibration_batch_no'].to_numpy().astype(int)})
    refl = np.vstack([ctx.src.refl, ctx.gar_src.refl[adapt]])
    wmd = np.vstack([ctx.src.wmd, ctx.gar_src.wmd[adapt]])
    out = pd.concat([fab, gar], ignore_index=True)
    for i, w in enumerate(config.WAVELENGTHS):
        out[f'refl_{w}'] = refl[:, i]
    for i, w in enumerate(config.WAVELENGTHS):
        out[f'wmd_{w}'] = wmd[:, i]
    return out


def probe_rows(ctx: phase2.Context) -> np.ndarray:
    """배포 코드 대조용 원단 점검 행: MASTER마다 첫 시료 하나(52행). 학습 행이므로 성능이 아니라 일치 여부만 본다."""
    _, first = np.unique(ctx.data.groups, return_index=True)
    return np.sort(first)


def full_fit(model_id: str, mcfg: dict, scope: str, ctx: phase2.Context, device: str, cfg: dict) -> dict:
    """연구 코드(FeatureBuilder + phase2.fit_model)로 전체 데이터에 적합한다. 배포 코드는 같은 결과를 내야 한다."""
    key, feature, K = MODEL_KEY[mcfg['backend']], mcfg['feature'], ctx.n_cls
    adapt = np.isin(ctx.gar['group_id'], phase2.garment_split()['adapt'])
    if scope == 'fabric':
        src, y = ctx.src, ctx.y
    else:
        gy = np.array([ctx.classes.index(v) for v in ctx.gar[f'label_{ctx.target}'].to_numpy()[adapt]])
        src, y = ft.concat_sources(ctx.src, ctx.gar_src.take(adapt)), np.r_[ctx.y, gy]
    probe = probe_rows(ctx)
    t0 = time.time()
    (Pg, Pr, Pp), fb, model = fit_predict(key, feature, src, y, [ctx.gar_src, ctx.rep_src, ctx.src.take(probe)], K, device)
    out = {'P_gar': Pg, 'P_rep': Pr, 'P_probe': Pp, 'probe_rows': probe, 'fit_predict_seconds': time.time() - t0, 'n_train': len(y),
           'base_min': ft.base_signal(src, fb.spec.base).min(axis=0), 'base_max': ft.base_signal(src, fb.spec.base).max(axis=0)}
    adir = ART / 'models' / model_id / scope / ctx.target
    adir.mkdir(parents=True, exist_ok=True)
    if mcfg['backend'] == 'lightgbm':
        model.booster_.save_model(str(adir / 'model.txt'))
        out['backend_params'] = {k: v for k, v in model.get_params().items() if k not in ('n_jobs', 'verbose')}
        import lightgbm
        chk = np.asarray(lightgbm.Booster(model_file=str(adir / 'model.txt')).predict(np.asarray(fb.transform(ctx.gar_src), dtype=np.float32)))
        out['save_reload_max_abs_diff'] = float(np.abs(chk - Pg).max())
    else:
        drop = ('device', 'model_path', 'allow_auto_download', 'verbose', 'disk_offload_dir', 'n_jobs')
        out['backend_params'] = {k: v for k, v in model.get_params().items() if k not in drop}
    return out


# ----------------------------------------------------------------------------- 실행

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--models', nargs='*', default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    CACHE.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    import lightgbm, sklearn, tabicl, torch                          # noqa: E401
    versions = {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
                'torch': torch.__version__, 'tabicl': tabicl.__version__ if hasattr(tabicl, '__version__') else '2.2.1', 'lightgbm': lightgbm.__version__}
    ckpt = next((config.PROJECT_ROOT / '.model-cache').rglob(cfg.get('tabicl_checkpoint', 'tabicl-classifier-v2-20260212.ckpt')))
    metrics, garments, confusions, calib = [], [], [], {}
    ref_written = False
    for target in cfg['targets']:
        ctx = phase2.Context(target)
        gar = ctx.gar
        split = phase2.garment_split()
        role = np.where(np.isin(gar['group_id'], split['adapt']), 'garment_adapt', 'garment_test')
        if not ref_written:
            ref = reference_table(ctx)
            ref.to_csv(OUT / 'train_reference.csv', index=False, encoding='utf-8')
            ref_written = True
        for model_id, mcfg in cfg['models'].items():
            if args.models and model_id not in args.models:
                continue
            cv = run_cv(model_id, mcfg, ctx, args.device)
            m, d = evaluate(model_id, ctx, cv, cfg)
            m.update({'feature': mcfg['feature'], 'backend': mcfg['backend'], 'cv_seconds': float(cv['seconds']),
                      'remeasured_correct_of_10_fold_models': int((cv['P_rep'].argmax(axis=1) ==
                                                                   np.array([ctx.classes.index(v) for v in ctx.rep[f'label_{target}']])).sum())})
            np.savez_compressed(CACHE / f'{model_id}__{target}__calibrated.npz', P_outer_calibrated_strict=d['P_outer_calibrated_strict'])
            for i, c in enumerate(ctx.classes):
                confusions += [{'model_id': model_id, 'target': target, 'true': c, 'predicted': c2, 'count': int(d['confusion'][i, j])}
                               for j, c2 in enumerate(ctx.classes)]
            for scope, scfg in cfg['train_scopes'].items():
                stem = CACHE / f'{model_id}__{scope}__{target}__full'
                if stem.with_suffix('.npz').exists() and (ART / 'models' / model_id / scope / target / 'artifact.json').exists():
                    full = dict(np.load(stem.with_suffix('.npz'), allow_pickle=True))
                    full['backend_params'] = json.loads(str(full['backend_params_json']))
                else:
                    full = full_fit(model_id, mcfg, scope, ctx, args.device, cfg)
                    np.savez_compressed(stem.with_suffix('.npz'), **{k: v for k, v in full.items() if k != 'backend_params'},
                                        backend_params_json=np.array(json.dumps(full['backend_params'], default=str)))
                # 배포 코드와 같은 함수로 학습 행의 내용 해시를 계산한다
                rsub = ref[ref['source'].isin(scfg['sources'])]
                refd = {'sample_id': rsub['sample_id'].tolist(), 'refl': rsub[[f'refl_{w}' for w in config.WAVELENGTHS]].to_numpy(float),
                        'wmd': rsub[[f'wmd_{w}' for w in config.WAVELENGTHS]].to_numpy(float),
                        f'label_{target}': rsub[f'label_{target}'].tolist()}
                assert len(rsub) == int(full['n_train'])
                adir = ART / 'models' / model_id / scope / target
                art = {'model_id': model_id, 'train_scope': scope, 'target': target, 'package_version': cfg['package_version'],
                       'backend': mcfg['backend'], 'feature': mcfg['feature'], 'classes': list(ctx.classes),
                       'label_encoder': {c: i for i, c in enumerate(ctx.classes)}, 'seed': cfg['seed'],
                       'backend_params': json.loads(json.dumps(full['backend_params'], default=str)) if mcfg['backend'] == 'lightgbm' else full['backend_params'],
                       'n_train': int(full['n_train']), 'train_sources': scfg['sources'],
                       'train_content_sha256': dep_pred.reference_content_hash(refd, target),
                       'trained_on': scfg['description'], 'is_cv_fold_model': False,
                       'calibration': {'method': 'temperature', 'temperature': d['temperature'], 'fitted_on': cfg['calibration']['deployed_fit'],
                                       'note': None if scope == 'fabric' else cfg['calibration']['fabric_garment6']},
                       'abstain': {'score': cfg['abstain']['score'], 'default_rule': cfg['abstain']['default_rule'],
                                   'thresholds': {r: v['threshold'] for r, v in d['thresholds'].items()}, 'detail': d['thresholds'],
                                   'fitted_on': '원단 Outer OOF 전체(보정 뒤 최대 확률)',
                                   'warning': '이 임계값은 원단 교차검증 안에서만 목표 정확도를 준다. 실제 의류에서는 통하지 않았다(E-025)'},
                       'train_base_range': {'min': np.asarray(full['base_min']).tolist(), 'max': np.asarray(full['base_max']).tolist()},
                       'cv_reference': {k: m[k] for k in ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'worst_class_recall', 'worst_class')}
                       | {'note': '원단 Outer 5-Fold OOF(Fold 모델)의 값. 이 전체 데이터 모델 자체의 독립 평가는 없다'},
                       'library_versions': versions, 'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                       'git_commit': git_commit()}
                if mcfg['backend'] == 'lightgbm':
                    art['model_file'] = 'model.txt'
                    art['model_file_sha256'] = sha256_file(adir / 'model.txt')
                    art['save_reload_max_abs_diff'] = float(full['save_reload_max_abs_diff'])
                external.write_json(adir / 'artifact.json', art)
                # 의류 예측(탐색적). 조각 → 벌 단위 평균
                Pg = np.asarray(full['P_gar'], dtype=float)
                Pg_cal = dep_pred.apply_temperature(Pg / Pg.sum(axis=1, keepdims=True), d['temperature'])
                order, G = external.garment_level(Pg_cal, gar['group_id'].to_numpy())
                truth = gar.groupby('group_id')[f'label_{target}'].first()
                for gi, gid in enumerate(order):
                    in_train = scope == 'fabric_garment6' and gid in split['adapt']
                    garments.append({'model_id': model_id, 'train_scope': scope, 'target': target, 'garment_id': gid,
                                     'data_role': 'garment_adapt' if gid in split['adapt'] else 'garment_test', 'in_training_data': in_train,
                                     'y_true': truth[gid], 'y_pred': ctx.classes[int(G[gi].argmax())], 'correct': truth[gid] == ctx.classes[int(G[gi].argmax())],
                                     **{f'p_{c}': float(G[gi, j]) for j, c in enumerate(ctx.classes)}})
                test = np.array([g['data_role'] == 'garment_test' for g in garments[-len(order):]])
                corr = np.array([g['correct'] for g in garments[-len(order):]])
                m[f'garments_test8_correct__{scope}'] = int(corr[test].sum())
                if scope == 'fabric':
                    m['garments_all14_correct__fabric'] = int(corr.sum())
                    rep_y = np.array([ctx.classes.index(v) for v in ctx.rep[f'label_{target}']])
                    m['full_fit_seconds__fabric'] = float(full['fit_predict_seconds'])
            calib[f'{model_id}/{target}'] = {'temperature_deployed': d['temperature'], 'temperature_per_fold_inner': d['temperature_per_fold_inner'],
                                             'thresholds': d['thresholds']}
            metrics.append(m)
            print(f"[{model_id} {target}] macro F1 {m['macro_f1']:.3f} acc {m['accuracy']:.3f} T {d['temperature']:.3f} "
                  f"ECE {m['ece_before']:.3f}->{m['ece_after']:.3f}", flush=True)
    pd.DataFrame(metrics).to_csv(OUT / 'DEPLOY_CV_METRICS.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(confusions).to_csv(OUT / 'DEPLOY_CV_CONFUSION.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(garments).to_csv(OUT / 'DEPLOY_GARMENT_PREDICTIONS.csv', index=False, encoding='utf-8-sig')
    external.write_json(OUT / 'calibration.json', calib)
    # 레지스트리
    common = ft.common_wmd()
    reg = {'package_version': cfg['package_version'], 'experiment_id': cfg['experiment_id'], 'wavelengths': list(config.WAVELENGTHS),
           'chips': {k: list(v) for k, v in config.SENSOR_DEVICE.items()},
           'targets': {t: {'classes': list(c), 'display': [dep.constants.DISPLAY[x] for x in c], 'display_ko': [dep.constants.DISPLAY_KO[x] for x in c]}
                       for t, c in config.TARGETS.items()},
           'major3_of_minor5': dict(config.MAJOR3_FROM_MINOR5),
           'common_white_minus_dark': common.tolist(),
           'common_white_definition': '학습 데이터 1~4차 Calibration의 (White − Dark) Raw 카운트 평균. 5차(의류·재측정)는 넣지 않았다',
           'input_kinds': list(dep.INPUT_KINDS),
           'train_scopes': cfg['train_scopes'],
           'tabicl': {'checkpoint': f'checkpoints/{ckpt.name}', 'checkpoint_sha256': sha256_file(ckpt), 'checkpoint_bytes': ckpt.stat().st_size,
                      'source': 'https://huggingface.co/jingang/TabICL', 'license': 'BSD-3-Clause'},
           'models': {k: {**v, 'device': 'CPU 또는 CUDA GPU' if v['backend'] == 'tabicl' else 'CPU',
                          'train_scopes': list(cfg['train_scopes']), 'targets': cfg['targets']} for k, v in cfg['models'].items()},
           'hierarchical': cfg['hierarchical'], 'library_versions': versions, 'git_commit': git_commit(),
           'config_sha256': sha256_file(CFG_FILE)}
    external.write_json(ART / 'models' / 'registry.json', reg)
    cw = pd.read_csv(config.DERIVED_DIR / 'v2' / 'calibration_references.csv')
    cw = cw[cw['role'] == 'measurement_batch'].assign(batch_no=lambda x: x['batch_no'].astype(int))
    cw[['batch_no', 'calibration_id', 'created_utc', 'wavelength', 'dark_raw', 'white_raw', 'white_minus_dark']].to_csv(
        OUT / 'calibration_batches.csv', index=False, encoding='utf-8')
    pd.DataFrame({'wavelength': config.WAVELENGTHS, 'common_white_minus_dark': common}).to_csv(OUT / 'common_white_reference.csv', index=False)
    external.write_json(OUT / 'build_manifest.json', {
        'experiment_id': 'E-039', 'git_commit': git_commit(), 'config_sha256': sha256_file(CFG_FILE), 'device': args.device,
        'folds_sha256': sha256_file(config.SPLITS_DIR / 'folds_v1_master.csv'), 'library_versions': versions,
        'train_reference_sha256': sha256_file(OUT / 'train_reference.csv'), 'garment_label_version': external.DEFAULT_GARMENT_LABEL_VERSION,
        'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')})
    print(pd.DataFrame(metrics)[['model_id', 'target', 'accuracy', 'macro_f1', 'worst_class_recall', 'ece_before', 'ece_after', 'acc95_coverage',
                                 'acc95_selective_accuracy']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
