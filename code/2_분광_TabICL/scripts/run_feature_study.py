"""E-020 전처리·특징 공학 비교, E-021 파장·칩 Ablation. 산출물: reports/feature_study_v1/

고정 설정 모델(선택 없음)로 기존 Outer 5-Fold(MASTER 그룹)를 한 번씩 평가한다. 외부 Fold 점수를 그대로 보여 주는 **기술용** 결과다.
여기서 최댓값을 골라 "성능"이라고 보고하면 낙관적이다(E-002 선별과 같은 성격).

모델(고정): 로지스틱 회귀(StandardScaler, C=1) / LDA(StandardScaler, Ledoit-Wolf 수축) / LightGBM 기본값 / TabICL 기본값. 시드 0.
표현: silsok.features 의 "<기준 신호>|<변환>[@<채널 부분집합>]".

조합마다 계산하는 것
  cv            Outer 5-Fold 예측 → Macro F1(전체, Fold 평균±SD), Accuracy, Balanced Accuracy, 클래스별 재현율
  white_swap    평가 시료만 다른 배치의 White로 나눈 것처럼 바꿨을 때 예측이 바뀌는 비율(E-006 D2 방식). 학습은 그대로.
  chip_stress   평가 시료에 칩별 배율 exp(N(0, 0.05))를 걸었을 때(놓임새 변화 모사, E-009의 22-28 규모) 예측 변화·정확도
  nylon_holdout 한 배치의 나일론 MASTER를 전부 빼고 학습했을 때 그 시료를 나일론(대분류에서는 단일 합성)으로 부르는 비율(E-006 B 방식)
  repro         재현성 원단 10개: 그 MASTER가 학습에 없던 Outer Fold 모델의 기존 측정 예측 대 재측정 예측(기술용. 선택에 쓰지 않는다)
  adapt         의류 추가 학습용 6벌(G1,G2,G6,G9,G11,G13)만 사용: 원단만으로 학습해 6벌 예측 / 원단+5벌로 학습해 남은 1벌 예측(LOGO-6)

의류 시험용 8벌(G3,G4,G5,G7,G8,G10,G12,G14)은 읽자마자 버리고 어떤 계산에도 쓰지 않는다.
모델 입력은 분광 특징뿐이다. MASTER·배치 번호·라벨·혼용률은 입력이 아니다(배치 번호는 그 행의 White 기준값을 찾는 데만 쓴다).
"""
from __future__ import annotations

import argparse
import json
import time
import tomllib

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from silsok import config, external
from silsok import features as ft
from silsok.experiment import Data, git_commit
from silsok.metrics import compute_metrics, per_fold_summary
from silsok.robust_pipeline import fit_model, proba
from silsok.splits import inner_splits, outer_splits

OUT = config.REPORTS_DIR / 'feature_study_v1'
CACHE = OUT / 'cache'
MODEL_KEYS = ('logreg', 'lda', 'lightgbm', 'tabicl')
TARGETS = ('major3', 'minor5')
CHIP_SD, N_STRESS = 0.05, 3
PROTOCOL = tomllib.loads((config.CONFIG_DIR / 'garment_adaptation_protocol_v2.toml').read_text(encoding='utf-8'))
ADAPT, TEST_GARMENTS = tuple(PROTOCOL['primary_split']['adapt']), frozenset(PROTOCOL['primary_split']['test'])

# ---- E-020: 전체 18채널에서의 표현 격자(결과를 보기 전에 고정) -------------------------------------------------
_T_COMMON = ('identity', 'log', 'snv', 'msc', 'l1', 'l2', 'clr', 'diff', 'slope_norm', 'adj_logratio', 'pair_logratio',
             'region_slope', 'chip_norm', 'chip_norm_log', 'chip_ratio', 'chip_norm_log+chip_ratio')
GRID = ([f'{b}|{t}' for b in ('refl_batch', 'refl_common') for t in _T_COMMON + ('absorbance',)]
        + [f'raw_dark|{t}' for t in ('identity', 'snv', 'l2', 'chip_norm', 'chip_norm_log')] + ['raw|identity'])
# ---- E-021: 채널 부분집합 ---------------------------------------------------------------------------------------
_SUBSETS = [s for s in ft.SUBSETS if s != 'all18']
ABLATION = ([f'{b}|{t}@{s}' for b in ('refl_batch', 'refl_common') for t in ('identity', 'l2') for s in _SUBSETS]
            + [f'{b}|brightness' for b in ('refl_batch', 'refl_common')] + [f'{b}|brightness@vis12' for b in ('refl_batch', 'refl_common')])


def adapt_garments() -> pd.DataFrame:
    """추가 학습용 6벌만 돌려준다. 시험용 8벌은 여기서 버린다."""
    g = external.load_garments()
    g = g[g['group_id'].isin(ADAPT)].reset_index(drop=True)
    assert set(g['group_id']) == set(ADAPT) and not set(g['group_id']) & TEST_GARMENTS and len(g) == 30
    assert g['label_confirmed'].all()
    return g


class Context:
    """한 목표에 대한 공용 입력(원단, 재현성, 추가 학습용 의류)."""

    def __init__(self, target: str):
        self.target = target
        self.data = Data(target)
        self.src = ft.source_from_data(self.data)
        self.classes, self.n_cls = self.data.classes, len(self.data.classes)
        self.wmd = external.white_minus_dark_v2()
        self.rep = external.load_reproducibility_checked()
        self.rep_src = ft.source_from_frame(self.rep)
        row_of = {s: i for i, s in enumerate(self.data.sample_id)}
        self.rep_row = np.array([row_of[s] for s in self.rep['sample_id']])
        gar = adapt_garments()
        self.gar, self.gar_src = gar, ft.source_from_frame(gar)
        self.gar_y = np.array([self.classes.index(v) for v in gar[f'label_{target}']])
        self.gar_gid = gar['group_id'].to_numpy()


def evaluate(ctx: Context, feature: str, model_key: str, device: str) -> dict:
    data, src, y, n_cls = ctx.data, ctx.src, ctx.data.y, ctx.n_cls
    t0 = time.time()
    rng = np.random.default_rng(0)
    pred = np.full(len(y), -1)
    p_true = np.full(len(y), np.nan)
    swap_changed = {t: [] for t in (1, 2, 3, 4)}
    swap_correct = {t: [] for t in (1, 2, 3, 4)}
    stress_changed, stress_correct, base_correct_all = [], [], []
    repro_rows = []
    for k, train, test in outer_splits(data.groups, data.folds):
        fb = ft.FeatureBuilder(feature).fit(src.take(train))
        model = fit_model(model_key, fb.transform(src.take(train)), y[train], device)
        s_test = src.take(test)
        parts = [s_test] + [ft.swap_white(s_test, ctx.wmd.loc[t].to_numpy()) for t in (1, 2, 3, 4)] \
            + [ft.perturb_chip_gain(s_test, CHIP_SD, rng) for _ in range(N_STRESS)]
        rep_here = np.flatnonzero(data.outer_fold[ctx.rep_row] == k)
        if len(rep_here):
            assert not set(ctx.rep['split_group_id'].to_numpy()[rep_here]) & set(data.groups[train])
            parts.append(ctx.rep_src.take(rep_here))
        P = proba(model, fb.transform(ft.concat_sources(*parts)), n_cls)
        n = len(test)
        base = P[:n].argmax(axis=1)
        pred[test], p_true[test] = base, P[:n][np.arange(n), y[test]]
        for i, t in enumerate((1, 2, 3, 4)):
            other = data.batch[test] != t
            alt = P[(i + 1) * n:(i + 2) * n].argmax(axis=1)
            swap_changed[t].append((alt != base)[other]); swap_correct[t].append((alt == y[test])[other])
        for i in range(N_STRESS):
            alt = P[(5 + i) * n:(6 + i) * n].argmax(axis=1)
            stress_changed.append(alt != base); stress_correct.append(alt == y[test])
        base_correct_all.append(base == y[test])
        if len(rep_here):
            Pr = P[(5 + N_STRESS) * n:]
            for j, i in enumerate(rep_here):
                r = ctx.rep_row[i]
                repro_rows.append({'physical_id': ctx.rep['physical_id'].iloc[i], 'y_true': data.y_label[r],
                                   'pred_original': ctx.classes[pred[r]], 'pred_remeasured': ctx.classes[Pr[j].argmax()],
                                   'p_true_original': float(p_true[r]), 'p_true_remeasured': float(Pr[j][y[r]])})
    y_pred = np.array(ctx.classes)[pred]
    m = compute_metrics(data.y_label, y_pred, ctx.classes, data.groups)
    m.pop('per_master_accuracy')
    pf = per_fold_summary(data.y_label, y_pred, data.outer_fold, ctx.classes)
    cat = lambda v: np.concatenate(v)  # noqa: E731
    rec = {'feature': feature, 'model': model_key, 'target': ctx.target, 'n_features': int(len(ft.FeatureBuilder(feature).feature_names())),
           'cv': {**{k: m[k] for k in ('macro_f1', 'accuracy', 'balanced_accuracy', 'master_weighted_macro_f1', 'master_accuracy_min',
                                       'masters_below_50pct', 'recall')},
                  'macro_f1_fold_mean': pf['macro_f1_mean'], 'macro_f1_fold_sd': pf['macro_f1_sd'],
                  'fold_macro_f1': [f['macro_f1'] for f in pf['folds']], 'mean_p_true': float(np.nanmean(p_true))},
           'pred': pred.tolist(),
           'white_swap': {'changed_rate_mean': float(np.mean([cat(v).mean() for v in swap_changed.values()])),
                          'accuracy_after_mean': float(np.mean([cat(v).mean() for v in swap_correct.values()])),
                          'changed_rate_by_batch': {str(t): float(cat(v).mean()) for t, v in swap_changed.items()}},
           'chip_stress': {'sd': CHIP_SD, 'n_draws': N_STRESS, 'changed_rate': float(cat(stress_changed).mean()),
                           'accuracy_after': float(cat(stress_correct).mean()), 'accuracy_before': float(cat(base_correct_all).mean())},
           'repro': repro_rows}
    rec['chip_stress']['accuracy_retained'] = rec['chip_stress']['accuracy_after'] / max(rec['chip_stress']['accuracy_before'], 1e-9)

    # 나일론 배치 제외(E-006 B)
    truth = ctx.classes.index('nylon' if ctx.target == 'minor5' else 'synthetic')
    rec['nylon_holdout'] = {}
    for b in (2, 3):
        held = (data.minor5 == 'nylon') & (data.batch == b)
        tr, te = np.flatnonzero(~held), np.flatnonzero(held)
        fb = ft.FeatureBuilder(feature).fit(src.take(tr))
        P = proba(fit_model(model_key, fb.transform(src.take(tr)), y[tr], device), fb.transform(src.take(te)), n_cls)
        share = np.bincount(P.argmax(axis=1), minlength=n_cls) / len(te)
        rec['nylon_holdout'][str(b)] = {'called_true_class': float(share[truth]), 'shares': dict(zip(ctx.classes, map(float, share)))}

    # 추가 학습용 의류 6벌: 원단만 → 6벌, 원단 + 5벌 → 남은 1벌
    gy, gid, gsrc = ctx.gar_y, ctx.gar_gid, ctx.gar_src
    fb = ft.FeatureBuilder(feature).fit(src)
    P0 = proba(fit_model(model_key, fb.transform(src), y, device), fb.transform(gsrc), n_cls)
    P1 = np.zeros_like(P0)
    for g in ADAPT:
        te = gid == g
        both = ft.concat_sources(src, gsrc.take(np.flatnonzero(~te)))
        fb = ft.FeatureBuilder(feature).fit(both)
        P1[te] = proba(fit_model(model_key, fb.transform(both), np.concatenate([y, gy[~te]]), device), fb.transform(gsrc.take(np.flatnonzero(te))), n_cls)

    def gscore(P):
        order, gp = external.garment_level(P, gid)
        gt = np.array([gy[gid == g][0] for g in order])
        return {'garments_correct': int((gp.argmax(axis=1) == gt).sum()), 'n_garments': len(order),
                'piece_accuracy': float((P.argmax(axis=1) == gy).mean()), 'mean_p_true': float(P[np.arange(len(gy)), gy].mean()),
                'garment_pred': {g: ctx.classes[i] for g, i in zip(order, gp.argmax(axis=1))}}
    rec['adapt'] = {'garments': list(ADAPT), 'fabric_only': gscore(P0), 'fabric_plus_adapt_logo6': gscore(P1)}
    rec.update({'seconds': round(time.time() - t0, 1), 'git_commit': git_commit(), **data.provenance})
    return rec


def cache_path(feature: str, model_key: str, target: str):
    safe = feature.replace('|', '__').replace('@', '--').replace('+', 'p')
    return CACHE / f'{safe}___{model_key}___{target}.json'


def run_list(features, models, targets, device, max_minutes) -> bool:
    """남은 조합이 없으면 True."""
    CACHE.mkdir(parents=True, exist_ok=True)
    t_start, ctxs = time.time(), {}
    for target in targets:
        for feature in features:
            for mk in models:
                path = cache_path(feature, mk, target)
                if path.exists():
                    try:                                         # 중간에 끊겨 깨진 캐시는 다시 계산해 덮어쓴다
                        json.loads(path.read_text(encoding='utf-8'))
                        continue
                    except json.JSONDecodeError:
                        pass
                if (time.time() - t_start) / 60 > max_minutes:
                    return False
                ctx = ctxs.setdefault(target, Context(target))
                try:
                    rec = evaluate(ctx, feature, mk, device)
                except Exception as e:                       # 실패도 기록한다(다음 조합으로 진행)
                    rec = {'feature': feature, 'model': mk, 'target': target, 'error': f'{type(e).__name__}: {e}'}
                    print(f'[실패] {feature} {mk} {target}: {rec["error"]}', flush=True)
                path.write_text(json.dumps(rec, ensure_ascii=False), encoding='utf-8')
                if 'cv' in rec:
                    print(f"[완료] {target} {mk:9s} {feature:42s} F1 {rec['cv']['macro_f1']:.3f} swap {rec['white_swap']['changed_rate_mean']:.3f} "
                          f"chip {rec['chip_stress']['changed_rate']:.3f} adapt {rec['adapt']['fabric_only']['garments_correct']}/6 "
                          f"{rec['adapt']['fabric_plus_adapt_logo6']['garments_correct']}/6 ({rec['seconds']}s)", flush=True)
    return True


# ----------------------------------------------------------------------------- 주요 파장 선택(Inner Fold 안)

def forward_selection(device: str, models, k_max: int = 9, k_report=(3, 6, 9)) -> None:
    """Outer Fold마다 학습 그룹의 Inner 3-Fold 점수(LDA, Macro F1)만으로 파장을 하나씩 더해 간다(전진 선택).
    고른 파장 조합을 그 Outer Fold의 평가 행에 한 번 적용한다. 평가 행은 선택에 관여하지 않는다.
    선택 경로는 wavelength_selection_paths.json 에 저장하고, 이미 있으면 다시 고르지 않고 그 경로로 요청한 모델만 평가한다."""
    path_file = OUT / 'wavelength_selection_paths.json'
    saved = json.loads(path_file.read_text(encoding='utf-8')) if path_file.exists() else []
    lookup = {(p['target'], p['base'], p['outer_fold']): p for p in saved}
    rows, paths = [], []
    for target in TARGETS:
        data = Data(target)
        src, y = ft.source_from_data(data), data.y
        labels = list(range(len(data.classes)))
        for base in ('refl_batch', 'refl_common'):
            Xb = ft.base_signal(src, base)
            preds = {(kk, mk): np.full(len(y), -1) for kk in k_report for mk in models}
            for k, train, test in outer_splits(data.groups, data.folds):
                if (target, base, k) in lookup:
                    rec = lookup[(target, base, k)]
                    chosen = [ft.W.index(w) for w in rec['order_nm']]
                else:
                    inner = list(inner_splits(data.groups, data.folds, k))
                    chosen, scores = [], []
                    while len(chosen) < k_max:
                        best = (-1.0, None)
                        for j in range(18):
                            if j in chosen:
                                continue
                            cols = chosen + [j]
                            s = np.mean([f1_score(y[val], fit_model('lda', Xb[fit][:, cols], y[fit], 'cpu').predict(Xb[val][:, cols].astype(np.float32)),
                                                  labels=labels, average='macro', zero_division=0) for _, fit, val in inner])
                            if s > best[0]:
                                best = (s, j)
                        chosen.append(best[1]); scores.append(best[0])
                    rec = {'target': target, 'base': base, 'outer_fold': k, 'order_nm': [ft.W[j] for j in chosen],
                           'inner_macro_f1_path': [round(float(s), 4) for s in scores]}
                paths.append(rec)
                for kk in k_report:
                    cols = sorted(chosen[:kk])
                    for mk in models:
                        model = fit_model(mk, Xb[train][:, cols], y[train], device)
                        preds[(kk, mk)][test] = proba(model, Xb[test][:, cols], len(data.classes)).argmax(axis=1)
                print(f"[선택] {target} {base} fold {k}: {rec['order_nm']}", flush=True)
            for (kk, mk), p in preds.items():
                yp = np.array(data.classes)[p]
                m = compute_metrics(data.y_label, yp, data.classes, data.groups)
                pf = per_fold_summary(data.y_label, yp, data.outer_fold, data.classes)
                rows.append({'target': target, 'base': base, 'n_wavelengths': kk, 'model': mk, 'selector': 'lda_inner3fold_forward',
                             'macro_f1': m['macro_f1'], 'macro_f1_fold_mean': pf['macro_f1_mean'], 'macro_f1_fold_sd': pf['macro_f1_sd'],
                             'accuracy': m['accuracy'], 'balanced_accuracy': m['balanced_accuracy']})
    pd.DataFrame(rows).to_csv(OUT / f"wavelength_selection_results__{'-'.join(models)}.csv", index=False, encoding='utf-8-sig')
    if not path_file.exists():
        path_file.write_text(json.dumps(paths, ensure_ascii=False, indent=1), encoding='utf-8')
        freq = pd.DataFrame([{'target': p['target'], 'base': p['base'], 'wavelength': w, 'rank': r + 1} for p in paths for r, w in enumerate(p['order_nm'])])
        (freq.groupby(['target', 'base', 'wavelength']).agg(times_in_top9=('rank', 'size'), times_in_top3=('rank', lambda v: int((v <= 3).sum())),
                                                               mean_rank=('rank', 'mean')).reset_index()
         .to_csv(OUT / 'wavelength_selection_frequency.csv', index=False, encoding='utf-8-sig'))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['grid', 'ablation', 'fsel'], required=True)
    ap.add_argument('--models', nargs='*', default=list(MODEL_KEYS))
    ap.add_argument('--targets', nargs='*', default=list(TARGETS))
    ap.add_argument('--features', nargs='*')
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--max-minutes', type=float, default=1e9)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == 'fsel':
        forward_selection(a.device, a.models)
        return
    feats = a.features or (GRID if a.stage == 'grid' else ABLATION)
    done = run_list(feats, a.models, a.targets, a.device, a.max_minutes)
    print('[전체 완료]' if done else '[시간 제한으로 중단, 다시 실행하면 이어서 진행]', flush=True)
    raise SystemExit(0 if done else 3)


if __name__ == '__main__':
    main()
