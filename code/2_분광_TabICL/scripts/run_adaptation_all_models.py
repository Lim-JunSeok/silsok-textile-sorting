"""E-016 후보 모델 전체에서 의류 추가 학습 전후와 기존 원단 성능 유지 여부를 본다.
프로토콜: configs/garment_adaptation_protocol_v3.toml ([e016], 결과를 보기 전에 커밋 c56b8ce로 고정)

모델마다 Nested CV가 Outer Fold k에 기록한 신호 조합·하이퍼파라미터·시드를 그대로 쓴다(다시 고르지 않는다).
  방식 A: Fold k의 학습 원단으로 적합                      (= 기존 '고정 모델', D-040)
  방식 B: Fold k의 학습 원단 + 추가 학습용 의류 30조각으로 적합
각 Fold 모델로 (1) 그 Fold에서 빠져 있던 원단 MASTER, (2) 의류 70조각을 예측한다.
의류 예측은 다섯 Fold 모델의 확률 평균 → 한 벌의 조각 5개 평균. 시험용 8벌은 어느 방식의 학습에도 없다.
재현성 원단 10개는 어디에도 들어가지 않는다.

산출물: reports/garment_adaptation_all_models_v3/ (cache/*.json, fabric_retention.csv, garment_test.csv, garment_predictions.csv, summary.json)
"""
from __future__ import annotations

import argparse
import json
import time
import tomllib
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from silsok import config, external
from silsok import preprocessing as pp
from silsok.experiment import git_commit
from silsok.metrics import compute_metrics
from silsok.models import MODELS
from silsok.source_verify import sha256_file
from silsok.splits import outer_splits

PROTOCOL = config.CONFIG_DIR / 'garment_adaptation_protocol_v3.toml'
OUT = config.REPORTS_DIR / 'garment_adaptation_all_models_v3'
CACHE = OUT / 'cache'
TARGETS, WHITES, ARMS = ('major3', 'minor5'), ('per_batch', 'common'), ('A_fabric_only', 'B_fabric_plus_adapt')


def _fit(spec, params, prep, Xtr, ytr, gtr, seed, dev):
    pre = pp.make_preprocessor(prep).fit(Xtr)
    model = spec.build(dict(params), seed, dev)
    Xt = np.asarray(pre.transform(Xtr), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(Xt, ytr, gtr) if spec.uses_groups else model.fit(Xt, ytr)
    return pre, model


def run_one(model_key: str, target: str, white: str, device: str, proto: dict) -> dict:
    spec = MODELS[model_key]
    nested = external.fold_configs(model_key, target, white)
    data = external.fabric_data(target, white)
    gar = external.load_garments(proto['garment_label_version'])
    external.require_confirmed(gar, 'E-016')
    role = external.assign_roles(gar, proto['primary_split']['adapt'], proto['primary_split']['test'])
    adapt = role == config.ROLE_GARMENT_ADAPT
    assert adapt.sum() == 30 and config.ROLE_GARMENT_TEST not in config.TRAINABLE_ROLES
    Xg = external.new_batch_inputs(gar, white)
    yg = np.array([data.classes.index(v) for v in gar[f'label_{target}']])
    gg = gar['group_id'].to_numpy()
    n_cls, dev, seed = len(data.classes), (device if spec.gpu else 'cpu'), int(nested['seed'])
    fab_pred = {a: np.full(len(data.y), -1) for a in ARMS}
    fab_proba = {a: np.full((len(data.y), n_cls), np.nan) for a in ARMS}
    gar_proba = {a: [] for a in ARMS}
    has_proba, t0 = True, time.time()
    for cfg, (k, train, test) in zip(nested['folds'], outer_splits(data.groups, data.folds)):
        assert cfg['outer_fold'] == k
        basis, prep = pp.parse_signal(cfg['signal'])
        Xf = data.X[basis]
        for arm in ARMS:
            if arm == 'A_fabric_only':
                Xtr, ytr, gtr = Xf[train], data.y[train], data.groups[train]
            else:
                Xtr = np.vstack([Xf[train], Xg[basis][adapt]])
                ytr, gtr = np.concatenate([data.y[train], yg[adapt]]), np.concatenate([data.groups[train], gg[adapt]])
            assert not set(gtr) & set(gg[~adapt]) and not set(gtr) & set(data.groups[test])
            pre, model = _fit(spec, cfg['params'], prep, Xtr, ytr, gtr, seed, dev)
            p, pr, hp = external.predict_proba(pre, model, Xf[test], n_cls)
            has_proba &= hp
            fab_pred[arm][test], fab_proba[arm][test] = p, pr
            gar_proba[arm].append(np.round(external.predict_proba(pre, model, Xg[basis], n_cls)[1], 5).tolist())
    return {'model': model_key, 'model_name': spec.name, 'target': target, 'white': white, 'classes': data.classes, 'device': dev,
            'seed': seed, 'has_proba': bool(has_proba), 'signals_by_fold': [c['signal'] for c in nested['folds']],
            'fabric_sample_id': data.sample_id.tolist(),
            'fabric_pred': {a: fab_pred[a].tolist() for a in ARMS},
            'fabric_proba': {a: np.round(fab_proba[a], 5).tolist() for a in ARMS},
            'garment_sample_id': gar['sample_id'].tolist(), 'garment_proba_by_fold': gar_proba,
            'seconds': round(time.time() - t0, 1), 'git_commit': git_commit(), 'protocol_sha256': sha256_file(PROTOCOL)}


def garment_scores(y, proba, groups, classes) -> dict:
    """y: 정수 정답(조각). 의류 단위와 조각 단위 지표. '있는 클래스 기준'과 '학습 클래스 전체 기준' Macro F1을 따로 낸다."""
    pred = proba.argmax(axis=1)
    present = sorted(set(y))
    g_order, g_proba = external.garment_level(proba, groups)
    g_true = np.array([y[groups == g][0] for g in g_order])
    g_pred = g_proba.argmax(axis=1)
    out = {'n_garments': len(g_order), 'garments_correct': int((g_pred == g_true).sum()), 'garment_accuracy': float((g_pred == g_true).mean()),
           'n_pieces': int(len(y)), 'pieces_correct': int((pred == y).sum()), 'piece_accuracy': float((pred == y).mean()),
           'piece_macro_f1_present_classes': float(f1_score(y, pred, labels=present, average='macro', zero_division=0)),
           'piece_macro_f1_all_training_classes': float(f1_score(y, pred, labels=list(range(len(classes))), average='macro', zero_division=0)),
           'piece_balanced_accuracy_present_classes': float(np.mean([(pred[y == c] == c).mean() for c in present])),
           'garment_macro_f1_present_classes': float(f1_score(g_true, g_pred, labels=present, average='macro', zero_division=0))}
    for c in present:
        out[f'garments_correct__{classes[c]}'] = f"{int((g_pred[g_true == c] == c).sum())}/{int((g_true == c).sum())}"
    out['_garment_pred'] = {g: classes[p] for g, p in zip(g_order, g_pred)}
    out['_garment_true'] = {g: classes[t] for g, t in zip(g_order, g_true)}
    return out


def summarize(proto: dict) -> None:
    recs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(CACHE.glob('*.json'))]
    if not recs:
        print('캐시가 비어 있다'); return
    order = {m: i for i, m in enumerate(MODELS)}
    recs.sort(key=lambda r: (WHITES.index(r['white']), TARGETS.index(r['target']), order[r['model']]))
    gar = external.load_garments(proto['garment_label_version'])
    role = external.assign_roles(gar, proto['primary_split']['adapt'], proto['primary_split']['test'])
    test = role == config.ROLE_GARMENT_TEST
    gid = gar['group_id'].to_numpy()
    fab_rows, gar_rows, pred_rows = [], [], []
    for r in recs:
        data = external.fabric_data(r['target'], r['white'])
        cls = r['classes']
        yg = np.array([cls.index(v) for v in gar[f"label_{r['target']}"]])
        base = {'white': r['white'], 'target': r['target'], 'model': r['model'], 'model_name': r['model_name']}
        for arm in ARMS:
            pred = np.array(cls)[np.array(r['fabric_pred'][arm])]
            m = compute_metrics(data.y_label, pred, cls, data.groups)
            fold_f1 = [float(f1_score(data.y_label[data.outer_fold == k], pred[data.outer_fold == k], labels=cls, average='macro', zero_division=0))
                       for k in range(config.N_OUTER_FOLDS)]
            fab_rows.append({**base, 'arm': arm, 'macro_f1': m['macro_f1'], 'accuracy': m['accuracy'], 'balanced_accuracy': m['balanced_accuracy'],
                             'macro_f1_fold_mean': float(np.mean(fold_f1)), 'macro_f1_fold_sd': float(np.std(fold_f1, ddof=1)),
                             'master_weighted_macro_f1': m['master_weighted_macro_f1'], 'masters_below_50pct': m['masters_below_50pct'],
                             **{f'recall_{c}': v for c, v in m['recall'].items()}})
            proba = np.array(r['garment_proba_by_fold'][arm]).mean(axis=0)
            for scope, mask in (('test_8_garments', test), ('adapt_6_garments', ~test), ('all_14_garments', np.ones(len(gar), bool))):
                if arm == 'B_fabric_plus_adapt' and scope != 'test_8_garments':
                    continue                                   # B에서는 추가 학습용 의류가 학습에 들어갔다. 시험용 8벌만 평가한다.
                s = garment_scores(yg[mask], proba[mask], gid[mask], cls)
                gp, gt = s.pop('_garment_pred'), s.pop('_garment_true')
                gar_rows.append({**base, 'arm': arm, 'scope': scope, **s})
                if scope != 'adapt_6_garments':
                    pred_rows += [{**base, 'arm': arm, 'scope': scope, 'group_id': g, 'label': gt[g], 'pred': gp[g], 'correct': gp[g] == gt[g]} for g in gp]
    fab = pd.DataFrame(fab_rows)
    wide = fab.pivot_table(index=['white', 'target', 'model', 'model_name'], columns='arm', values=['macro_f1', 'accuracy', 'balanced_accuracy'], sort=False)
    wide.columns = [f'{v}__{a[0]}' for v, a in wide.columns]
    wide = wide.reset_index()
    for v in ('macro_f1', 'accuracy', 'balanced_accuracy'):
        wide[f'{v}__change'] = wide[f'{v}__B'] - wide[f'{v}__A']
    fab.to_csv(OUT / 'fabric_retention_long.csv', index=False, encoding='utf-8-sig')
    wide.to_csv(OUT / 'fabric_retention.csv', index=False, encoding='utf-8-sig')
    g = pd.DataFrame(gar_rows)
    g.to_csv(OUT / 'garment_scores.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(pred_rows).to_csv(OUT / 'garment_predictions.csv', index=False, encoding='utf-8-sig')
    t = g[g['scope'] == 'test_8_garments']
    tw = t.pivot_table(index=['white', 'target', 'model', 'model_name'], columns='arm', values=['garments_correct', 'pieces_correct'], sort=False)
    tw.columns = [f'{v}__{a[0]}' for v, a in tw.columns]
    tw = tw.reset_index()
    tw['garments_correct__change'] = tw['garments_correct__B'] - tw['garments_correct__A']
    tw.to_csv(OUT / 'garment_test_before_after.csv', index=False, encoding='utf-8-sig')
    external.write_json(OUT / 'summary.json', {
        'experiment_id': 'E-016', 'protocol': PROTOCOL.name, 'protocol_sha256': sha256_file(PROTOCOL), 'garment_label_version': proto['garment_label_version'],
        'primary_split': proto['primary_split'], 'n_records': len(recs), 'models': sorted({r['model'] for r in recs}, key=order.get),
        'git_commit': git_commit(), 'reproducibility_rows_in_training': 0,
        'note': '시험용 8벌은 E-011·E-012에서 이미 일부 관찰됐다. 완전히 새로운 독립 외부 테스트가 아니다.',
        'mean_change_by_white_target': wide.groupby(['white', 'target'])[['macro_f1__change', 'accuracy__change']].mean().round(4).reset_index().to_dict('records'),
        'mean_garments_correct_by_white_target': tw.groupby(['white', 'target'])[['garments_correct__A', 'garments_correct__B']].mean().round(2).reset_index().to_dict('records')})
    pd.set_option('display.width', 250)
    print(wide[['white', 'target', 'model', 'macro_f1__A', 'macro_f1__B', 'macro_f1__change']].round(3).to_string(index=False))
    print(tw.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=list(MODELS))
    ap.add_argument('--whites', nargs='*', default=list(WHITES))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--summarize-only', action='store_true')
    ap.add_argument('--no-summary', action='store_true', help='여러 프로세스로 나눠 돌릴 때 캐시만 만든다')
    args = ap.parse_args()
    proto = tomllib.loads(PROTOCOL.read_text(encoding='utf-8'))
    if not args.summarize_only:
        CACHE.mkdir(parents=True, exist_ok=True)
        for white in args.whites:
            for target in TARGETS:
                for m in args.models:
                    path = CACHE / f'{m}__{target}__{white}.json'
                    if path.exists():
                        continue
                    rec = run_one(m, target, white, args.device, proto)
                    external.write_json(path, rec)
                    print(f"[완료] {m} {target} {white} {rec['seconds']}s", flush=True)
    if not args.no_summary:
        summarize(proto)


if __name__ == '__main__':
    main()
