"""E-026 앙상블 검토. 산출물: reports/ensemble_v1/

단계
  --stage inner   : 엄밀한 Stacking용 Inner OOF 확률을 만든다. Outer Fold k마다 Nested CV가 기록한 설정(신호 조합·하이퍼파라미터·
                    시드)을 그대로 써서 Inner 3-Fold로 학습 세트 안의 OOF 확률을 낸다. 설정을 다시 고르지 않는다.
                    대상은 확률을 내는 가벼운 모델 6개(BASE6)로 결과를 보기 전에 고정했다. 캐시: inner_oof/<모델>__<목표>__<white>.csv
  --stage analyze : 저장된 Outer OOF 예측(reports/nested_v1, nested_v1_commonwhite)과 Inner OOF로 앙상블을 견준다. 새 학습 없음.

누수 방지
  - 모델 고르기(상위 k)와 가중치는 그 Outer Fold의 Inner Macro F1(Nested JSON의 folds[].inner_macro_f1)만 쓴다.
  - 엄밀한 Stacking·로그손실 가중치는 그 Outer Fold 학습 세트 안의 Inner OOF로만 적합한다(평가 그룹은 들어가지 않는다).
  - 교차 적합 Stacking(나머지 4개 Outer Fold의 OOF로 적합)은 근사판이다. 그 OOF를 만든 기본 모델이 평가 Fold의 행으로도
    학습됐으므로 엄밀한 Nested가 아니며 표에 따로 표시한다.
  - 재현성 원단과 의류는 어떤 적합·선택에도 쓰지 않는다. 그 결과는 고정된 규칙을 그대로 적용한 기술용 값이다.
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

from silsok import config, external, fusion, plotting
from silsok import preprocessing as pp
from silsok.experiment import git_commit
from silsok.interpret import fit_pipeline
from silsok.metrics import compute_metrics, per_fold_summary
from silsok.models import MODELS
from silsok.splits import inner_splits, outer_splits

OUT = config.REPORTS_DIR / 'ensemble_v1'
INNER = OUT / 'inner_oof'
FROZEN = config.REPORTS_DIR / 'frozen_models_v2_cache'
MODEL_KEYS = [k for k in MODELS if k != 'dummy']                       # 15종
BASE6 = ('logreg', 'lightgbm', 'extratrees', 'mlp', 'tabpfn', 'tabicl')   # 엄밀한 Stacking의 기본 모델(사전 고정)
TARGETS, WHITES = ('major3', 'minor5'), ('per_batch', 'common')
REFERENCE = 'tabicl'                                                   # 단일 모델 기준(Nested CV의 Inner 점수가 모든 Fold에서 1위)
N_BOOT = 2000


# ----------------------------------------------------------------------------- Inner OOF

def run_inner(model_key: str, target: str, white: str, device: str) -> pd.DataFrame:
    nested = external.fold_configs(model_key, target, white)
    spec, data = MODELS[model_key], external.fabric_data(target, white)
    dev, seed, n_cls = (device if spec.gpu else 'cpu'), int(nested['seed']), len(data.classes)
    parts = []
    for cfg, (k, train, test) in zip(nested['folds'], outer_splits(data.groups, data.folds)):
        assert cfg['outer_fold'] == k
        signal = pp.parse_signal(cfg['signal'])
        for j, fit, val in inner_splits(data.groups, data.folds, k):
            assert not set(data.groups[np.concatenate([fit, val])]) & set(data.groups[test])
            pre, model = fit_pipeline(spec, cfg['params'], signal, data, fit, seed, dev)
            _, proba, has = external.predict_proba(pre, model, data.X[signal[0]][val], n_cls)
            assert has, f'{model_key}: 확률을 내지 않는다'
            d = pd.DataFrame({'sample_id': data.sample_id[val], 'group_id': data.groups[val], 'y_true': data.y_label[val],
                              'for_outer_fold': k, 'inner_fold': j, 'signal': cfg['signal']})
            for i, c in enumerate(data.classes):
                d[f'proba_{c}'] = np.round(proba[:, i], 5)
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- 도구

def _load(target: str, white: str) -> dict:
    data = external.fabric_data(target, white)
    classes, n = data.classes, len(data.y)
    pred, proba, inner_f1, signals = {}, {}, {}, {}
    for m in MODEL_KEYS:
        s = external.stored_predictions(m, target, white)
        assert (s['sample_id'].to_numpy() == data.sample_id).all()
        pred[m] = np.array([classes.index(v) for v in s['y_pred']])
        P = s[[f'proba_{c}' for c in classes]].to_numpy(dtype=float)
        if np.isfinite(P).all():
            proba[m] = P / P.sum(axis=1, keepdims=True)
        nested = external.fold_configs(m, target, white)
        inner_f1[m] = np.array([f['inner_macro_f1'] for f in nested['folds']])
        signals[m] = [f['signal'] for f in nested['folds']]
    inner = {}
    for m in BASE6:
        path = INNER / f'{m}__{target}__{white}.csv'
        if path.exists():
            inner[m] = pd.read_csv(path, dtype={'sample_id': str, 'group_id': str})
    return {'data': data, 'classes': classes, 'n': n, 'pred': pred, 'proba': proba, 'inner_f1': inner_f1, 'inner': inner,
            'row_of': {s: i for i, s in enumerate(data.sample_id)}}


def _macro_f1(y, pred, n_cls) -> float:
    return float(f1_score(y, pred, labels=list(range(n_cls)), average='macro', zero_division=0))


def _onehot(pred, n_cls):
    return np.eye(n_cls)[pred]


class Rules:
    """Outer Fold k에서 쓸 앙상블 규칙. 모두 Fold k의 학습 세트 안 정보(Inner 점수, Inner OOF)만으로 정해진다.
    apply(name, k, P, votes): P = {모델: (n, C) 확률}, votes = {모델: (n,) 예측} → (n, C) 점수(가장 큰 열이 예측)."""

    def __init__(self, L: dict):
        self.L, self.n_cls = L, len(L['classes'])
        self.proba_models = [m for m in MODEL_KEYS if m in L['proba']]
        self.meta, self.late_w, self.cross_meta = {}, {}, {}
        self.strict_ok = all(m in L['inner'] for m in BASE6)
        if self.strict_ok:
            data = L['data']
            for k in range(config.N_OUTER_FOLDS):
                tabs = [L['inner'][m][L['inner'][m]['for_outer_fold'] == k].set_index('sample_id') for m in BASE6]
                ids = tabs[0].index
                assert all((t.index == ids).all() for t in tabs) and ids.is_unique
                rows = np.array([L['row_of'][s] for s in ids])
                assert (data.outer_fold[rows] != k).all() and len(rows) == (data.outer_fold != k).sum()
                Ptr = [t[[f'proba_{c}' for c in L['classes']]].to_numpy(dtype=float) for t in tabs]
                Ptr = [p / p.sum(axis=1, keepdims=True) for p in Ptr]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    self.meta[k] = fusion.fit_stacking_lr(Ptr, data.y[rows])
                self.late_w[k] = fusion.fit_late_weights(Ptr, data.y[rows], step=0.1)
        y, fold = L['data'].y, L['data'].outer_fold
        for k in range(config.N_OUTER_FOLDS):                          # 교차 적합 근사: 나머지 Outer Fold의 OOF
            tr = fold != k
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                self.cross_meta[k] = fusion.fit_stacking_lr([L['proba'][m][tr] for m in self.proba_models], y[tr])

    def names(self) -> list[str]:
        base = ['soft_all', 'soft_top3', 'soft_top5', 'hard_all', 'weighted_soft', 'weighted_hard', 'stack_crossfit_all']
        return base + (['soft_base6', 'weighted_logloss_strict6', 'stack_strict6'] if self.strict_ok else [])

    def top(self, k: int, n: int) -> list[str]:
        return sorted(self.proba_models, key=lambda m: -self.L['inner_f1'][m][k])[:n]

    def apply(self, name: str, k: int, P: dict, votes: dict) -> np.ndarray:
        w = {m: float(self.L['inner_f1'][m][k]) for m in MODEL_KEYS}
        if name == 'soft_all':
            return np.mean([P[m] for m in self.proba_models], axis=0)
        if name in ('soft_top3', 'soft_top5'):
            return np.mean([P[m] for m in self.top(k, int(name[-1]))], axis=0)
        if name == 'hard_all':                                         # 다수결. 동률은 Inner 점수 합이 큰 쪽
            s = sum(_onehot(votes[m], self.n_cls) for m in MODEL_KEYS)
            return s + 1e-3 * sum(w[m] * _onehot(votes[m], self.n_cls) for m in MODEL_KEYS)
        if name == 'weighted_soft':
            return sum(w[m] * P[m] for m in self.proba_models) / sum(w[m] for m in self.proba_models)
        if name == 'weighted_hard':
            return sum(w[m] * _onehot(votes[m], self.n_cls) for m in MODEL_KEYS)
        if name == 'stack_crossfit_all':
            return fusion.predict_stacking_lr(self.cross_meta[k], [P[m] for m in self.proba_models], self.n_cls)
        if name == 'soft_base6':
            return np.mean([P[m] for m in BASE6], axis=0)
        if name == 'weighted_logloss_strict6':
            return fusion.weighted_average([P[m] for m in BASE6], self.late_w[k])
        if name == 'stack_strict6':
            return fusion.predict_stacking_lr(self.meta[k], [P[m] for m in BASE6], self.n_cls)
        raise KeyError(name)


LEAK_NOTE = {'soft_all': '선택 없음', 'soft_top3': 'Inner 점수로 모델 선택', 'soft_top5': 'Inner 점수로 모델 선택', 'hard_all': '선택 없음(동률만 Inner 점수)',
             'weighted_soft': 'Inner 점수 가중', 'weighted_hard': 'Inner 점수 가중', 'stack_crossfit_all': '근사: 나머지 Outer Fold OOF로 적합(엄밀한 Nested 아님)',
             'soft_base6': '선택 없음(사전 고정 6종)', 'weighted_logloss_strict6': 'Inner OOF로 가중치 적합(엄밀)', 'stack_strict6': 'Inner OOF로 메타 모델 적합(엄밀)'}
KO = {'soft_all': 'Soft Voting(확률 모델 14종)', 'soft_top3': 'Soft Voting(Inner 상위 3)', 'soft_top5': 'Soft Voting(Inner 상위 5)', 'hard_all': 'Hard Voting(15종)',
      'weighted_soft': 'Weighted Soft(Inner F1 가중)', 'weighted_hard': 'Weighted Hard(Inner F1 가중)', 'stack_crossfit_all': 'Stacking(교차 적합 근사, 14종)',
      'soft_base6': 'Soft Voting(기본 6종)', 'weighted_logloss_strict6': 'Weighted(로그손실 최소, 엄밀, 6종)', 'stack_strict6': 'Stacking(엄밀, 6종)'}


def _boot_indices(y, groups, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    idx_of = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    by_class = {}
    for g, i in idx_of.items():
        by_class.setdefault(y[i[0]], []).append(g)
    for _ in range(n_boot):
        yield np.concatenate([np.concatenate([idx_of[g] for g in rng.choice(gs, size=len(gs), replace=True)]) for gs in by_class.values()])


def paired_bootstrap(y, groups, preds: dict, ref: np.ndarray, n_cls: int, n_boot: int = N_BOOT) -> dict:
    """MASTER를 클래스별로 복원 추출해 Macro F1 차이(앙상블 − 기준 단일 모델)의 구간을 구한다(같은 표본에서 쌍으로)."""
    diffs = {name: np.empty(n_boot) for name in preds}
    for b, idx in enumerate(_boot_indices(y, groups, n_boot)):
        r = _macro_f1(y[idx], ref[idx], n_cls)
        for name, p in preds.items():
            diffs[name][b] = _macro_f1(y[idx], p[idx], n_cls) - r
    return {name: {'diff_ci_low': float(np.quantile(d, 0.025)), 'diff_ci_high': float(np.quantile(d, 0.975)), 'share_boot_better': float((d > 0).mean())}
            for name, d in diffs.items()}


# ----------------------------------------------------------------------------- 분석

def analyze() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gar = external.load_garments()
    proto = tomllib.loads((config.CONFIG_DIR / 'garment_adaptation_protocol_v2.toml').read_text(encoding='utf-8'))
    test_ids, adapt_ids = proto['primary_split']['test'], proto['primary_split']['adapt']
    gid = gar['group_id'].to_numpy()
    comp_rows, pair_rows, res_rows, new_rows, gp_rows, pred_frames = [], [], [], [], [], []
    for white in WHITES:
        for target in TARGETS:
            L = _load(target, white)
            data, classes, n_cls = L['data'], L['classes'], len(L['classes'])
            y, fold, groups = data.y, data.outer_fold, data.groups
            R = Rules(L)

            # ---- A. 오류 상보성 ----
            wrong = np.stack([L['pred'][m] != y for m in MODEL_KEYS])                # (15, n)
            n_right = (~wrong).sum(axis=0)
            master_all_wrong = pd.Series(n_right == 0).groupby(groups).mean()
            comp_rows.append({'white': white, 'target': target, 'n_models': len(MODEL_KEYS), 'best_single_accuracy': float((~wrong).mean(axis=1).max()),
                              'mean_single_accuracy': float((~wrong).mean()), 'oracle_accuracy_any_model_correct': float((n_right > 0).mean()),
                              'share_no_model_correct': float((n_right == 0).mean()), 'share_all_models_correct': float((n_right == len(MODEL_KEYS)).mean()),
                              'share_majority_correct': float((n_right > len(MODEL_KEYS) / 2).mean()),
                              'n_masters_with_no_model_correct_on_half_or_more': int((master_all_wrong >= 0.5).sum()),
                              'mean_pairwise_error_correlation': float(np.corrcoef(wrong.astype(float))[np.triu_indices(len(MODEL_KEYS), 1)].mean()),
                              'mean_pairwise_disagreement': float(np.mean([(L['pred'][a] != L['pred'][b]).mean() for i, a in enumerate(MODEL_KEYS) for b in MODEL_KEYS[i + 1:]]))})
            # 기준 단일 모델(TabICL)과 나머지 모델의 관계: 앙상블이 얻을 것과 잃을 것
            ref_i = MODEL_KEYS.index(REFERENCE)
            ref_wrong = wrong[ref_i]
            others_right = (~np.delete(wrong, ref_i, axis=0)).sum(axis=0)
            n_other = len(MODEL_KEYS) - 1
            comp_rows[-1].update({
                'reference_errors': int(ref_wrong.sum()),
                'reference_errors_majority_of_others_correct': int((ref_wrong & (others_right > n_other / 2)).sum()),
                'reference_errors_no_other_correct': int((ref_wrong & (others_right == 0)).sum()),
                'reference_correct_majority_of_others_wrong': int((~ref_wrong & (others_right < n_other / 2)).sum()),
            })
            C = np.corrcoef(wrong.astype(float))
            for i, a in enumerate(MODEL_KEYS):
                for j, b in enumerate(MODEL_KEYS):
                    if i < j:
                        ea, eb = wrong[i], wrong[j]
                        pair_rows.append({'white': white, 'target': target, 'model_a': a, 'model_b': b, 'error_correlation': float(C[i, j]),
                                          'disagreement': float((L['pred'][a] != L['pred'][b]).mean()), 'both_wrong': float((ea & eb).mean()),
                                          'only_a_wrong': float((ea & ~eb).mean()), 'only_b_wrong': float((~ea & eb).mean())})

            # ---- B. 앙상블 (Outer OOF) ----
            ens = {}
            for name in R.names():
                p = np.full(len(y), -1)
                for k in range(config.N_OUTER_FOLDS):
                    te = fold == k
                    p[te] = R.apply(name, k, {m: L['proba'][m][te] for m in L['proba']}, {m: L['pred'][m][te] for m in MODEL_KEYS}).argmax(axis=1)
                ens[name] = p
            best_inner = np.full(len(y), -1)                                         # Fold마다 Inner 점수 1위 모델 하나를 고른 단일 모델
            chosen = []
            for k in range(config.N_OUTER_FOLDS):
                m = max(MODEL_KEYS, key=lambda mm: L['inner_f1'][mm][k])
                chosen.append(m)
                best_inner[fold == k] = L['pred'][m][fold == k]
            singles = {f'single::{m}': L['pred'][m] for m in MODEL_KEYS}
            ref = L['pred'][REFERENCE]
            boot = paired_bootstrap(y, groups, {**ens, 'single_best_inner': best_inner}, ref, n_cls)
            ref_f1 = _macro_f1(y, ref, n_cls)
            for name, p in {**singles, 'single_best_inner': best_inner, **ens}.items():
                yp = np.array(classes)[p]
                m = compute_metrics(data.y_label, yp, classes, groups)
                pf = per_fold_summary(data.y_label, yp, fold, classes)
                row = {'white': white, 'target': target, 'method': name, 'method_ko': KO.get(name, name), 'kind': 'single' if name.startswith('single') else 'ensemble',
                       'selection_rule': LEAK_NOTE.get(name, f'Inner 1위: {chosen}' if name == 'single_best_inner' else '단일 모델(Nested CV)'),
                       'macro_f1': m['macro_f1'], 'accuracy': m['accuracy'], 'balanced_accuracy': m['balanced_accuracy'],
                       'master_weighted_macro_f1': m['master_weighted_macro_f1'], 'masters_below_50pct': m['masters_below_50pct'],
                       'macro_f1_fold_mean': pf['macro_f1_mean'], 'macro_f1_fold_sd': pf['macro_f1_sd'],
                       'diff_vs_tabicl': m['macro_f1'] - ref_f1, **{f'recall_{c}': v for c, v in m['recall'].items()}}
                if name in boot:
                    row.update(boot[name])
                    row['significant_improvement'] = bool(boot[name]['diff_ci_low'] > 0)
                res_rows.append(row)
            pf = pd.DataFrame({'white': white, 'target': target, 'sample_id': data.sample_id, 'group_id': groups, 'outer_fold': fold, 'y_true': data.y_label})
            for name, p in ens.items():
                pf[f'pred_{name}'] = np.array(classes)[p]
            pred_frames.append(pf)

            # ---- C. 새 배치: 재현성 10개와 의류 (고정 규칙 적용, 기술용) ----
            frozen = {m: json.loads((FROZEN / f'{m}__{target}__{white}.json').read_text(encoding='utf-8')) for m in MODEL_KEYS}
            rep0 = frozen[REFERENCE]['reproducibility']
            for i, s in enumerate(rep0):
                k = s['outer_fold']
                t = classes.index(s['y_true'])
                for when in ('original', 'remeasured'):
                    P, V = {}, {}
                    for m in MODEL_KEYS:
                        r = frozen[m]['reproducibility'][i]
                        assert r['physical_id'] == s['physical_id'] and r['outer_fold'] == k
                        V[m] = np.array([classes.index(r[f'pred_{when}'])])
                        if frozen[m]['has_proba']:
                            P[m] = np.array([r[f'proba_{when}']], dtype=float)
                    for name in ['single::' + REFERENCE, *R.names()]:
                        sc = _onehot(V[REFERENCE], n_cls) if name.startswith('single') else R.apply(name, k, P, V)
                        new_rows.append({'white': white, 'target': target, 'method': name, 'set': f'reproducibility_{when}', 'unit_id': s['physical_id'],
                                         'y_true': s['y_true'], 'pred': classes[int(sc.argmax())], 'correct': bool(sc.argmax() == t)})
            yg = np.array([classes.index(v) for v in gar[f'label_{target}']])
            for name in ['single::' + REFERENCE, *R.names()]:
                per_fold = []
                for k in range(config.N_OUTER_FOLDS):
                    P = {m: np.array(frozen[m]['garment_proba_by_fold'][k], dtype=float) for m in MODEL_KEYS if frozen[m]['has_proba']}
                    V = {m: np.array(frozen[m]['garment_proba_by_fold'][k]).argmax(axis=1) for m in MODEL_KEYS}
                    sc = P[REFERENCE] if name.startswith('single') else R.apply(name, k, P, V)
                    per_fold.append(sc / sc.sum(axis=1, keepdims=True))
                piece = np.mean(per_fold, axis=0)                                    # 다섯 Fold 규칙의 평균(D-040과 같은 방식)
                g_order, g_score = external.garment_level(piece, gid)
                g_pred = g_score.argmax(axis=1)
                g_true = np.array([yg[gid == g][0] for g in g_order])
                for g, p_, t_ in zip(g_order, g_pred, g_true):
                    gp_rows.append({'white': white, 'target': target, 'method': name, 'group_id': g, 'role': 'garment_test' if g in test_ids else 'garment_adapt',
                                    'label': classes[t_], 'pred': classes[p_], 'correct': bool(p_ == t_)})
                    new_rows.append({'white': white, 'target': target, 'method': name, 'set': 'garment_test8' if g in test_ids else 'garment_adapt6',
                                     'unit_id': g, 'y_true': classes[t_], 'pred': classes[p_], 'correct': bool(p_ == t_)})
                new_rows.append({'white': white, 'target': target, 'method': name, 'set': 'garment_pieces70', 'unit_id': 'all',
                                 'y_true': '', 'pred': '', 'correct': float((piece.argmax(axis=1) == yg).mean())})
            print(f'[분석] {white} {target}: 엄밀 Stacking {"사용" if R.strict_ok else "Inner OOF 없음"}', flush=True)

    comp = pd.DataFrame(comp_rows); comp.to_csv(OUT / 'complementarity.csv', index=False, encoding='utf-8-sig')
    pairs = pd.DataFrame(pair_rows); pairs.to_csv(OUT / 'pairwise_errors.csv', index=False, encoding='utf-8-sig')
    res = pd.DataFrame(res_rows); res.to_csv(OUT / 'ensemble_results.csv', index=False, encoding='utf-8-sig')
    pd.concat(pred_frames, ignore_index=True).to_csv(OUT / 'ensemble_oof_predictions.csv', index=False, encoding='utf-8-sig')
    new = pd.DataFrame(new_rows); new.to_csv(OUT / 'new_batch_units.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(gp_rows).to_csv(OUT / 'garment_predictions.csv', index=False, encoding='utf-8-sig')
    units = new[new['set'] != 'garment_pieces70']
    nb = units.groupby(['white', 'target', 'method', 'set'], sort=False)['correct'].agg(n='size', correct=lambda v: int(np.sum(v.astype(bool)))).reset_index()
    nb = nb.pivot_table(index=['white', 'target', 'method'], columns='set', values='correct', sort=False).reset_index()
    nb['garment_all14'] = nb['garment_adapt6'] + nb['garment_test8']
    pieces = new[new['set'] == 'garment_pieces70'].set_index(['white', 'target', 'method'])['correct'].astype(float)
    nb['garment_piece_accuracy70'] = [pieces.loc[(w, t, m)] for w, t, m in zip(nb['white'], nb['target'], nb['method'])]
    nb.to_csv(OUT / 'new_batch_summary.csv', index=False, encoding='utf-8-sig')

    e = res[res['kind'] == 'ensemble']
    summary = {'experiment_id': 'E-026', 'git_commit': git_commit(), 'reference_single_model': REFERENCE, 'base6': list(BASE6), 'n_boot': N_BOOT,
               'strict_stacking_available': bool((e['method'] == 'stack_strict6').any()),
               'significant_improvements_over_tabicl': e[e['significant_improvement'] == True][['white', 'target', 'method', 'diff_vs_tabicl', 'diff_ci_low', 'diff_ci_high']].to_dict(orient='records'),  # noqa: E712
               'best_ensemble_by_setting': {f'{w}/{t}': d.loc[d['macro_f1'].idxmax(), ['method', 'macro_f1', 'diff_vs_tabicl', 'diff_ci_low', 'diff_ci_high']].to_dict()
                                            for (w, t), d in e.groupby(['white', 'target'], sort=False)},
               'note': '의류·재현성 수치는 고정 규칙을 적용한 기술용 값이며 방법 선택에 쓰지 않았다. best_ensemble_by_setting은 Outer OOF 점수로 사후에 고른 것이라 낙관적이다.'}
    external.write_json(OUT / 'summary.json', summary)
    figures(res, pairs, comp)
    pd.set_option('display.width', 250)
    print(comp.round(3).to_string(index=False))
    print(res[res['kind'] == 'ensemble'][['white', 'target', 'method', 'macro_f1', 'diff_vs_tabicl', 'diff_ci_low', 'diff_ci_high', 'share_boot_better']].round(3).to_string(index=False))
    print(nb.round(3).to_string(index=False))


def figures(res: pd.DataFrame, pairs: pd.DataFrame, comp: pd.DataFrame) -> None:
    plotting.setup()
    # 그림 1: 단일 TabICL 대비 Macro F1 차이와 구간
    fig, axes = plotting.new_figure(11.5, 6.4, ncols=2, nrows=2, sharex=True)
    rows = []
    for i, white in enumerate(WHITES):
        for j, target in enumerate(TARGETS):
            ax = axes[i, j]
            d = res[(res.white == white) & (res.target == target) & res['diff_ci_low'].notna()].iloc[::-1]
            ypos = np.arange(len(d))
            ax.hlines(ypos, d['diff_ci_low'], d['diff_ci_high'], color=plotting.AXIS, lw=3)
            col = [plotting.SERIES[1] if s else plotting.SERIES[0] for s in d['method'].str.contains('strict|crossfit')]
            ax.scatter(d['diff_vs_tabicl'], ypos, color=col, s=28, zorder=3)
            ax.axvline(0, color=plotting.INK2, lw=1)
            ax.set_yticks(ypos, [KO.get(m, 'Inner 1위 단일 모델') for m in d['method']], fontsize=7.5)
            ref = float(res[(res.white == white) & (res.target == target) & (res.method == 'single::' + REFERENCE)]['macro_f1'].iloc[0])
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'} · White {'배치별' if white == 'per_batch' else '공통'} (TabICL {ref:.3f})", fontsize=9.5)
            if i == 1:
                ax.set_xlabel('Macro F1 차이 (앙상블 − 단일 TabICL)')
            rows.append(d.assign(tabicl_macro_f1=ref))
    plotting.caption(fig, '점은 Outer 5-Fold OOF 전체의 Macro F1 차이, 가로선은 MASTER 단위 쌍체 부트스트랩 95% 구간(2,000회). 구간이 0을 포함하면 단일 TabICL보다 낫다고 할 수 없다.\n'
                          '주황 점은 메타 모델을 적합하는 Stacking·로그손실 가중(엄밀판은 Inner OOF, 근사판은 나머지 Outer Fold OOF). 소재와 Calibration 배치가 겹쳐 있어 점수 자체가 낙관적이다(D-009).')
    plotting.save_all(fig, OUT / 'fig_ensemble_vs_tabicl.png', data=pd.concat(rows)[['white', 'target', 'method', 'method_ko', 'macro_f1', 'tabicl_macro_f1', 'diff_vs_tabicl', 'diff_ci_low', 'diff_ci_high', 'share_boot_better']])

    # 그림 2: 모델 쌍의 오류 상관 (대분류, 배치별 White와 공통 White)
    fig, axes = plotting.new_figure(11.5, 5.6, ncols=2)
    names = [MODELS[m].name for m in MODEL_KEYS]
    keep = []
    for ax, white in zip(axes, WHITES):
        d = pairs[(pairs.white == white) & (pairs.target == 'major3')]
        M = np.eye(len(MODEL_KEYS))
        for a, b, c in zip(d['model_a'], d['model_b'], d['error_correlation']):
            M[MODEL_KEYS.index(a), MODEL_KEYS.index(b)] = M[MODEL_KEYS.index(b), MODEL_KEYS.index(a)] = c
        ax.imshow(M, cmap=plotting.SEQ, vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                if i != j:
                    ax.text(j, i, f'{M[i, j]:.2f}'[1:] if M[i, j] < 0.995 else '1.0', ha='center', va='center', fontsize=6, color='white' if M[i, j] > 0.6 else plotting.INK)
        ax.set_xticks(range(len(names)), names, rotation=60, ha='right', fontsize=7.5); ax.set_yticks(range(len(names)), names, fontsize=7.5)
        ax.grid(False)
        c = comp[(comp.white == white) & (comp.target == 'major3')].iloc[0]
        ax.set_title(f"대분류 · White {'배치별' if white == 'per_batch' else '공통'}: 오류 상관 평균 {c['mean_pairwise_error_correlation']:.2f}", fontsize=9.5)
        keep.append(d)
    plotting.caption(fig, '칸의 값은 두 모델의 "틀림" 여부(시료 1,678개, Outer OOF) 사이의 상관계수. 1에 가까울수록 같은 시료를 함께 틀린다(서로 보완할 여지가 작다).')
    plotting.save_all(fig, OUT / 'fig_error_correlation_major3.png', data=pd.concat(keep))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['inner', 'analyze'], required=True)
    ap.add_argument('--models', nargs='*', default=list(BASE6))
    ap.add_argument('--targets', nargs='*', default=list(TARGETS))
    ap.add_argument('--whites', nargs='*', default=list(WHITES))
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    if a.stage == 'inner':
        INNER.mkdir(parents=True, exist_ok=True)
        for white in a.whites:
            for target in a.targets:
                for m in a.models:
                    assert m in BASE6
                    path = INNER / f'{m}__{target}__{white}.csv'
                    if path.exists():
                        continue
                    t0 = time.time()
                    df = run_inner(m, target, white, a.device)
                    df.to_csv(path, index=False, encoding='utf-8-sig')
                    print(f'[완료] inner {m} {target} {white} {len(df)}행 {time.time() - t0:.0f}s', flush=True)
    else:
        analyze()


if __name__ == '__main__':
    main()
