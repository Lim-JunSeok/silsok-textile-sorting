"""E-025 판정 보류(Selective Prediction)와 분포 밖(OOD) 점수 검토. 산출물: reports/selective_v1/

새 분류 모델은 학습하지 않는다. 저장된 Outer Fold OOF 예측(reports/nested_v1, nested_v1_commonwhite)과 고정 모델의 새 배치 예측
(reports/frozen_models_v2_cache)을 쓴다. 거리 점수(kNN, Mahalanobis)만 Outer Fold의 학습 행으로 새로 적합한다.

신뢰 점수(클수록 확신): msp(최대 확률), neg_entropy(1 − 정규화 엔트로피), margin(1·2위 확률 차), agreement(나머지 14개 모델 중
같은 예측을 낸 비율), knn(−학습 시료 5개까지의 평균 거리), mahalanobis(−가장 가까운 클래스 중심까지의 Mahalanobis 거리, 공유 공분산).

임계값 규칙 — 결과를 보기 전에 고정했다(D-061).
  acc95 : 보정용 행에서 "점수 ≥ t인 행의 정확도 ≥ 0.95"를 만족하는 가장 작은 t(가장 넓은 Coverage). 만족하는 t가 없으면
          Coverage 5% 이상인 t 가운데 정확도가 가장 높은 것을 쓰고 target_met=False로 표시한다.
  cov80 : 보정용 행 점수의 20번째 백분위(Coverage 80% 목표).
보정용 행: Outer Fold k의 임계값은 나머지 4개 Fold의 OOF 점수·정오로 정한다(교차 적합). 그 OOF를 만든 모델이 Fold k의 행으로도
학습됐으므로 엄밀한 Inner OOF 보정은 아니다. 새 배치(재현성 재측정 10건, 의류 70조각)에는 원단 OOF 전체로 같은 규칙을 적용해
얻은 임계값 하나를 그대로 쓴다. 의류(시험용 8벌 포함)와 재현성 시료는 임계값·규칙·점수 선택에 쓰지 않는다.
"""
from __future__ import annotations

import json
import tomllib
import warnings

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from silsok import config, external, plotting
from silsok.experiment import git_commit
from silsok.models import MODELS
from silsok.splits import outer_splits

OUT = config.REPORTS_DIR / 'selective_v1'
FROZEN = config.REPORTS_DIR / 'frozen_models_v2_cache'
MODEL_KEYS = [k for k in MODELS if k != 'dummy']
FOCUS = ('tabicl', 'logreg', 'lightgbm')
TARGETS, WHITES = ('major3', 'minor5'), ('per_batch', 'common')
PROB_SCORES, OTHER_SCORES = ('msp', 'neg_entropy', 'margin'), ('agreement', 'knn', 'mahalanobis')
SCORES = PROB_SCORES + OTHER_SCORES
RULES = ('acc95', 'cov80')
SCORE_KO = {'msp': '최대 확률', 'neg_entropy': '엔트로피', 'margin': '확률 차(1·2위)', 'agreement': '모델 간 일치', 'knn': 'kNN 거리', 'mahalanobis': 'Mahalanobis 거리'}
TARGET_ACC, MIN_COVERAGE, COVERAGE_GOAL, KNN_K = 0.95, 0.05, 0.80, 5


# ----------------------------------------------------------------------------- 점수

def prob_scores(P: np.ndarray) -> dict[str, np.ndarray]:
    P = P / P.sum(axis=1, keepdims=True)
    srt = np.sort(P, axis=1)
    ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(axis=1) / np.log(P.shape[1])
    return {'msp': srt[:, -1], 'neg_entropy': 1.0 - ent, 'margin': srt[:, -1] - srt[:, -2]}


def agreement_score(pred_of: dict[str, np.ndarray], model: str) -> np.ndarray:
    others = [m for m in pred_of if m != model]
    return np.mean([pred_of[m] == pred_of[model] for m in others], axis=0)


class DistanceModel:
    """학습 행으로만 적합하는 특징 공간 거리. 특징은 채널별로 표준화한 상대 반사율 18채널이다(통계는 학습 행)."""

    def fit(self, X, y):
        self.mu_, self.sd_ = X.mean(axis=0), X.std(axis=0)
        Z = (X - self.mu_) / self.sd_
        self.nn_ = NearestNeighbors(n_neighbors=KNN_K).fit(Z)
        self.classes_ = np.unique(y)
        self.means_ = np.stack([Z[y == c].mean(axis=0) for c in self.classes_])
        resid = np.vstack([Z[y == c] - Z[y == c].mean(axis=0) for c in self.classes_])
        self.precision_ = LedoitWolf().fit(resid).precision_          # 채널 간 상관이 높아 공분산을 수축 추정한다
        return self

    def scores(self, X) -> dict[str, np.ndarray]:
        Z = (X - self.mu_) / self.sd_
        d_knn = self.nn_.kneighbors(Z)[0].mean(axis=1)
        diff = Z[:, None, :] - self.means_[None, :, :]
        d_maha = np.sqrt(np.einsum('nci,ij,ncj->nc', diff, self.precision_, diff)).min(axis=1)
        return {'knn': -d_knn, 'mahalanobis': -d_maha}


# ----------------------------------------------------------------------------- Risk-Coverage와 임계값

def risk_coverage(score: np.ndarray, correct: np.ndarray) -> dict:
    """점수가 높은 순으로 받아들일 때의 누적 위험. AURC는 모든 Coverage 단계의 위험 평균이다."""
    order = np.argsort(-score, kind='stable')
    err = (~correct[order]).astype(float)
    n = len(err)
    risk = np.cumsum(err) / np.arange(1, n + 1)
    best = np.cumsum(np.sort(err)) / np.arange(1, n + 1)             # 오답을 맨 뒤로 미룬 이상적인 순서
    out = {'aurc': float(risk.mean()), 'aurc_optimal': float(best.mean()), 'e_aurc': float(risk.mean() - best.mean()),
           'aurc_random': float(err.mean()), 'coverage': np.arange(1, n + 1) / n, 'risk': risk}
    out['auroc_error_detection'] = float(roc_auc_score(correct, score)) if 0 < correct.sum() < n else float('nan')
    return out


def fit_threshold(score: np.ndarray, correct: np.ndarray, rule: str) -> tuple[float, bool]:
    """보정용 행에서 임계값을 정한다. (임계값, 목표 달성 여부). 수락 조건은 score >= 임계값."""
    if rule == 'cov80':
        return float(np.quantile(score, 1 - COVERAGE_GOAL)), True
    order = np.argsort(-score, kind='stable')
    s, c = score[order], correct[order].astype(float)
    last = np.r_[s[1:] != s[:-1], True]                               # 같은 점수 묶음의 마지막 위치에서만 자를 수 있다
    n_acc = np.flatnonzero(last) + 1
    acc = np.cumsum(c)[last] / n_acc
    ok = acc >= TARGET_ACC
    if ok.any():
        i = np.flatnonzero(ok).max()                                  # 조건을 만족하는 가장 넓은 Coverage
        return float(s[n_acc[i] - 1]), True
    wide = n_acc >= MIN_COVERAGE * len(s)
    i = np.flatnonzero(wide)[np.argmax(acc[wide])]
    return float(s[n_acc[i] - 1]), False


def selective_metrics(accept: np.ndarray, correct: np.ndarray) -> dict:
    n, n_acc, n_err = len(correct), int(accept.sum()), int((~correct).sum())
    sel_acc = float(correct[accept].mean()) if n_acc else float('nan')
    return {'n': n, 'n_accepted': n_acc, 'coverage': n_acc / n, 'abstention_rate': 1 - n_acc / n,
            'accuracy_without_abstention': float(correct.mean()), 'selective_accuracy': sel_acc,
            'selective_risk': float('nan') if not n_acc else 1 - sel_acc,
            'errors_total': n_err, 'errors_accepted': int((~correct & accept).sum()),
            'error_reduction_rate': float((~correct & ~accept).sum() / n_err) if n_err else float('nan'),
            'correct_rejected_rate': float((correct & ~accept).sum() / max(int(correct.sum()), 1))}


# ----------------------------------------------------------------------------- 실행

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gar, rep = external.load_garments(), external.load_reproducibility_checked()
    proto = tomllib.loads((config.CONFIG_DIR / 'garment_adaptation_protocol_v2.toml').read_text(encoding='utf-8'))
    test_ids = set(proto['primary_split']['test'])
    gid = gar['group_id'].to_numpy()
    rc_rows, curve_rows, thr_rows, cls_rows, new_rows, unit_rows, dom_rows, score_frames, dist_rows = [], [], [], [], [], [], [], [], []
    no_proba = set()
    for white in WHITES:
        X_rep, X_gar = external.new_batch_inputs(rep, white)['refl'], external.new_batch_inputs(gar, white)['refl']
        for target in TARGETS:
            data = external.fabric_data(target, white)
            classes, y, fold, groups = data.classes, data.y, data.outer_fold, data.groups
            row_of = {s: i for i, s in enumerate(data.sample_id)}
            rep_row = np.array([row_of[s] for s in rep['sample_id']])
            pred, proba = {}, {}
            for m in MODEL_KEYS:
                s = external.stored_predictions(m, target, white)
                assert (s['sample_id'].to_numpy() == data.sample_id).all()
                pred[m] = np.array([classes.index(v) for v in s['y_pred']])
                P = s[[f'proba_{c}' for c in classes]].to_numpy(dtype=float)
                if np.isfinite(P).all():
                    proba[m] = P
                else:
                    no_proba.add(m)
            votes = np.stack([np.eye(len(classes))[pred[m]] for m in MODEL_KEYS]).sum(axis=0)
            pred['majority_vote15'] = votes.argmax(axis=1)

            # 거리 점수: Outer Fold의 학습 행으로 적합 → 그 Fold의 평가 행, 재측정, 의류에 적용
            dist = {k: np.full(len(y), np.nan) for k in ('knn', 'mahalanobis')}
            dist_rep = {k: np.full(len(rep), np.nan) for k in dist}
            dist_rep_orig = {k: np.full(len(rep), np.nan) for k in dist}
            dist_gar = {k: [] for k in dist}
            for k, train, test in outer_splits(groups, data.folds):
                dm = DistanceModel().fit(data.X['refl'][train], y[train])
                for name, v in dm.scores(data.X['refl'][test]).items():
                    dist[name][test] = v
                held = fold[rep_row] == k                                 # 이 Fold에서 그 MASTER가 학습에 없었던 재현성 시료
                assert not set(groups[train]) & set(rep['split_group_id'][held])
                if held.any():
                    for name, v in dm.scores(X_rep[held]).items():
                        dist_rep[name][held] = v
                        dist_rep_orig[name][held] = dist[name][rep_row[held]]
                for name, v in dm.scores(X_gar).items():
                    dist_gar[name].append(v)
            dist_gar = {name: np.mean(v, axis=0) for name, v in dist_gar.items()}

            frozen = {m: json.loads((FROZEN / f'{m}__{target}__{white}.json').read_text(encoding='utf-8')) for m in MODEL_KEYS}
            for m in MODEL_KEYS:                                           # 캐시의 재현성 행은 Fold 순서다. 측정 순서(rep)로 다시 맞춘다
                by_id = {r['physical_id']: r for r in frozen[m]['reproducibility']}
                frozen[m]['reproducibility'] = [by_id[i] for i in rep['physical_id']]
                assert [r['sample_id'] for r in frozen[m]['reproducibility']] == rep['sample_id'].tolist()
                assert [r['y_true'] for r in frozen[m]['reproducibility']] == rep[f'label_{target}'].tolist()
                assert [r['outer_fold'] for r in frozen[m]['reproducibility']] == fold[rep_row].tolist()
            g_piece_proba = {m: np.array(frozen[m]['garment_proba_by_fold']).mean(axis=0) for m in MODEL_KEYS}
            g_piece_pred = {m: g_piece_proba[m].argmax(axis=1) for m in MODEL_KEYS}
            g_votes = np.stack([np.eye(len(classes))[g_piece_pred[m]] for m in MODEL_KEYS]).sum(axis=0)
            g_piece_pred['majority_vote15'] = g_votes.argmax(axis=1)
            r_pred = {m: {w: np.array([classes.index(r[f'pred_{w}']) for r in frozen[m]['reproducibility']]) for w in ('original', 'remeasured')} for m in MODEL_KEYS}
            for w in ('original', 'remeasured'):
                rv = np.stack([np.eye(len(classes))[r_pred[m][w]] for m in MODEL_KEYS]).sum(axis=0)
                r_pred.setdefault('majority_vote15', {})[w] = rv.argmax(axis=1)
            yg = np.array([classes.index(v) for v in gar[f'label_{target}']])
            yr = np.array([classes.index(v) for v in rep[f'label_{target}']])
            g_order = sorted(set(gid), key=lambda g: (len(g), g))
            g_true = np.array([yg[gid == g][0] for g in g_order])

            for m in [*MODEL_KEYS, 'majority_vote15']:
                correct = pred[m] == y
                sc = {**(prob_scores(proba[m]) if m in proba else {}), 'agreement': agreement_score(pred, m) if m != 'majority_vote15' else votes.max(axis=1) / len(MODEL_KEYS),
                      **dist}
                # 새 배치 점수
                has_p = m in proba and frozen.get(m, {}).get('has_proba', False)
                sc_g = {**(prob_scores(g_piece_proba[m]) if has_p else {}),
                        'agreement': agreement_score(g_piece_pred, m) if m != 'majority_vote15' else g_votes.max(axis=1) / len(MODEL_KEYS), **dist_gar}
                sc_r = {}
                for w, dd in (('original', dist_rep_orig), ('remeasured', dist_rep)):
                    pr = np.array([r[f'proba_{w}'] for r in frozen[m]['reproducibility']], dtype=float) if has_p else None
                    sc_r[w] = {**(prob_scores(pr) if has_p else {}),
                               'agreement': (np.mean([r_pred[o][w] == r_pred[m][w] for o in MODEL_KEYS if o != m], axis=0) if m != 'majority_vote15'
                                             else np.stack([np.eye(len(classes))[r_pred[o][w]] for o in MODEL_KEYS]).sum(axis=0).max(axis=1) / len(MODEL_KEYS)), **dd}
                g_pred_piece = g_piece_pred[m]
                if m in MODEL_KEYS:
                    _, g_proba = external.garment_level(g_piece_proba[m], gid)
                    g_pred = g_proba.argmax(axis=1)
                else:                                                     # 다수결: 조각 5개의 표를 합친다
                    g_pred = np.array([g_votes[gid == g].sum(axis=0).argmax() for g in g_order])
                    g_proba = None
                base = {'white': white, 'target': target, 'model': m}
                if m in FOCUS:
                    f = pd.DataFrame({**base, 'sample_id': data.sample_id, 'group_id': groups, 'outer_fold': fold, 'y_true': data.y_label,
                                      'y_pred': np.array(classes)[pred[m]], 'correct': correct})
                    for name, v in sc.items():
                        f[f'score_{name}'] = np.round(v, 6)
                    score_frames.append(f)
                for name, s_oof in sc.items():
                    rc = risk_coverage(s_oof, correct)
                    rc_rows.append({**base, 'score': name, 'n': len(y), 'accuracy': float(correct.mean()), 'aurc': rc['aurc'], 'aurc_optimal': rc['aurc_optimal'],
                                    'e_aurc': rc['e_aurc'], 'aurc_random_order': rc['aurc_random'], 'auroc_error_detection': rc['auroc_error_detection']})
                    if m in FOCUS:
                        for c in np.round(np.linspace(0.05, 1.0, 96), 2):
                            i = min(int(np.ceil(c * len(y))) - 1, len(y) - 1)
                            curve_rows.append({**base, 'score': name, 'coverage': float(c), 'selective_risk': float(rc['risk'][i]), 'selective_accuracy': float(1 - rc['risk'][i])})
                    for rule in RULES:
                        accept, met = np.zeros(len(y), bool), []
                        for k in range(config.N_OUTER_FOLDS):
                            cal, te = fold != k, fold == k
                            t, ok = fit_threshold(s_oof[cal], correct[cal], rule)
                            accept[te] = s_oof[te] >= t
                            met.append(ok)
                        sm = selective_metrics(accept, correct)
                        per_fold_sel = [float(correct[(fold == k) & accept].mean()) if ((fold == k) & accept).any() else np.nan for k in range(config.N_OUTER_FOLDS)]
                        fully_rejected = int((pd.Series(accept).groupby(groups).sum() == 0).sum())
                        thr_rows.append({**base, 'score': name, 'rule': rule, **sm, 'folds_target_met': int(sum(met)),
                                         'selective_accuracy_fold_min': float(np.nanmin(per_fold_sel)), 'selective_accuracy_fold_max': float(np.nanmax(per_fold_sel)),
                                         'coverage_fold_min': float(min(accept[fold == k].mean() for k in range(5))), 'coverage_fold_max': float(max(accept[fold == k].mean() for k in range(5))),
                                         'masters_fully_abstained': fully_rejected})
                        if m in FOCUS:
                            for ci, c in enumerate(classes):
                                mk = y == ci
                                cls_rows.append({**base, 'score': name, 'rule': rule, 'true_class': c, 'n': int(mk.sum()), 'abstention_rate': float(1 - accept[mk].mean()),
                                                 'accuracy_without_abstention': float(correct[mk].mean()),
                                                 'selective_accuracy': float(correct[mk & accept].mean()) if (mk & accept).any() else np.nan})
                        # ---- 새 배치: 원단 OOF 전체로 정한 임계값 하나를 그대로 적용 ----
                        t_all, ok_all = fit_threshold(s_oof, correct, rule)
                        if name not in sc_g:
                            continue
                        for w in ('original', 'remeasured'):
                            c_r = r_pred[m][w] == yr
                            a_r = sc_r[w][name] >= t_all
                            new_rows.append({**base, 'score': name, 'rule': rule, 'threshold_all_fabric_oof': t_all, 'threshold_target_met': ok_all,
                                             'set': f'reproducibility_{w}', 'unit': 'sample', **selective_metrics(a_r, c_r)})
                        c_p, a_p = g_pred_piece == yg, sc_g[name] >= t_all
                        new_rows.append({**base, 'score': name, 'rule': rule, 'threshold_all_fabric_oof': t_all, 'threshold_target_met': ok_all,
                                         'set': 'garment_pieces70', 'unit': 'piece', **selective_metrics(a_p, c_p)})
                        if name in PROB_SCORES and g_proba is not None:    # 의류 단위 확률(조각 평균)에서 다시 계산
                            g_score = prob_scores(g_proba)[name]
                        else:                                              # 거리·일치 점수는 조각 5개의 평균
                            g_score = np.array([sc_g[name][gid == g].mean() for g in g_order])
                        c_g, a_g = g_pred == g_true, g_score >= t_all
                        is_test = np.array([g in test_ids for g in g_order])
                        for set_name, mk in (('garment_all14', np.ones(len(g_order), bool)), ('garment_adapt6', ~is_test), ('garment_test8', is_test)):
                            new_rows.append({**base, 'score': name, 'rule': rule, 'threshold_all_fabric_oof': t_all, 'threshold_target_met': ok_all,
                                             'set': set_name, 'unit': 'garment', **selective_metrics(a_g[mk], c_g[mk])})
                        if m in FOCUS:
                            unit_rows += [{**base, 'score': name, 'rule': rule, 'group_id': g, 'role': 'garment_test' if g in test_ids else 'garment_adapt',
                                           'label': classes[t_], 'pred': classes[p_], 'correct': bool(p_ == t_), 'score_value': float(sv), 'threshold': t_all, 'accepted': bool(sv >= t_all)}
                                          for g, t_, p_, sv in zip(g_order, g_true, g_pred, g_score)]
                    # ---- 도메인 구분(원단 OOF 대 새 배치): 오분류 검출과는 다른 질문 ----
                    if name in sc_g:
                        lab = np.r_[np.ones(len(y)), np.zeros(len(yg))]
                        dom_rows.append({**base, 'score': name, 'fabric_oof_median': float(np.median(s_oof)), 'garment_piece_median': float(np.median(sc_g[name])),
                                         'remeasured_median': float(np.median(sc_r['remeasured'][name])), 'remeasured_original_median': float(np.median(sc_r['original'][name])),
                                         'auroc_fabric_vs_garment': float(roc_auc_score(lab, np.r_[s_oof, sc_g[name]])),
                                         'garment_share_below_fabric_p05': float((sc_g[name] < np.quantile(s_oof, 0.05)).mean()),
                                         'remeasured_lower_than_original': int((sc_r['remeasured'][name] < sc_r['original'][name]).sum()), 'n_remeasured': len(yr)})
            for name in dist:                                              # 거리 점수 자체의 분포(모델과 무관)
                dist_rows += [{'white': white, 'target': target, 'score': name, 'set': 'fabric_oof', 'unit_id': s, 'value': float(v)} for s, v in zip(data.sample_id, dist[name])]
                dist_rows += [{'white': white, 'target': target, 'score': name, 'set': 'garment_piece', 'unit_id': s, 'value': float(v)} for s, v in zip(gar['sample_id'], dist_gar[name])]
                dist_rows += [{'white': white, 'target': target, 'score': name, 'set': 'remeasured', 'unit_id': s, 'value': float(v)} for s, v in zip(rep['physical_id'], dist_rep[name])]
                dist_rows += [{'white': white, 'target': target, 'score': name, 'set': 'remeasured_original', 'unit_id': s, 'value': float(v)} for s, v in zip(rep['physical_id'], dist_rep_orig[name])]
            print(f'[완료] {white} {target}', flush=True)

    rc = pd.DataFrame(rc_rows); rc.to_csv(OUT / 'risk_coverage_summary.csv', index=False, encoding='utf-8-sig')
    curves = pd.DataFrame(curve_rows); curves.to_csv(OUT / 'risk_coverage_curves.csv', index=False, encoding='utf-8-sig')
    thr = pd.DataFrame(thr_rows); thr.to_csv(OUT / 'threshold_results.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(cls_rows).to_csv(OUT / 'classwise_abstention.csv', index=False, encoding='utf-8-sig')
    new = pd.DataFrame(new_rows); new.to_csv(OUT / 'new_batch_application.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(unit_rows).to_csv(OUT / 'garment_unit_decisions.csv', index=False, encoding='utf-8-sig')
    dom = pd.DataFrame(dom_rows); dom.to_csv(OUT / 'domain_shift_scores.csv', index=False, encoding='utf-8-sig')
    pd.concat(score_frames, ignore_index=True).to_csv(OUT / 'scores_oof_focus_models.csv', index=False, encoding='utf-8-sig')
    dd = pd.DataFrame(dist_rows); dd.to_csv(OUT / 'distance_scores.csv', index=False, encoding='utf-8-sig')
    external.write_json(OUT / 'summary.json', {
        'experiment_id': 'E-025', 'git_commit': git_commit(), 'scores': list(SCORES), 'rules': {'acc95': f'보정용 행의 Selective Accuracy ≥ {TARGET_ACC}인 가장 넓은 Coverage', 'cov80': f'Coverage {COVERAGE_GOAL:.0%} 목표'},
        'calibration': 'Outer Fold k의 임계값은 나머지 4개 Fold의 OOF로 정함(교차 적합, 엄밀한 Inner OOF 아님). 새 배치에는 원단 OOF 전체의 임계값 하나를 적용',
        'models_without_probability': sorted(no_proba), 'focus_models': list(FOCUS), 'garment_label_version': gar['label_version'].iloc[0],
        'test_garments_used_for_selection': False, 'reproducibility_rows_used_for_selection': False,
        'limits': ['OOD로 볼 수 있는 사례는 5차 배치의 의류 14벌과 재측정 10건뿐이다. OOD 검출 성능을 입증한 것이 아니다.',
                   '원단 대 의류의 AUROC는 도메인(배치·대상·색) 구분이지 오분류 검출 성능이 아니다. 의류는 모두 흰색이다.',
                   '원단 OOF의 정확도 자체가 소재-배치 교란으로 낙관적이다. 같은 임계값이 새 배치에서 같은 Selective Accuracy를 보장하지 않는다.']})
    figures(curves, rc, thr, new, dd)
    pd.set_option('display.width', 250)
    show = thr[thr['model'].isin(FOCUS)][['white', 'target', 'model', 'score', 'rule', 'coverage', 'accuracy_without_abstention', 'selective_accuracy', 'error_reduction_rate', 'folds_target_met']]
    print(show.round(3).to_string(index=False))
    print(new[(new['model'] == 'tabicl') & (new['score'] == 'msp')][['white', 'target', 'rule', 'set', 'n', 'n_accepted', 'accuracy_without_abstention', 'selective_accuracy', 'errors_total', 'errors_accepted']].round(3).to_string(index=False))


def figures(curves, rc, thr, new, dd) -> None:
    plotting.setup()
    # 그림 1: Risk-Coverage Curve (TabICL, 점수별)
    fig, axes = plotting.new_figure(10.5, 6.6, ncols=2, nrows=2, sharex=True)
    for i, white in enumerate(WHITES):
        for j, target in enumerate(TARGETS):
            ax = axes[i, j]
            d = curves[(curves.white == white) & (curves.target == target) & (curves.model == 'tabicl')]
            for s_i, name in enumerate(SCORES):
                c = d[d.score == name]
                ax.plot(c['coverage'], c['selective_risk'], color=plotting.SERIES[s_i], label=SCORE_KO[name], lw=1.8)
            base = float(d[d.coverage == 1.0]['selective_risk'].iloc[0])
            ax.axhline(base, color=plotting.INK2, lw=0.8, ls=':')
            ax.set_ylim(0, None)
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'} · White {'배치별' if white == 'per_batch' else '공통'} (보류 없음 위험 {base:.3f})", fontsize=9.5)
            if i == 1:
                ax.set_xlabel('Coverage (판정한 시료의 비율)')
            if j == 0:
                ax.set_ylabel('Selective Risk (판정한 것 중 오답 비율)')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=6, frameon=False, fontsize=8.5)
    plotting.caption(fig, 'TabICL의 Outer 5-Fold OOF 예측(원단 1,678개)을 신뢰 점수가 높은 순으로 받아들였을 때의 오답 비율. 곡선이 아래에 있을수록 보류가 오답을 잘 걸러 낸다.\n'
                          '점선은 보류하지 않을 때의 위험. 거리 점수는 표준화한 반사율 18채널에서 학습 Fold로만 적합했다. 소재와 배치가 겹친 데이터의 교차검증이라 위험 수준 자체가 낙관적이다.')
    plotting.save_all(fig, OUT / 'fig_risk_coverage.png', data=curves[curves.model == 'tabicl'])

    # 그림 2: 고정 임계값(acc95, 최대 확률)을 새 배치에 적용 — Coverage와 Selective Accuracy
    sets = [('fabric_oof', '원단 OOF\n(교차 적합)'), ('reproducibility_original', '재현성 10\n기존 측정'), ('reproducibility_remeasured', '재현성 10\n재측정'),
            ('garment_pieces70', '의류 조각\n70'), ('garment_all14', '의류\n14벌')]
    fig, axes = plotting.new_figure(11.0, 6.4, ncols=2, nrows=2, sharey=True)
    rows = []
    for i, white in enumerate(WHITES):
        for j, target in enumerate(TARGETS):
            ax = axes[i, j]
            t = thr[(thr.white == white) & (thr.target == target) & (thr.model == 'tabicl') & (thr.score == 'msp') & (thr.rule == 'acc95')].iloc[0]
            n = new[(new.white == white) & (new.target == target) & (new.model == 'tabicl') & (new.score == 'msp') & (new.rule == 'acc95')].set_index('set')
            recs = [('fabric_oof', t)] + [(s, n.loc[s]) for s, _ in sets[1:]]
            x = np.arange(len(sets))
            cov = [float(r['coverage']) for _, r in recs]
            sel = [float(r['selective_accuracy']) for _, r in recs]
            acc = [float(r['accuracy_without_abstention']) for _, r in recs]
            ax.bar(x - 0.27, acc, width=0.25, color=plotting.SERIES[0], label='보류 없음 정확도')
            ax.bar(x, sel, width=0.25, color=plotting.SERIES[1], label='판정한 것의 정확도')
            ax.bar(x + 0.27, cov, width=0.25, color=plotting.AXIS, label='Coverage')
            for xi, (_, r) in zip(x, recs):
                if np.isfinite(float(r['selective_accuracy'])):
                    ax.text(xi, float(r['selective_accuracy']) + 0.02, f"{int(r['n_accepted'] - r['errors_accepted'])}/{int(r['n_accepted'])}", ha='center', fontsize=7, color=plotting.INK2)
                else:
                    ax.text(xi - 0.12, 0.02, '0건 판정', ha='left', fontsize=7, color=plotting.INK2)
                rows.append({'white': white, 'target': target, 'set': _, **{k: r[k] for k in ('n', 'n_accepted', 'coverage', 'accuracy_without_abstention', 'selective_accuracy', 'errors_total', 'errors_accepted')}})
            ax.axhline(TARGET_ACC, color=plotting.INK2, lw=0.8, ls=':')
            ax.set_xticks(x, [s for _, s in sets], fontsize=7.5); ax.set_ylim(0, 1.15)
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'} · White {'배치별' if white == 'per_batch' else '공통'}", fontsize=9.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=8.5)
    plotting.caption(fig, 'TabICL, 점수 = 최대 확률, 규칙 = "원단 보정 행에서 판정한 것의 정확도 95% 이상"(점선). 주황 막대 위 숫자는 판정한 것 중 정답 수/판정 수.\n'
                          '새 배치(재현성 재측정, 의류)에는 원단 OOF 전체로 정한 임계값을 그대로 썼다. 의류로 임계값을 맞추지 않았다. 의류 14벌·재측정 10건은 수가 작아 비율이 크게 흔들린다.')
    plotting.save_all(fig, OUT / 'fig_fixed_threshold_new_batch.png', data=pd.DataFrame(rows))

    # 그림 3: 거리 점수 분포 — 원단 OOF 대 의류 대 재측정 (대분류 기준 거리 모델)
    fig, axes = plotting.new_figure(10.5, 5.8, ncols=2, nrows=2)
    for i, white in enumerate(WHITES):
        for j, name in enumerate(('knn', 'mahalanobis')):
            ax = axes[i, j]
            d = dd[(dd.white == white) & (dd.target == 'major3') & (dd.score == name)]
            v = {s: -d[d['set'] == s]['value'].to_numpy() for s in ('fabric_oof', 'garment_piece', 'remeasured', 'remeasured_original')}
            hi = np.quantile(np.r_[v['fabric_oof'], v['garment_piece']], 0.995)
            bins = np.linspace(0, hi, 40)
            ax.hist(np.clip(v['fabric_oof'], 0, hi), bins=bins, density=True, color=plotting.SERIES[0], alpha=0.55, label='원단 OOF 1,678')
            ax.hist(np.clip(v['garment_piece'], 0, hi), bins=bins, density=True, color=plotting.SERIES[1], alpha=0.55, label='의류 조각 70')
            top = ax.get_ylim()[1]
            ax.plot(np.clip(v['remeasured_original'], 0, hi), np.full(10, top * 0.86), '|', color=plotting.SERIES[2], ms=11, mew=2, label='재현성 10 기존 측정')
            ax.plot(np.clip(v['remeasured'], 0, hi), np.full(10, top * 0.94), '|', color=plotting.SERIES[6], ms=11, mew=2, label='재현성 10 재측정')
            ax.set_title(f"{'kNN 거리(가까운 학습 시료 5개 평균)' if name == 'knn' else 'Mahalanobis 거리(가장 가까운 클래스 중심)'} · White {'배치별' if white == 'per_batch' else '공통'}", fontsize=9.5)
            ax.set_xlabel('학습 원단까지의 거리(표준화한 반사율 18채널)'); ax.set_yticks([])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=4, frameon=False, fontsize=8.5)
    plotting.caption(fig, '거리는 Outer Fold의 학습 행으로만 적합했다(원단은 자기 Fold 밖 모델, 의류는 다섯 모델 평균, 재현성 시료는 그 MASTER가 빠진 Fold 모델). 오른쪽 끝 값은 99.5% 지점에서 잘랐다.\n'
                          '의류는 모두 흰색이고 5차 배치에서만 측정됐다. 거리가 큰 것이 소재 때문인지 배치·색·의류 구조 때문인지는 이 자료로 가를 수 없다.')
    plotting.save_all(fig, OUT / 'fig_distance_scores.png', data=dd[dd.target == 'major3'])


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        main()
