"""평가 지표. 주 지표는 Macro F1이다(D-006).

MASTER 균등 가중 성능(D-023): 시료 가중치를 1/(그 MASTER의 시료 수)로 두어 모든 MASTER가 같은 무게를 갖게 한다.
그룹이 52개뿐이라 구간 추정은 MASTER 단위 부트스트랩으로 한다(시료 단위 부트스트랩은 구간을 지나치게 좁힌다).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score


def group_weights(groups) -> np.ndarray:
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def compute_metrics(y_true, y_pred, classes, groups=None) -> dict:
    y_true, y_pred, classes = np.asarray(y_true), np.asarray(y_pred), list(classes)
    out = {
        'n': int(len(y_true)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=classes, average='macro', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'recall': dict(zip(classes, map(float, recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)))),
        'f1': dict(zip(classes, map(float, f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)))),
        'confusion': confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }
    if groups is not None:
        groups = np.asarray(groups)
        w = group_weights(groups)
        correct = (y_true == y_pred).astype(float)
        per_group = {g: float(correct[groups == g].mean()) for g in np.unique(groups)}
        acc = np.array(list(per_group.values()))
        out.update({
            'master_weighted_macro_f1': float(f1_score(y_true, y_pred, labels=classes, average='macro',
                                                       sample_weight=w, zero_division=0)),
            'master_weighted_accuracy': float(np.average(correct, weights=w)),
            'master_accuracy_min': float(acc.min()),
            'master_accuracy_median': float(np.median(acc)),
            'masters_below_50pct': int((acc < 0.5).sum()),
            'n_masters': int(len(acc)),
            'per_master_accuracy': per_group,
        })
    return out


def per_fold_summary(y_true, y_pred, fold, classes) -> dict:
    y_true, y_pred, fold = np.asarray(y_true), np.asarray(y_pred), np.asarray(fold)
    rows = []
    for k in sorted(np.unique(fold)):
        m = fold == k
        rows.append({'fold': int(k), 'n': int(m.sum()),
                     'macro_f1': float(f1_score(y_true[m], y_pred[m], labels=list(classes), average='macro', zero_division=0)),
                     'balanced_accuracy': float(balanced_accuracy_score(y_true[m], y_pred[m])),
                     'accuracy': float(accuracy_score(y_true[m], y_pred[m]))})
    out = {'folds': rows}
    for key in ('macro_f1', 'balanced_accuracy', 'accuracy'):
        v = np.array([r[key] for r in rows])
        out[f'{key}_mean'], out[f'{key}_sd'] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return out


def group_bootstrap_ci(y_true, y_pred, groups, classes, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """MASTER를 정답 클래스별로 복원 추출해 Macro F1의 백분위 구간을 구한다."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    rng = np.random.default_rng(seed)
    idx_of = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    class_of = {g: y_true[i[0]] for g, i in idx_of.items()}
    by_class = {c: [g for g in idx_of if class_of[g] == c] for c in set(class_of.values())}
    scores = np.empty(n_boot)
    for b in range(n_boot):
        chosen = np.concatenate([np.concatenate([idx_of[g] for g in rng.choice(gs, size=len(gs), replace=True)])
                                 for gs in by_class.values()])
        scores[b] = f1_score(y_true[chosen], y_pred[chosen], labels=list(classes), average='macro', zero_division=0)
    return {'macro_f1_ci_low': float(np.quantile(scores, alpha / 2)), 'macro_f1_ci_high': float(np.quantile(scores, 1 - alpha / 2)),
            'n_boot': n_boot, 'unit': 'MASTER (stratified by class)'}
