"""MASTER(그룹) 단위 Nested Grouped Fold 설계와 검증.

원칙
  - Fold는 그룹(MASTER_ID)의 속성이다. 같은 MASTER의 모든 색상은 항상 같은 쪽에 있다.
  - 분광 값은 전혀 쓰지 않는다. 그룹의 정답(소분류), Calibration 배치, 시료 수만 사용한다.
  - 소분류로 층화하면 대분류도 함께 층화된다(대분류는 소분류의 합집합).
  - 나일론은 Calibration 배치 2·3에 걸쳐 있으므로 (소분류, 배치)를 세부 층으로 삼아 고르게 나눈다.
  - 그룹 수가 Fold 수 이상인 클래스는 모든 Fold에 최소 1개 그룹이 들어간다(차이 최대 1).
  - 후보 배정 n_candidates개 중 Fold별·클래스별 시료 수가 가장 고른 것을 고른다(시드 고정, 결정적).

산출 형식(그룹당 1행): outer_fold, inner_fold_outer{k}
  inner_fold_outer{k}는 outer_fold == k를 평가용으로 뺐을 때 남은 그룹의 내부 Fold 번호이며,
  평가용 그룹에서는 -1이다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

GROUP_COLUMNS = ['group_id', 'label_major3', 'label_minor5', 'calibration_batch_no', 'n_samples']


def group_table(samples: pd.DataFrame, group_col: str = 'split_group_id') -> pd.DataFrame:
    """시료 표에서 그룹당 1행 표를 만든다. 그룹 안에서 정답·배치가 하나인지 확인한다."""
    g = samples.groupby(group_col, sort=True)
    for col in ('label_major3', 'label_minor5', 'calibration_batch_no'):
        if not g[col].nunique().eq(1).all():
            raise ValueError(f'한 그룹 안에 {col} 값이 여러 개 있다. 그룹 단위 층화를 할 수 없다.')
    out = g.agg(label_major3=('label_major3', 'first'), label_minor5=('label_minor5', 'first'),
                calibration_batch_no=('calibration_batch_no', 'first'), n_samples=(group_col, 'size')).reset_index()
    return out.rename(columns={group_col: 'group_id'})[GROUP_COLUMNS]


def _imbalance(fold_of: np.ndarray, classes: np.ndarray, sizes: np.ndarray, n_folds: int) -> float:
    """Fold별 시료 수의 변동계수를 전체와 클래스별로 더한 값(작을수록 고름)."""
    score = 0.0
    totals = np.bincount(fold_of, weights=sizes, minlength=n_folds)
    score += totals.std() / totals.mean()
    for c in np.unique(classes):
        m = classes == c
        t = np.bincount(fold_of[m], weights=sizes[m], minlength=n_folds)
        score += t.std() / t.mean()
    return float(score)


def assign_folds(groups: pd.DataFrame, n_folds: int, seed: int, n_candidates: int = 5000) -> tuple[np.ndarray, dict]:
    """그룹에 Fold 번호를 배정한다. 반환: (fold 배열, 선택 정보)."""
    groups = groups.reset_index(drop=True)
    classes = groups['label_minor5'].to_numpy()
    strata = groups['calibration_batch_no'].to_numpy()
    sizes = groups['n_samples'].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    class_index = {c: np.flatnonzero(classes == c) for c in sorted(set(classes))}
    best, best_score = None, np.inf
    for _ in range(n_candidates):
        fold_of = np.full(len(groups), -1)
        for c, idx in class_index.items():
            # 세부 층(배치) 순서대로 이어 붙여 돌려가며 배정 -> 클래스·세부 층 모두 Fold 간 차이 최대 1
            order = np.concatenate([rng.permutation(idx[strata[idx] == s]) for s in sorted(set(strata[idx]))])
            fold_order = rng.permutation(n_folds)
            fold_of[order] = fold_order[np.arange(len(order)) % n_folds]
        score = _imbalance(fold_of, classes, sizes, n_folds)
        if score < best_score:
            best, best_score = fold_of, score
    return best, {'seed': seed, 'n_candidates': n_candidates, 'imbalance_score': best_score}


def make_folds(samples: pd.DataFrame, n_outer: int = config.N_OUTER_FOLDS, n_inner: int = config.N_INNER_FOLDS,
               seed: int = config.FOLD_SEED, n_candidates: int = 5000) -> tuple[pd.DataFrame, dict]:
    groups = group_table(samples)
    outer, info = assign_folds(groups, n_outer, seed, n_candidates)
    folds = groups.copy()
    folds['outer_fold'] = outer
    selection = {'outer': info, 'inner': {}}
    for k in range(n_outer):
        train = folds['outer_fold'].to_numpy() != k
        inner, inner_info = assign_folds(groups[train], n_inner, seed + 1000 * (k + 1), n_candidates)
        col = np.full(len(folds), -1)
        col[train] = inner
        folds[f'inner_fold_outer{k}'] = col
        selection['inner'][str(k)] = inner_info
    return folds, selection


def sample_folds(samples: pd.DataFrame, folds: pd.DataFrame, group_col: str = 'split_group_id') -> pd.DataFrame:
    """시료(COLOR_ID) 단위 Fold 표. 그룹 표를 그대로 펼친 것이다."""
    fold_cols = [c for c in folds.columns if c.startswith(('outer_fold', 'inner_fold'))]
    out = samples[['sample_id', group_col, 'physical_id']].rename(columns={group_col: 'group_id'})
    out = out.merge(folds[['group_id'] + fold_cols], on='group_id', how='left', validate='many_to_one')
    if out[fold_cols].isna().any().any():
        raise ValueError('Fold가 배정되지 않은 시료가 있다.')
    return out.astype({c: 'int64' for c in fold_cols})


def validate_folds(folds: pd.DataFrame, samples: pd.DataFrame | None = None,
                   n_outer: int = config.N_OUTER_FOLDS, n_inner: int = config.N_INNER_FOLDS) -> dict:
    """Fold 표의 구조 검사. 반환값의 'errors'가 비어 있어야 한다."""
    errors: list[str] = []
    f = folds
    if not f['group_id'].is_unique:
        errors.append('그룹이 중복되어 있다(한 그룹이 여러 Fold에 속할 수 있음).')
    if set(f['outer_fold']) != set(range(n_outer)):
        errors.append(f"outer_fold 값 집합이 0..{n_outer - 1}이 아니다.")
    if samples is not None:
        if set(samples['split_group_id']) != set(f['group_id']):
            errors.append('시료 표의 그룹 집합과 Fold 표의 그룹 집합이 다르다.')
        counts = samples.groupby('split_group_id').size()
        if not (counts.reindex(f['group_id']).to_numpy() == f['n_samples'].to_numpy()).all():
            errors.append('n_samples가 시료 표와 다르다.')

    report = {'outer': [], 'inner': []}
    targets = {'major3': config.MAJOR3_CLASSES, 'minor5': config.MINOR5_CLASSES}

    def describe(part: pd.DataFrame) -> dict:
        d = {'groups': int(len(part)), 'samples': int(part['n_samples'].sum())}
        for t, classes in targets.items():
            col = f'label_{t}'
            d[f'{t}_groups'] = {c: int((part[col] == c).sum()) for c in classes}
            d[f'{t}_samples'] = {c: int(part.loc[part[col] == c, 'n_samples'].sum()) for c in classes}
        d['calibration_batches'] = sorted(int(b) for b in part['calibration_batch_no'].unique())
        return d

    def check_classes(part: pd.DataFrame, where: str) -> None:
        for t, classes in targets.items():
            missing = [c for c in classes if not (part[f'label_{t}'] == c).any()]
            if missing:
                errors.append(f'{where}: {t} 클래스 없음 {missing}')

    for k in range(n_outer):
        test, train = f[f['outer_fold'] == k], f[f['outer_fold'] != k]
        if set(test['group_id']) & set(train['group_id']):
            errors.append(f'outer {k}: 학습과 평가에 같은 그룹이 있다.')
        check_classes(test, f'outer {k} 평가')
        check_classes(train, f'outer {k} 학습')
        report['outer'].append({'outer_fold': k, 'test': describe(test), 'train': describe(train)})
        col = f'inner_fold_outer{k}'
        if col not in f.columns:
            errors.append(f'{col} 컬럼이 없다.')
            continue
        if not (test[col] == -1).all():
            errors.append(f'outer {k}: 평가용 그룹에 내부 Fold가 배정되어 있다(누수).')
        if set(train[col]) != set(range(n_inner)):
            errors.append(f'outer {k}: 내부 Fold 값 집합이 0..{n_inner - 1}이 아니다.')
        for j in range(n_inner):
            val, fit = train[train[col] == j], train[train[col] != j]
            if set(val['group_id']) & set(fit['group_id']):
                errors.append(f'outer {k} inner {j}: 적합과 검증에 같은 그룹이 있다.')
            check_classes(val, f'outer {k} inner {j} 검증')
            check_classes(fit, f'outer {k} inner {j} 적합')
            report['inner'].append({'outer_fold': k, 'inner_fold': j, 'validation': describe(val), 'fit': describe(fit)})

    # 나일론의 배치 2 그룹(3개)이 서로 다른 외부 Fold에 흩어졌는지: 배치 간 일반화를 여러 Fold에서 볼 수 있게 한다.
    nylon_b = f[f['label_minor5'] == 'nylon'].groupby('calibration_batch_no')['outer_fold'].apply(lambda s: sorted(s))
    report['nylon_outer_folds_by_calibration_batch'] = {str(k): [int(x) for x in v] for k, v in nylon_b.items()}
    report['errors'] = errors
    return report
