"""공통 Fold 파일을 읽어 누수 없는 분할 인덱스를 만드는 도구.

모든 모달리티(분광, 현미경, 유전율, 융합)가 같은 Fold 파일을 그룹 ID로 조인해 쓴다.
행 번호나 파일명으로 Fold를 정하지 않는다.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from . import config


def load_folds(version: str = 'v1', path: Path | None = None) -> pd.DataFrame:
    path = path or (config.SPLITS_DIR / f'folds_{version}_master.csv')
    return pd.read_csv(path, dtype={'group_id': str}, encoding='utf-8-sig')


def assert_group_disjoint(groups_a, groups_b, where: str = '') -> None:
    shared = set(map(str, groups_a)) & set(map(str, groups_b))
    if shared:
        raise AssertionError(f'그룹 누수{(" (" + where + ")") if where else ""}: {sorted(shared)[:5]} 외 {max(len(shared) - 5, 0)}건')


def _fold_of(group_ids, folds: pd.DataFrame, column: str) -> np.ndarray:
    mapping = dict(zip(folds['group_id'].astype(str), folds[column]))
    missing = sorted({str(g) for g in group_ids} - set(mapping))
    if missing:
        raise KeyError(f'Fold 파일에 없는 그룹: {missing[:5]} (총 {len(missing)}개). 새 그룹은 기존 Fold에 임의 배정하지 않는다.')
    return np.array([mapping[str(g)] for g in group_ids])


def outer_splits(group_ids, folds: pd.DataFrame) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """(k, 학습 행 인덱스, 평가 행 인덱스)를 차례로 낸다."""
    group_ids = np.asarray(group_ids)
    fold = _fold_of(group_ids, folds, 'outer_fold')
    for k in sorted(folds['outer_fold'].unique()):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert_group_disjoint(group_ids[train], group_ids[test], f'outer {k}')
        yield int(k), train, test


def inner_splits(group_ids, folds: pd.DataFrame, outer_fold: int) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """외부 Fold k의 학습 그룹 안에서 (j, 적합 행 인덱스, 검증 행 인덱스)를 낸다.

    인덱스는 전체 배열 기준이다. 외부 평가 그룹의 행은 어느 쪽에도 들어가지 않는다.
    """
    group_ids = np.asarray(group_ids)
    outer = _fold_of(group_ids, folds, 'outer_fold')
    inner = _fold_of(group_ids, folds, f'inner_fold_outer{outer_fold}')
    if ((outer == outer_fold) != (inner == -1)).any():
        raise AssertionError(f'outer {outer_fold}: 내부 Fold 표가 외부 평가 그룹과 맞지 않는다.')
    for j in sorted(set(inner) - {-1}):
        fit, val = np.flatnonzero((inner != j) & (inner != -1)), np.flatnonzero(inner == j)
        assert_group_disjoint(group_ids[fit], group_ids[val], f'outer {outer_fold} inner {j}')
        assert_group_disjoint(group_ids[np.concatenate([fit, val])], group_ids[outer == outer_fold],
                              f'outer {outer_fold} 평가 그룹')
        yield int(j), fit, val


def cross_val_predict_grouped(estimator, X, y, group_ids, folds: pd.DataFrame) -> np.ndarray:
    """외부 Fold별로 추정기를 복제해 학습 행에만 적합하고 평가 행을 예측한다.

    전처리는 반드시 estimator(예: sklearn Pipeline) 안에 넣는다. 그래야 스케일러·MSC 기준 스펙트럼·
    파장 선택이 학습 행에서만 적합된다. 이 함수 밖에서 전체 X에 전처리를 적합하면 누수다.
    """
    X, y = np.asarray(X), np.asarray(y)
    pred = np.empty(len(y), dtype=object)
    for _, train, test in outer_splits(group_ids, folds):
        model = clone(estimator).fit(X[train], y[train])
        pred[test] = model.predict(X[test])
    return pred
