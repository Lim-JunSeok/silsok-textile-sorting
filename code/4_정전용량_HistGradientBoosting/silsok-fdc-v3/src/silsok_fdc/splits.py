"""MASTER_ID 그룹 기반 층화 분할. S7 이후 전용(라벨을 쓴다)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def group_folds(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int, max_tries: int = 200):
    """각 fold에 모든 소재가 들어가는 StratifiedGroupKFold. 조건을 만족할 때까지 시드를 1씩 올린다.

    반환: (fold 번호 배열, 실제로 쓴 시드)
    """
    classes = np.unique(y)
    for k in range(max_tries):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + k)
        fold = np.full(len(y), -1, dtype=int)
        for i, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
            fold[te] = i
        if all(len(np.unique(y[fold == i])) == len(classes) for i in range(n_splits)) and \
           all(len(np.unique(y[fold != i])) == len(classes) for i in range(n_splits)):
            return fold, seed + k
    raise RuntimeError("모든 fold에 모든 소재가 들어가는 분할을 찾지 못했다")


def validate(df: pd.DataFrame, fold_col: str, n_splits: int, label: str = "y", group: str = "master_id") -> dict:
    """그룹 중복, fold별 소재 유무, 소재별 그룹 수."""
    d = df[df[fold_col] >= 0]
    g_folds = d.groupby(group)[fold_col].nunique()
    per = pd.crosstab(d[fold_col], d[label])
    per_g = d.drop_duplicates(group).pipe(lambda x: pd.crosstab(x[fold_col], x[label]))
    return {
        "fold_col": fold_col,
        "n_folds": int(d[fold_col].nunique()),
        "groups_in_multiple_folds": int((g_folds > 1).sum()),
        "all_classes_in_every_test_fold": bool((per.reindex(range(n_splits)).fillna(0) > 0).all().all()),
        "min_class_samples_in_fold": int(per.min().min()),
        "min_class_groups_in_fold": int(per_g.reindex(columns=per.columns).fillna(0).min().min()),
        "fold_sizes": per.sum(axis=1).astype(int).tolist(),
    }


def build_manifest(sw: pd.DataFrame, cfg_m: dict, reuse_outer: pd.Series | None = None):
    """스와치 표(task_id, master_id, y) → 반복별 바깥 fold와 바깥 fold별 안쪽 fold.

    열: outer_r{r}, inner_r{r}_o{o} (그 바깥 fold의 시험 시료는 -1).
    """
    sc = cfg_m["splits"]
    y, g = sw["y"].to_numpy(), sw["master_id"].to_numpy()
    out = sw[["task_id"]].copy()
    seeds = []
    for r in range(sc["repeats"]):
        if r == 0 and reuse_outer is not None:
            fold, used = reuse_outer.to_numpy().astype(int), "reused"
        else:
            fold, used = group_folds(y, g, sc["outer_folds"], sc["seed"] + 1000 * r)
        out[f"outer_r{r}"] = fold
        seeds.append({"repeat": r, "level": "outer", "outer": -1, "seed": used})
        for o in range(sc["outer_folds"]):
            tr = fold != o
            inner = np.full(len(y), -1, dtype=int)
            f, used_i = group_folds(y[tr], g[tr], sc["inner_folds"], sc["seed"] + 1000 * r + 10 * (o + 1))
            inner[tr] = f
            out[f"inner_r{r}_o{o}"] = inner
            seeds.append({"repeat": r, "level": "inner", "outer": o, "seed": used_i})
    return out, pd.DataFrame(seeds)
