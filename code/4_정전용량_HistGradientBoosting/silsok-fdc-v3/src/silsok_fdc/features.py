"""S1 — run별 원시 특징 (계획 v3 §2.2). 라벨을 쓰지 않는다."""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from .segments import is_stable, split_levels

LEVEL_FEATURES = ["mean_raw", "median_raw", "trim10", "trim20", "main_median", "main_trim10",
                  "q05", "q25", "q75", "q95"]
SPREAD_FEATURES = ["sd_raw", "mad_raw", "iqr_raw", "q95_q05", "range_raw", "main_mad"]
DISCONT_FEATURES = ["n_levels", "main_frac", "max_abs_jump", "n_transient"]
TIME_FEATURES = ["main_slope_per100", "first_last10_diff", "acf1_main"]
CONDITION_FEATURES = ["capdac", "capdac_fixed", "capdac_match", "n_valid"]

PRIOR_CLASS = {**{f: "소재+상태 혼합" for f in LEVEL_FEATURES},
               **{f: "주로 계측 상태" for f in SPREAD_FEATURES},
               **{f: "계측 상태" for f in DISCONT_FEATURES},
               **{f: "미정" for f in TIME_FEATURES},
               **{f: "계측 상태" for f in CONDITION_FEATURES}}


def _acf1(v: np.ndarray) -> float:
    if v.size < 5:
        return np.nan
    a = v[:-1] - v.mean()
    b = v[1:] - v.mean()
    den = np.sum((v - v.mean()) ** 2)
    return float(np.sum(a * b) / den) if den > 0 else np.nan


def run_features(x: np.ndarray, seg_cfg: dict) -> tuple[dict, np.ndarray]:
    """유효 REPEAT 프레임 값(repeat_index 순) → 특징 dict와 프레임별 레벨 묶음 번호."""
    x = np.asarray(x, dtype=float)
    n = x.size
    f: dict = {"n_valid": int(n)}
    if n == 0:
        return f, np.empty(0, dtype=int)
    tau = seg_cfg["tau_jump_pf"]
    labels, groups = split_levels(x, tau, seg_cfg["min_segment_frames"], seg_cfg["merge_level_pf"])
    q = np.quantile(x, [0.05, 0.25, 0.75, 0.95])
    med = float(np.median(x))
    f.update(mean_raw=float(x.mean()), sd_raw=float(x.std(ddof=1)) if n > 1 else np.nan,
             median_raw=med, trim10=float(stats.trim_mean(x, 0.10)), trim20=float(stats.trim_mean(x, 0.20)),
             q05=float(q[0]), q25=float(q[1]), q75=float(q[2]), q95=float(q[3]),
             mad_raw=float(np.median(np.abs(x - med))), iqr_raw=float(q[2] - q[1]),
             q95_q05=float(q[3] - q[0]), range_raw=float(x.max() - x.min()),
             max_abs_jump=float(np.abs(np.diff(x)).max()) if n > 1 else 0.0,
             n_levels=len(groups), n_transient=int((labels == -1).sum()))
    if n >= 20:
        f["first_last10_diff"] = float(np.median(x[-10:]) - np.median(x[:10]))
    if groups:
        g0 = groups[0]
        main = x[labels == 0]
        f.update(main_median=g0["median"], main_mad=g0["mad"], main_n=g0["n"], main_frac=g0["n"] / n,
                 main_trim10=float(stats.trim_mean(main, 0.10)), acf1_main=_acf1(main))
        if main.size >= 5:
            pos = np.flatnonzero(labels == 0).astype(float)
            f["main_slope_per100"] = float(stats.theilslopes(main, pos)[0] * 100.0)
        f["level_groups"] = json.dumps(
            [{"level": g["level"], "n": g["n"], "median": round(g["median"], 6), "mad": round(g["mad"], 6),
              "first_idx": g["first_idx"], "last_idx": g["last_idx"], "n_pieces": g["n_pieces"]} for g in groups])
    f["run_stable"] = int(is_stable(groups, n, seg_cfg["stable_min_fraction"], seg_cfg["stable_max_mad_pf"]))
    # tau_jump 민감도
    for t in seg_cfg.get("tau_jump_sensitivity", []):
        if t == tau:
            lab_t, grp_t = labels, groups
        else:
            lab_t, grp_t = split_levels(x, t, seg_cfg["min_segment_frames"], seg_cfg["merge_level_pf"])
        tag = f"tau{str(t).replace('.', 'p')}"
        f[f"n_levels_{tag}"] = len(grp_t)
        f[f"main_median_{tag}"] = grp_t[0]["median"] if grp_t else np.nan
        f[f"run_stable_{tag}"] = int(is_stable(grp_t, n, seg_cfg["stable_min_fraction"], seg_cfg["stable_max_mad_pf"]))
    return f, labels
