"""S6 — 라벨 없는 타당성 평가 T1–T7, 감도 식별, 특징 분류 (계획 v3 §7). 라벨을 쓰지 않는다.

단위가 다른 변형은 각자의 단위로 잰 재현성(sigma_repeat)과 비교한다:
  pF 계열(V·M) — 같은 상태 쌍의 pF 차이, 상대 계열(R) — 같은 쌍의 상대 변화율 차이, z 계열 — z 차이.
단위와 무관한 비교에는 급내상관(ICC)과 '상태 안 시료 간 산포 대비 비'를 쓴다.
MASTER_ID는 '같은 원단' 진단 묶음으로만 쓴다(평균 제거·표준화에 쓰지 않는다).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .baselines import sigma0
from .io import robust_sd

SQ2 = np.sqrt(2.0)


def cliffs_delta(x, y) -> float:
    """P(x>y) − P(x<y)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([x, y]))
    u = r[:x.size].sum() - x.size * (x.size + 1) / 2.0
    return float(2.0 * u / (x.size * y.size) - 1.0)


def icc1(values, groups) -> tuple[float, int, int]:
    """일원 변량 ICC(1). 묶음 크기가 달라도 된다. 반환: (icc, 묶음 수, 관측 수)."""
    d = pd.DataFrame({"v": np.asarray(values, float), "g": np.asarray(groups)}).dropna()
    cnt = d.groupby("g").v.transform("size")
    d = d[cnt >= 2]
    if d.g.nunique() < 3:
        return np.nan, int(d.g.nunique()), len(d)
    gm = d.groupby("g").v.agg(["mean", "size"])
    n, k = len(d), len(gm)
    grand = d.v.mean()
    msb = float((gm["size"] * (gm["mean"] - grand) ** 2).sum() / (k - 1))
    msw = float(((d.v - d.g.map(gm["mean"])) ** 2).sum() / (n - k))
    k0 = (n - (gm["size"] ** 2).sum() / n) / (k - 1)
    den = msb + (k0 - 1) * msw
    return (float((msb - msw) / den) if den > 0 else np.nan), k, n


def cluster_boot(df: pd.DataFrame, cluster: str, stat, n_boot: int, rng: np.random.Generator):
    """cluster 단위 복원추출 부트스트랩. stat(df) → float. 반환 (lo, hi)."""
    keys = df[cluster].to_numpy()
    uniq, inv = np.unique(keys, return_inverse=True)
    if uniq.size < 3:
        return np.nan, np.nan
    idx_by = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, uniq.size, uniq.size)
        rows = np.concatenate([idx_by[i] for i in pick])
        out[b] = stat(df.iloc[rows])
    out = out[np.isfinite(out)]
    if out.size < n_boot * 0.5:
        return np.nan, np.nan
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def within_state_spread(samples: pd.DataFrame, variant: str, min_n: int = 10) -> tuple[float, int]:
    """상태 안 시료 간 산포 S_ws: 정책 A2 run 값을 (구간·상태) 중앙값으로 중심화한 뒤 풀한 로버스트 SD."""
    d = samples[samples.state_id.notna() & (samples.run_stable == 1) & samples[variant].notna()]
    n = d.groupby("state_id")[variant].transform("size")
    d = d[n >= min_n]
    if d.empty:
        return np.nan, 0
    c = d[variant] - d.groupby("state_id")[variant].transform("median")
    return robust_sd(c), len(d)


def state_separation(samples: pd.DataFrame, variant: str, min_n: int = 10) -> dict:
    """상태 간 분리 지수: (구간·상태) 중앙값의 로버스트 SD ÷ 상태 안 산포. 작을수록 상태 효과가 덜 남는다."""
    d = samples[samples.state_id.notna() & (samples.run_stable == 1) & samples[variant].notna()]
    n = d.groupby("state_id")[variant].transform("size")
    d = d[n >= min_n]
    if d.state_id.nunique() < 2:
        return {"n_states": int(d.state_id.nunique()), "between_sd": np.nan, "within_sd": np.nan, "index": np.nan,
                "range_of_medians": np.nan}
    med = d.groupby("state_id")[variant].median()
    sws = robust_sd(d[variant] - d.state_id.map(med))
    return {"n_states": len(med), "between_sd": float(med.std(ddof=1)), "within_sd": sws,
            "index": float(med.std(ddof=1) / sws) if sws > 0 else np.nan,
            "range_of_medians": float(med.max() - med.min())}


def pair_stats(pv: pd.DataFrame, variant: str, kinds, kind_col: str = "pair_kind", stable_only: bool = True) -> pd.DataFrame:
    d = pv[pv[kind_col].isin(kinds) & pv[f"d_{variant}"].notna()]
    if stable_only:
        d = d[d.both_stable == 1]
    return d


def summarize_abs(x) -> dict:
    a = np.abs(np.asarray(x, float))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "absmed": np.nan, "p90": np.nan, "sigma": np.nan}
    return {"n": int(a.size), "absmed": float(np.median(a)), "p90": float(np.quantile(a, 0.9)),
            "sigma": float(1.4826 * np.median(a) / SQ2)}


def theil_sen_boot(x, y, groups, n_boot, rng):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size < 5 or np.ptp(x) == 0:
        return np.nan, np.nan, np.nan
    est = float(stats.theilslopes(y, x)[0])
    df = pd.DataFrame({"x": x, "y": y, "g": np.asarray(groups)})
    lo, hi = cluster_boot(df, "g", lambda d: stats.theilslopes(d.y.to_numpy(), d.x.to_numpy())[0]
                          if np.ptp(d.x.to_numpy()) > 0 and len(d) >= 3 else np.nan, n_boot, rng)
    return est, lo, hi


def feature_tests(runs: pd.DataFrame, feature: str, cfg_fr: dict, n_boot: int, rng) -> dict:
    """특징 하나에 대한 세 검사(빈판 의존성, 재현성, 빈판 대비 효과)."""
    out = {"feature": feature}
    b = runs[(runs.run_kind == "BASELINE") & (runs.n_valid > 0) & runs[feature].notna()].copy()
    # 1. 빈판 의존성: (구간·상태) 요인의 Kruskal–Wallis, 레벨과의 Spearman
    b["grp"] = b.state_candidate.fillna("E" + b.hw_epoch.astype(str) + "-none")
    gs = [g[feature].to_numpy() for _, g in b.groupby("grp") if len(g) >= cfg_fr["min_baselines_per_group"]]
    if len(gs) >= 2 and any(np.ptp(g) > 0 for g in gs):
        try:
            h, p = stats.kruskal(*gs)
            n = sum(len(g) for g in gs)
            out.update(blank_kw_H=float(h), blank_kw_p=float(p), blank_kw_groups=len(gs), blank_kw_n=n,
                       blank_eps2=float(max(0.0, (h - len(gs) + 1) / (n - len(gs)))))
        except ValueError:
            pass
    if len(b) >= 10 and b[feature].nunique() > 1:
        rho, p = stats.spearmanr(b[feature], b.main_median)
        out.update(blank_rho_level=float(rho), blank_rho_p=float(p))
    # 2. 재현성: 같은 시료·같은 상태 안정 run의 ICC (상태 중앙값으로 중심화)
    m = runs[(runs.run_kind == "MAIN") & (runs.run_stable == 1) & runs.state_id.notna() & runs[feature].notna()].copy()
    m["c"] = m[feature] - m.groupby("state_id")[feature].transform("median")
    m["g"] = m.task_id.astype(str) + "|" + m.state_id.astype(str)
    icc, k, n = icc1(m.c, m.g)
    out.update(icc=icc, icc_groups=k, icc_n=n)
    # 3. 빈판 대비 효과: 같은 앵커 상태의 시료 run 대 Baseline run, 상태별 Cliff's delta의 가중 평균
    deltas, w = [], []
    ms = runs[(runs.run_kind == "MAIN") & (runs.run_stable == 1) & runs.is_anchor_state.astype(bool) & runs[feature].notna()]
    bs = runs[(runs.run_kind == "BASELINE") & (runs.state_method == "anchor_member") & runs[feature].notna()]
    parts = []
    for sid, g in ms.groupby("state_id"):
        bb = bs[bs.state_id == sid]
        if len(g) >= cfg_fr["min_samples_per_group"] and len(bb) >= cfg_fr["min_baselines_per_group"]:
            deltas.append(cliffs_delta(g[feature], bb[feature])); w.append(min(len(g), 10 * len(bb)))
            parts.append((g[feature].to_numpy(), bb[feature].to_numpy()))
    if deltas:
        w = np.array(w, float)
        out.update(effect_delta=float(np.average(deltas, weights=w)), effect_states=len(deltas))
        bd = np.empty(n_boot)
        for i in range(n_boot):
            dd = [cliffs_delta(rng.choice(a, a.size), rng.choice(c, c.size)) for a, c in parts]
            bd[i] = np.average(dd, weights=w)
        out.update(effect_lo=float(np.quantile(bd, 0.025)), effect_hi=float(np.quantile(bd, 0.975)))
    return out


def classify_feature(t: dict, cfg_fr: dict, icc_min: float) -> tuple[str, str]:
    eps, rho = t.get("blank_eps2", np.nan), abs(t.get("blank_rho_level", np.nan))
    p_kw, p_rho = t.get("blank_kw_p", np.nan), t.get("blank_rho_p", np.nan)
    a = cfg_fr["alpha"]
    strong = bool((np.isfinite(eps) and eps >= cfg_fr["blank_strong_eps2"] and p_kw < a)
                  or (np.isfinite(rho) and rho >= cfg_fr["blank_strong_rho"] and p_rho < a))
    weak = bool((not np.isfinite(eps) or eps < cfg_fr["blank_weak_eps2"])
                and (not np.isfinite(rho) or rho < cfg_fr["blank_weak_rho"]))
    d, lo, hi = t.get("effect_delta", np.nan), t.get("effect_lo", np.nan), t.get("effect_hi", np.nan)
    effect = bool(np.isfinite(d) and abs(d) >= cfg_fr["effect_min_abs_delta"] and np.isfinite(lo) and (lo > 0 or hi < 0))
    icc_ok = bool(np.isfinite(t.get("icc", np.nan)) and t["icc"] >= icc_min)
    why = f"빈판 의존성 {'뚜렷' if strong else ('약함' if weak else '중간')}, 재현성 ICC {'충족' if icc_ok else '미달'}, 빈판 대비 효과 {'있음' if effect else '없음'}"
    if strong and not effect:
        return "instrument", why
    if effect and icc_ok and weak:
        return "material_candidate", why
    return "mixed", why
