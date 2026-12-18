"""S3 — 기준값 후보 B0–B5, 빈판 교차검증, 같은 시료 run 쌍 (계획 v3 §4). 라벨을 쓰지 않는다.

B1–B4는 빈판(Baseline) 측정만으로 정해지므로 시료 분할과 무관하다.
B5(쌍 오프셋)는 시료 측정에서 추정하므로 모델링 때는 훈련 fold 시료만으로 다시 추정해야 한다
(estimate_pair_offsets 의 fit_tasks 인자).
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from .io import robust_sd


def sigma0(res) -> float:
    """0을 중심으로 한 로버스트 SD: 1.4826 × median|잔차|."""
    r = np.asarray(res, dtype=float)
    r = r[np.isfinite(r)]
    return float(1.4826 * np.median(np.abs(r))) if r.size else float("nan")


def anchor_baselines(es: pd.DataFrame) -> pd.DataFrame:
    """앵커에 속한 안정 Baseline (state_method == anchor_member)."""
    b = es[(es.run_kind == "BASELINE") & (es.state_method == "anchor_member")]
    return b[["run_id", "hw_epoch", "state_id", "state_block", "started_at", "main_median"]].rename(
        columns={"run_id": "baseline_id", "main_median": "level"}).sort_values("started_at").reset_index(drop=True)


def local_reference(t, cand: pd.DataFrame, k: int):
    """시간상 가까운 Baseline 최대 k개의 중앙값. cand: started_at, level."""
    if cand.empty:
        return np.nan, 0, np.nan
    dt = (cand.started_at - t).abs().dt.total_seconds().to_numpy() / 60.0
    o = np.argsort(dt, kind="stable")[:k]
    return float(np.median(cand.level.to_numpy()[o])), int(o.size), float(dt[o].max())


def baseline_loo(ab: pd.DataFrame, k: int) -> pd.DataFrame:
    """빈판 교차검증: 각 안정 Baseline을 뺀 나머지로 B3·B4를 계산해 잔차를 구한다."""
    rows = []
    for (ep, sid), g in ab.groupby(["hw_epoch", "state_id"], sort=True):
        g = g.sort_values("started_at")
        lv = g.level.to_numpy()
        for i, r in enumerate(g.itertuples()):
            others = g.drop(index=r.Index)
            row = {"baseline_id": r.baseline_id, "hw_epoch": ep, "state_id": sid, "state_block": r.state_block,
                   "started_at": r.started_at, "level": r.level, "n_in_anchor": len(g)}
            if len(others):
                row["B3_loo"] = float(np.median(others.level))
                row["res_B3"] = r.level - row["B3_loo"]
                loc = others[others.state_block == r.state_block]
                b4, n4, dt4 = local_reference(r.started_at, loc, k)
                row.update(B4_loo=b4, n_B4_loo=n4, res_B4=r.level - b4 if np.isfinite(b4) else np.nan)
            # B1 유사: 같은 앵커에서 시간상 바로 앞 Baseline 하나만 기준으로 쓸 때
            if i > 0:
                row["res_prev_single"] = r.level - lv[i - 1]
                row["dt_prev_min"] = (r.started_at - g.started_at.iloc[i - 1]).total_seconds() / 60.0
            rows.append(row)
    cols = ["baseline_id", "hw_epoch", "state_id", "state_block", "started_at", "level", "n_in_anchor",
            "B3_loo", "res_B3", "B4_loo", "n_B4_loo", "res_B4", "res_prev_single", "dt_prev_min"]
    return pd.DataFrame(rows).reindex(columns=cols)


def baseline_reference_table(states: pd.DataFrame, loo: pd.DataFrame, min_res: int = 3) -> pd.DataFrame:
    """(구간, 앵커 상태)별 B3 값과 sigma_baseline. 잔차가 min_res 미만이면 같은 레벨대 풀 값으로 대신한다."""
    a = states[states.state_kind == "anchor"].copy()
    # 레벨대: 앵커 중심의 삼분위 (전역 임계값을 쓰지 않고 데이터 분위로 정한다)
    q = a.center.quantile([1 / 3, 2 / 3]).to_numpy()
    a["level_band"] = np.where(a.center <= q[0], "low", np.where(a.center <= q[1], "mid", "high"))
    a["band_lo"] = np.where(a.level_band == "low", -np.inf, np.where(a.level_band == "mid", q[0], q[1]))
    a["band_hi"] = np.where(a.level_band == "low", q[0], np.where(a.level_band == "mid", q[1], np.inf))
    loo = loo.merge(a[["state_id", "level_band"]], on="state_id", how="left")
    own = loo.groupby("state_id").agg(
        n_res=("res_B3", lambda s: int(s.notna().sum())),
        sigma_B3_own=("res_B3", sigma0), sigma_B4_own=("res_B4", sigma0),
        sigma_prev_single_own=("res_prev_single", sigma0),
        n_res_B4=("res_B4", lambda s: int(s.notna().sum())))
    ok = loo[loo.state_id.map(own.n_res) >= min_res]
    pooled = ok.groupby("level_band").agg(sigma_B3_pool=("res_B3", sigma0), sigma_B4_pool=("res_B4", sigma0),
                                          sigma_prev_single_pool=("res_prev_single", sigma0),
                                          n_pool=("res_B3", lambda s: int(s.notna().sum())))
    allp = {"sigma_B3_pool": sigma0(ok.res_B3), "sigma_B4_pool": sigma0(ok.res_B4),
            "sigma_prev_single_pool": sigma0(ok.res_prev_single)}
    a = a.merge(own, left_on="state_id", right_index=True, how="left").merge(
        pooled, left_on="level_band", right_index=True, how="left")
    for c, v in allp.items():
        a[c] = a[c].fillna(v)
    use_pool = ~(a.n_res >= min_res)
    a["sigma_baseline_pooled"] = use_pool
    a["sigma_baseline_B3"] = np.where(use_pool, a.sigma_B3_pool, a.sigma_B3_own)
    a["sigma_baseline_B4"] = np.where(use_pool | ~(a.n_res_B4 >= min_res), a.sigma_B4_pool, a.sigma_B4_own)
    a["sigma_baseline_B1"] = np.where(use_pool | a.sigma_prev_single_own.isna(), a.sigma_prev_single_pool,
                                      a.sigma_prev_single_own)
    a = a.rename(columns={"center": "B3"})
    # B3 자체(중앙값)의 표준오차 근사: 같은 구간·상태 안에서는 공통 상수이므로 상태 간 비교에만 영향을 준다
    a["B3_se_approx"] = a.sigma_baseline_B3 * np.sqrt(np.pi / 2) / np.sqrt(a.n_baselines.clip(lower=1))
    return a


def run_baselines(es: pd.DataFrame, rf: pd.DataFrame, ref: pd.DataFrame, ab: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """본실험·예비 run마다 B1–B4와 후보(B3 차용)를 계산한다."""
    k = cfg["baselines"]["local_k"]
    w_assign = cfg["epochs"]["w_assign_pf"]
    refi = ref.set_index("state_id")
    es_i = es.set_index("run_id")
    rfi = rf.set_index("run_id")
    ab_by_state = {sid: g for sid, g in ab.groupby("state_id")}
    # 차용 후보: 다른 구간의 앵커. 구간의 시간 범위와 측정 모드를 붙인다.
    ep_t = es.groupby("hw_epoch").agg(t0=("started_at", "min"), t1=("started_at", "max"),
                                      mode=("capdac_mode", "first"))
    anchors = ref.merge(ep_t, left_on="hw_epoch", right_index=True)
    ustate = es[es.state_method == "unanchored_cluster"].groupby("state_id").main_median.median()
    rows = []
    for r in es[es.run_kind.isin(["MAIN", "PILOT"])].itertuples():
        row = {"run_id": r.run_id}
        f = rfi.loc[r.run_id]
        row["B1"] = f.baseline_mean_pF
        # B2: 연결 Baseline의 주 묶음 중앙값. 연결 Baseline이 안정적이고 같은 상태일 때만.
        bid = f.baseline_id
        if isinstance(bid, str) and bid in es_i.index:
            b = es_i.loc[bid]
            row["linked_baseline_level"] = b.main_median
            row["linked_baseline_stable"] = b.run_stable
            row["linked_baseline_state"] = b.state_id
            row["linked_baseline_epoch"] = b.hw_epoch
            same = isinstance(r.state_id, str) and b.state_id == r.state_id and b.run_stable == 1
            row["B2"] = b.main_median if same else np.nan
            row["B2_reason"] = "" if same else (
                "linked_baseline_unstable" if b.run_stable != 1 else
                "run_state_undefined" if not isinstance(r.state_id, str) else "linked_baseline_other_state")
            row["baseline_age_min"] = (r.started_at - b.started_at).total_seconds() / 60.0
        # B3·B4: 엄격 상태가 앵커일 때. 후보(state_candidate)는 별도 열.
        for tag, sid in (("", r.state_id), ("_cand", r.state_candidate)):
            if isinstance(sid, str) and sid in refi.index:
                row[f"B3{tag}"] = refi.at[sid, "B3"]
                if tag == "":
                    cand = ab_by_state[sid]
                    loc = cand[cand.state_block == r.state_block]
                    b4, n4, dt4 = local_reference(r.started_at, loc, k)
                    row.update(B4=b4, n_B4=n4, B4_max_dt_min=dt4,
                               sigma_baseline_B3=refi.at[sid, "sigma_baseline_B3"],
                               sigma_baseline_B4=refi.at[sid, "sigma_baseline_B4"],
                               sigma_baseline_B1=refi.at[sid, "sigma_baseline_B1"],
                               sigma_baseline_pooled=refi.at[sid, "sigma_baseline_pooled"],
                               n_baselines_in_state=refi.at[sid, "n_baselines"])
        # 차용 후보(B3_borrow): 같은 구간에 기준값이 없는 run. 다른 구간·같은 모드의 앵커 가운데
        # 레벨이 w_assign 이내인 것 중 시간상 가장 가까운 것. 후보 열 전용.
        if not np.isfinite(row.get("B3_cand", np.nan)) and np.isfinite(r.main_median):
            lvl = ustate.get(r.state_candidate, r.main_median) if isinstance(r.state_candidate, str) else r.main_median
            c = anchors[(anchors.hw_epoch != r.hw_epoch) & (anchors["mode"] == r.capdac_mode)
                        & ((anchors.B3 - lvl).abs() <= w_assign)]
            if len(c):
                dt = np.where(c.t1 < r.started_at, (r.started_at - c.t1).dt.total_seconds(),
                              np.where(c.t0 > r.started_at, (c.t0 - r.started_at).dt.total_seconds(), 0.0)) / 60.0
                j = int(np.argmin(dt))
                near = c[dt <= 60.0]
                row.update(B3_borrow=float(c.B3.iloc[j]), borrow_state=c.state_id.iloc[j], borrow_dt_min=float(dt[j]),
                           borrow_n_alternatives=int(len(c)),
                           borrow_spread_60min=float(near.B3.max() - near.B3.min()) if len(near) > 1 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def build_pair_table(es: pd.DataFrame, states: pd.DataFrame, tau_state: float) -> pd.DataFrame:
    """같은 task_id의 유효 본실험 run 쌍 전부 (시간순 a → b)."""
    center = states.set_index("state_id").center
    m = es[(es.run_kind == "MAIN") & (es.n_valid > 0)].sort_values("started_at")
    rows = []
    for tid, g in m.groupby("task_id", sort=False):
        if len(g) < 2:
            continue
        for a, b in itertools.combinations(list(g.itertuples()), 2):
            sa, sb = a.state_id, b.state_id

            def _kind(x, y):
                if not (isinstance(x, str) and isinstance(y, str)):
                    return "unresolved"
                if a.hw_epoch == b.hw_epoch:
                    return "same_state" if x == y else "cross_state_same_epoch"
                return ("cross_epoch_similar_level" if abs(center[x] - center[y]) <= tau_state
                        else "cross_epoch_diff_level")
            kind = _kind(sa, sb)
            # 후보 상태(불안정 run의 주 레벨 배정 포함)로 본 쌍 종류. 후보 포함판·탐색용.
            kind_cand = _kind(a.state_candidate, b.state_candidate)
            rows.append({
                "task_id": tid, "master_id": a.master_id, "list_name": a.list_name,
                "run_a": a.run_id, "run_b": b.run_id, "pair_kind": kind, "pair_kind_cand": kind_cand,
                "epoch_a": a.hw_epoch, "epoch_b": b.hw_epoch, "state_a": sa, "state_b": sb,
                "state_cand_a": a.state_candidate, "state_cand_b": b.state_candidate,
                "method_a": a.state_method, "method_b": b.state_method,
                "level_a": a.main_median, "level_b": b.main_median,
                "stable_a": a.run_stable, "stable_b": b.run_stable,
                "both_stable": int(a.run_stable == 1 and b.run_stable == 1),
                "both_anchor": int(bool(a.is_anchor_state) and bool(b.is_anchor_state)),
                "same_epoch": int(a.hw_epoch == b.hw_epoch), "same_baseline": int(a.baseline_id == b.baseline_id),
                "mode_a": a.capdac_mode, "mode_b": b.capdac_mode,
                "dt_min": (b.started_at - a.started_at).total_seconds() / 60.0,
                "rep_a": bool(a.is_representative), "rep_b": bool(b.is_representative)})
    return pd.DataFrame(rows)


def build_within_run_pairs(es: pd.DataFrame) -> pd.DataFrame:
    """한 run 안에서 레벨이 둘 이상인 경우: 같은 시료(또는 빈판)가 재배치 없이 두 상태에 있었던 기록.

    주 묶음과 나머지 묶음의 쌍을 만든다. 두 묶음이 모두 상태에 배정된 경우만 state_* 가 채워진다.
    """
    rows = []
    for r in es[es.level_states.notna()].itertuples():
        lv = json.loads(r.level_states)
        if len(lv) < 2:
            continue
        main = lv[0]
        for o in lv[1:]:
            rows.append({"run_id": r.run_id, "run_kind": r.run_kind, "task_id": r.task_id, "master_id": r.master_id,
                         "hw_epoch": r.hw_epoch, "run_stable": r.run_stable,
                         "level_main": main["median"], "n_main": main["n"], "state_main": main["state"],
                         "method_main": main["method"],
                         "level_other": o["median"], "n_other": o["n"], "state_other": o["state"],
                         "method_other": o["method"]})
    return pd.DataFrame(rows)


def reference_states(es: pd.DataFrame) -> dict:
    """구간별 기준 상태 r: 그 구간에서 (안정) 시료 run이 가장 많은 앵커 상태."""
    m = es[(es.run_kind == "MAIN") & es.is_anchor_state.astype(bool)]
    cnt = m.groupby(["hw_epoch", "state_id"]).size().reset_index(name="n")
    cnt = cnt.sort_values(["hw_epoch", "n", "state_id"], ascending=[True, False, True])
    return cnt.groupby("hw_epoch").state_id.first().to_dict()


def _directed(pairs: pd.DataFrame, src: str, dst: str) -> pd.DataFrame:
    """쌍을 (src 상태 → dst 상태) 방향으로 정렬해 level_s, level_r 을 돌려준다."""
    f = pairs[(pairs.state_a == src) & (pairs.state_b == dst)]
    g = pairs[(pairs.state_a == dst) & (pairs.state_b == src)]
    return pd.concat([
        f.assign(level_s=f.level_a, level_r=f.level_b)[["task_id", "master_id", "level_s", "level_r"]],
        g.assign(level_s=g.level_b, level_r=g.level_a)[["task_id", "master_id", "level_s", "level_r"]]],
        ignore_index=True)


def estimate_pair_offsets(pairs: pd.DataFrame, within: pd.DataFrame, es: pd.DataFrame, cfg: dict,
                          fit_tasks: set | None = None, scope: str = "same_epoch") -> pd.DataFrame:
    """B5: 같은 시료가 두 상태로 측정된 안정 쌍으로 상태 간 오프셋(차·비)을 추정한다.

    scope="same_epoch": 계획 v3의 B5. 같은 구간의 상태 s → 그 구간의 기준 상태 r.
    scope="cross_epoch": 탐색용. 서로 다른 구간의 (구간·상태) 조건 사이. 시료 run이 적은 조건 → 많은 조건.
    fit_tasks: 추정에 쓸 task_id 집합(모델링 때 훈련 fold 시료만 넣는다). None이면 전체.
    within: 한 run 안 레벨 쌍(시료 run만 쓴다). same_epoch 추정에 보조 근거로 합친다.
    """
    min_pairs = cfg["baselines"]["pair_offset_min_pairs"]
    p = pairs[(pairs.both_stable == 1) & pairs.state_a.notna() & pairs.state_b.notna()
              & (pairs.state_a != pairs.state_b)]
    if fit_tasks is not None:
        p = p[p.task_id.isin(fit_tasks)]
    n_runs = es[(es.run_kind == "MAIN") & es.state_id.notna()].groupby("state_id").size()
    ep_of = es[es.state_id.notna()].groupby("state_id").hw_epoch.first()
    rows = []
    if scope == "same_epoch":
        ref = reference_states(es)
        w = within[(within.run_kind == "MAIN") & within.state_main.notna() & within.state_other.notna()
                   & (within.state_main != within.state_other)] if within is not None and len(within) else None
        if w is not None and fit_tasks is not None:
            w = w[w.task_id.isin(fit_tasks)]
        ps = p[p.same_epoch == 1]
        cand = set(zip(ps.epoch_a, ps.state_a)) | set(zip(ps.epoch_a, ps.state_b))
        if w is not None:
            cand |= set(zip(w.hw_epoch, w.state_main)) | set(zip(w.hw_epoch, w.state_other))
        for ep, s in sorted(cand):
            r = ref.get(ep)
            if r is None or s == r:
                continue
            d = _directed(ps, s, r).assign(source="remeasure")
            if w is not None:
                w1 = w[(w.state_main == s) & (w.state_other == r)]
                w2 = w[(w.state_main == r) & (w.state_other == s)]
                dw = pd.concat([
                    w1.assign(level_s=w1.level_main, level_r=w1.level_other),
                    w2.assign(level_s=w2.level_other, level_r=w2.level_main)])[["task_id", "master_id", "level_s", "level_r"]]
                d = pd.concat([d, dw.assign(source="within_run")], ignore_index=True)
            rows.append((ep, s, ep, r, d))
    else:
        px = p[p.same_epoch == 0]
        combos = {}
        for a, b in zip(px.state_a, px.state_b):
            key = tuple(sorted((a, b)))
            combos[key] = combos.get(key, 0) + 1
        best = {}
        for (a, b), n in combos.items():
            s, r = (a, b) if n_runs.get(a, 0) <= n_runs.get(b, 0) else (b, a)
            if n > best.get(s, (None, 0))[1]:
                best[s] = (r, n)
        for s, (r, n) in sorted(best.items()):
            rows.append((ep_of[s], s, ep_of[r], r, _directed(px, s, r).assign(source="remeasure")))
    out = []
    for ep_s, s, ep_r, r, d in rows:
        if d.empty:
            continue
        diff = (d.level_s - d.level_r).to_numpy()
        lratio = np.log(d.level_s / d.level_r).to_numpy()
        n = len(d)
        rec = {"scope": scope, "epoch_s": ep_s, "state_s": s, "epoch_r": ep_r, "state_r": r,
               "n_pairs": n, "n_tasks": d.task_id.nunique(), "n_masters": d.master_id.nunique(),
               "n_within_run": int((d.source == "within_run").sum()),
               "offset_pf": float(np.median(diff)), "offset_sd_pf": robust_sd(diff),
               "offset_min_pf": float(diff.min()), "offset_max_pf": float(diff.max()),
               "log_ratio": float(np.median(lratio)), "log_ratio_sd": robust_sd(lratio),
               "ratio": float(np.exp(np.median(lratio))),
               "usable": bool(n >= min_pairs)}
        # 검증: 시료 하나 제외 / MASTER_ID 하나 제외
        for key, name in (("task_id", "loso"), ("master_id", "lomo")):
            res, resr = [], []
            for gval, idx in d.groupby(key).groups.items():
                rest = d.drop(index=idx)
                if len(rest) < min_pairs:
                    continue
                held = d.loc[idx]
                res.extend((held.level_s - held.level_r - np.median(rest.level_s - rest.level_r)).tolist())
                resr.extend((np.log(held.level_s / held.level_r) - np.median(np.log(rest.level_s / rest.level_r))).tolist())
            rec[f"{name}_n"] = len(res)
            rec[f"{name}_resid_sd_pf"] = sigma0(res)
            rec[f"{name}_resid_absmed_pf"] = float(np.median(np.abs(res))) if res else np.nan
            rec[f"{name}_logratio_resid_sd"] = sigma0(resr)
        out.append(rec)
    cols = ["scope", "epoch_s", "state_s", "epoch_r", "state_r", "n_pairs", "n_tasks", "n_masters", "n_within_run",
            "offset_pf", "offset_sd_pf", "offset_min_pf", "offset_max_pf", "log_ratio", "log_ratio_sd", "ratio",
            "usable", "loso_n", "loso_resid_sd_pf", "loso_resid_absmed_pf", "loso_logratio_resid_sd",
            "lomo_n", "lomo_resid_sd_pf", "lomo_resid_absmed_pf", "lomo_logratio_resid_sd"]
    return pd.DataFrame(out).reindex(columns=cols)
