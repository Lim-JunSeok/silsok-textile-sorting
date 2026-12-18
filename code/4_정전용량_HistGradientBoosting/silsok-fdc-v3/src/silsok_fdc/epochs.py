"""S2 — 계측 구간(hw_epoch)과 상태(state) 정의 (계획 v3 §3). 라벨을 쓰지 않는다.

상태는 구간 안에서만 정의한다. 전역 레벨 임계값(5/9/13/27 pF 등)은 쓰지 않는다.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd


def assign_hw_epoch(runs: pd.DataFrame, cfg: dict, wiring_events: list[pd.Timestamp]) -> pd.DataFrame:
    """started_at 순으로 구간 번호를 매긴다.

    split_on 열 변경, 직전 run과의 간격 > max_gap_min, wiring_events 시각 통과 시 +1.
    반환: run_id, hw_epoch, epoch_break_reason.
    """
    ecfg = cfg["epochs"]
    r = runs.sort_values(["started_at", "run_id"]).reset_index(drop=True)
    ev = sorted(pd.Timestamp(t).tz_convert(r.started_at.dt.tz) for t in wiring_events)
    epoch = np.zeros(len(r), dtype=int)
    reasons = [""] * len(r)
    e = 0
    for i in range(len(r)):
        why = []
        if i == 0:
            why.append("start")
        else:
            for c in ecfg["split_on"]:
                a, b = r.at[i - 1, c], r.at[i, c]
                if (pd.isna(a) != pd.isna(b)) or (not pd.isna(a) and a != b):
                    why.append(c)
            gap = (r.at[i, "started_at"] - r.at[i - 1, "started_at"]).total_seconds() / 60.0
            if gap > ecfg["max_gap_min"]:
                why.append(f"gap>{ecfg['max_gap_min']}min")
            for t in ev:
                if r.at[i - 1, "started_at"] < t <= r.at[i, "started_at"] + pd.Timedelta(seconds=1):
                    why.append("wiring_event")
            if why:
                e += 1
        epoch[i] = e
        reasons[i] = "+".join(why)
    return pd.DataFrame({"run_id": r.run_id, "hw_epoch": epoch, "epoch_break_reason": reasons})


def build_anchors(levels: np.ndarray, ids: list, tau_state: float, prefix: str) -> pd.DataFrame:
    """구간 안 안정 Baseline의 주 레벨을 정렬해 간격 > tau_state 에서 나눈다.

    반환: anchor_id, center(중앙값), mad, n_baselines, lo, hi, baseline_ids.
    """
    cols = ["anchor_id", "center", "mad", "n_baselines", "lo", "hi", "baseline_ids"]
    levels = np.asarray(levels, dtype=float)
    if levels.size == 0:
        return pd.DataFrame(columns=cols)
    order = np.argsort(levels, kind="stable")
    lv = levels[order]
    idv = [ids[k] for k in order]
    cut = np.flatnonzero(np.diff(lv) > tau_state) + 1
    rows = []
    for k, (s, e) in enumerate(zip(np.concatenate(([0], cut)), np.concatenate((cut, [lv.size])))):
        v = lv[s:e]
        c = float(np.median(v))
        rows.append({"anchor_id": f"{prefix}-A{k + 1}", "center": c, "mad": float(np.median(np.abs(v - c))),
                     "n_baselines": int(v.size), "lo": float(v.min()), "hi": float(v.max()),
                     "baseline_ids": idv[s:e]})
    return pd.DataFrame(rows, columns=cols)


def assign_state(level: float, centers: np.ndarray, ids: list, w_assign: float, margin: float):
    """가장 가까운 중심과의 거리 d1, 둘째 d2.

    d1 <= w_assign 이고 (d2 - d1) >= margin 이면 ('assigned', id, d1, d2).
    d1 <= w_assign 이지만 여유가 부족하면 ('ambiguous', None, d1, d2). 그 밖은 ('none', None, d1, d2).
    """
    if centers is None or len(centers) == 0 or not np.isfinite(level):
        return "none", None, np.nan, np.nan
    d = np.abs(np.asarray(centers, dtype=float) - level)
    o = np.argsort(d, kind="stable")
    d1 = float(d[o[0]])
    d2 = float(d[o[1]]) if d.size > 1 else np.inf
    if d1 <= w_assign and (d2 - d1) >= margin:
        return "assigned", ids[o[0]], d1, d2
    if d1 <= w_assign:
        return "ambiguous", None, d1, d2
    return "none", None, d1, d2


def cluster_unanchored(levels: np.ndarray, tau_state: float, min_runs: int, prefix: str) -> pd.DataFrame:
    """앵커에 배정되지 않은 안정 run의 주 레벨을 tau_state 이내로 묶어 min_runs 이상이면 비앵커 상태."""
    cols = ["anchor_id", "center", "mad", "n_runs", "lo", "hi"]
    levels = np.sort(np.asarray(levels, dtype=float))
    if levels.size == 0:
        return pd.DataFrame(columns=cols)
    cut = np.flatnonzero(np.diff(levels) > tau_state) + 1
    rows, k = [], 0
    for s, e in zip(np.concatenate(([0], cut)), np.concatenate((cut, [levels.size]))):
        v = levels[s:e]
        if v.size >= min_runs:
            k += 1
            c = float(np.median(v))
            rows.append({"anchor_id": f"{prefix}-U{k}", "center": c, "mad": float(np.median(np.abs(v - c))),
                         "n_runs": int(v.size), "lo": float(v.min()), "hi": float(v.max())})
    return pd.DataFrame(rows, columns=cols)


def define_states(runs: pd.DataFrame, tau_state: float, w_assign: float, margin: float, min_runs: int,
                  level_col: str = "main_median", stable_col: str = "run_stable",
                  with_levels: bool = True):
    """모든 run에 상태를 배정한다.

    runs: run_id, run_kind, hw_epoch, n_valid, <level_col>, <stable_col>, level_groups(JSON) 필요.
    반환: (run 단위 표, 상태 표)
      state_id          — 엄격 상태. run이 안정적이고 주 레벨이 앵커/비앵커 상태에 배정된 경우만.
      state_candidate   — 주 레벨의 배정 결과(불안정 run도 기록). 후보값 계산에만 쓴다.
      state_method      — anchor_member / anchor_margin / unanchored_cluster / ambiguous / none /
                          unstable_run / no_valid_frames
    """
    out_rows, state_rows = [], []
    for ep, g in runs.groupby("hw_epoch", sort=True):
        prefix = f"E{int(ep):03d}"
        sb = g[(g.run_kind == "BASELINE") & (g[stable_col] == 1)]
        anchors = build_anchors(sb[level_col].to_numpy(), sb.run_id.tolist(), tau_state, prefix)
        a_centers = anchors.center.to_numpy() if len(anchors) else np.empty(0)
        a_ids = anchors.anchor_id.tolist()
        member = {bid: r.anchor_id for r in anchors.itertuples() for bid in r.baseline_ids}

        # 1차: 주 레벨을 앵커에 배정
        first = {}
        for r in g.itertuples():
            lvl = getattr(r, level_col)
            if r.run_id in member:
                first[r.run_id] = ("assigned", member[r.run_id], abs(lvl - anchors.set_index("anchor_id").center[member[r.run_id]]), np.nan)
            else:
                first[r.run_id] = assign_state(lvl, a_centers, a_ids, w_assign, margin)
        # 2차: 배정되지 않은(none) 안정 run을 비앵커 상태로 묶는다
        none_lv = [getattr(r, level_col) for r in g.itertuples()
                   if first[r.run_id][0] == "none" and getattr(r, stable_col) == 1 and r.run_kind != "BASELINE"
                   and np.isfinite(getattr(r, level_col))]
        ucl = cluster_unanchored(np.array(none_lv), tau_state, min_runs, prefix)
        u_centers = ucl.center.to_numpy() if len(ucl) else np.empty(0)
        u_ids = ucl.anchor_id.tolist()
        all_centers = np.concatenate([a_centers, u_centers])

        def _assign(lvl):
            st, sid, d1, d2 = assign_state(lvl, a_centers, a_ids, w_assign, margin)
            if st == "assigned":
                return "anchor_margin", sid, d1, d2
            if st == "ambiguous":
                return "ambiguous", None, d1, d2
            # 비앵커 상태: 묶음 범위(±tau_state) 안이고 다른 중심(앵커 포함)보다 margin 이상 가까울 때
            if len(u_centers):
                du = np.abs(u_centers - lvl)
                k = int(np.argmin(du))
                others = np.delete(all_centers, len(a_centers) + k)
                d2u = float(np.min(np.abs(others - lvl))) if others.size else np.inf
                if du[k] <= w_assign and (d2u - du[k]) >= margin:
                    return "unanchored_cluster", u_ids[k], float(du[k]), d2u
            return "none", None, d1, d2

        for r in g.itertuples():
            lvl = getattr(r, level_col)
            row = {"run_id": r.run_id, "n_anchors_in_epoch": len(anchors), "n_unanchored_in_epoch": len(ucl)}
            if not r.n_valid or not np.isfinite(lvl):
                row.update(state_id=None, state_candidate=None, state_method="no_valid_frames",
                           is_anchor_state=False, d_nearest=np.nan, d_second=np.nan)
                out_rows.append(row)
                continue
            if r.run_id in member:
                meth, sid, d1, d2 = "anchor_member", member[r.run_id], first[r.run_id][2], np.nan
            else:
                meth, sid, d1, d2 = _assign(lvl)
            stable = getattr(r, stable_col) == 1
            row.update(state_candidate=sid, candidate_method=meth, d_nearest=d1, d_second=d2)
            if stable:
                row.update(state_id=sid, state_method=meth)
            else:
                row.update(state_id=None, state_method="unstable_run")
            row["is_anchor_state"] = bool(stable and sid is not None and "-A" in sid)
            if with_levels and isinstance(r.level_groups, str):
                lv = []
                for gdict in json.loads(r.level_groups):
                    m2, s2, e1, e2 = _assign(gdict["median"])
                    lv.append({"level": gdict["level"], "n": gdict["n"], "median": gdict["median"],
                               "method": m2, "state": s2})
                row["level_states"] = json.dumps(lv, ensure_ascii=False)
            out_rows.append(row)

        for a in anchors.itertuples():
            state_rows.append({"hw_epoch": ep, "state_id": a.anchor_id, "state_kind": "anchor", "center": a.center,
                               "mad": a.mad, "n_baselines": a.n_baselines, "lo": a.lo, "hi": a.hi})
        for u in ucl.itertuples():
            state_rows.append({"hw_epoch": ep, "state_id": u.anchor_id, "state_kind": "unanchored", "center": u.center,
                               "mad": u.mad, "n_baselines": 0, "lo": u.lo, "hi": u.hi})
    res = pd.DataFrame(out_rows)
    states = pd.DataFrame(state_rows, columns=["hw_epoch", "state_id", "state_kind", "center", "mad",
                                               "n_baselines", "lo", "hi"])
    return res, states
