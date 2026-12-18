"""S1 — 안정 구간 분할 (계획 v3 §2.1)."""
from __future__ import annotations

import numpy as np


def split_levels(x, tau_jump: float, min_frames: int, merge_level: float):
    """x: repeat_index 순 유효 프레임 값.

    반환: (labels, groups)
      labels — 프레임별 레벨 묶음 번호(-1은 과도 구간). 묶음 번호는 프레임 수 내림차순(0이 주 묶음).
      groups — 묶음별 dict(level, n, median, mad, first_idx, last_idx, n_pieces).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return labels, []
    # 1) |diff| > tau_jump 인 지점에서 조각으로 나눈다
    brk = np.flatnonzero(np.abs(np.diff(x)) > tau_jump) + 1
    starts = np.concatenate(([0], brk))
    ends = np.concatenate((brk, [n]))
    # 2) 길이 < min_frames 조각은 과도 구간(-1)
    pieces = [(s, e, float(np.median(x[s:e]))) for s, e in zip(starts, ends) if e - s >= min_frames]
    if not pieces:
        return labels, []
    # 3) 조각 중앙값을 정렬해 merge_level 이내로 이어지는 것은 같은 묶음
    order = np.argsort([p[2] for p in pieces], kind="stable")
    grp_of_piece = np.empty(len(pieces), dtype=int)
    g = 0
    prev = None
    for k in order:
        m = pieces[k][2]
        if prev is not None and (m - prev) > merge_level:
            g += 1
        grp_of_piece[k] = g
        prev = m
    # 4) 프레임 수가 많은 묶음부터 번호를 매긴다(동률이면 먼저 나온 묶음)
    raw_groups = {}
    for k, (s, e, _m) in enumerate(pieces):
        raw_groups.setdefault(grp_of_piece[k], []).append((s, e))
    info = []
    for gid, segs in raw_groups.items():
        idx = np.concatenate([np.arange(s, e) for s, e in segs])
        v = x[idx]
        med = float(np.median(v))
        info.append({"_gid": gid, "idx": idx, "n": int(idx.size), "median": med,
                     "mad": float(np.median(np.abs(v - med))),
                     "first_idx": int(idx.min()), "last_idx": int(idx.max()), "n_pieces": len(segs)})
    info.sort(key=lambda d: (-d["n"], d["first_idx"]))
    groups = []
    for lvl, d in enumerate(info):
        labels[d["idx"]] = lvl
        groups.append({"level": lvl, "n": d["n"], "median": d["median"], "mad": d["mad"],
                       "first_idx": d["first_idx"], "last_idx": d["last_idx"], "n_pieces": d["n_pieces"]})
    return labels, groups


def is_stable(groups, n_valid: int, min_fraction: float, max_mad: float) -> bool:
    if not groups or n_valid == 0:
        return False
    g0 = groups[0]
    return (g0["n"] / n_valid >= min_fraction) and (g0["mad"] < max_mad)
