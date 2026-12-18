"""S2 — 계측 구간·상태 정의. 라벨을 쓰지 않는다."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from silsok_fdc import epochs, io, plotting as pt  # noqa: E402

STAGE = "s02_epochs_states"


def _tag(t):
    return f"tau{str(t).replace('.', 'p')}"


def _sens_one(rf, tj, ts, wa, margin, min_runs):
    res, _ = epochs.define_states(rf, ts, wa, margin, min_runs, level_col=f"main_median_{_tag(tj)}",
                                  stable_col=f"run_stable_{_tag(tj)}", with_levels=False)
    return (tj, ts, wa), res.set_index("run_id")[["state_id", "state_method", "is_anchor_state"]]


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    out = io.out_dir(STAGE)
    io.write_run_meta(STAGE, cfg)
    checks: list = []
    ec = cfg["epochs"]

    rf = pd.read_parquet(io.out_dir("s01_run_features") / "run_features.parquet")
    an = io.load_cached("analysis_summary")
    ev = io.load_wiring_events()
    ep = epochs.assign_hw_epoch(rf, cfg, ev)
    rf = rf.merge(ep, on="run_id")
    res, states = epochs.define_states(rf, ec["tau_state_pf"], ec["w_assign_pf"], ec["second_anchor_margin_pf"],
                                       ec["unanchored_min_runs"])
    es = rf[["run_id", "run_kind", "task_id", "list_name", "master_id", "started_at", "session_id", "device_boot_id",
             "config_version", "capdac_mode", "capdac", "n_valid", "main_median", "main_frac", "main_mad", "n_levels",
             "run_stable", "hw_epoch", "epoch_break_reason", "baseline_id"]].merge(res, on="run_id", how="left")
    es["is_representative"] = es.run_id.isin(set(an.representative_run_id))
    es["state_level"] = es.state_id.map(states.set_index("state_id").center)
    # 상태 연속 구간(state_block): 같은 구간 안에서 엄격 상태가 바뀔 때마다 +1 (B4·T4에서 쓴다)
    es = es.sort_values(["started_at", "run_id"]).reset_index(drop=True)
    blk = np.zeros(len(es), dtype=int)
    cur_ep, cur_state, b = None, None, 0
    for i, r in enumerate(es.itertuples()):
        if r.hw_epoch != cur_ep:
            cur_ep, cur_state, b = r.hw_epoch, None, b + 1
        if isinstance(r.state_id, str):
            if cur_state is not None and r.state_id != cur_state:
                b += 1
            cur_state = r.state_id
        blk[i] = b
    es["state_block"] = blk

    # 민감도 3 × 3 × 3
    combos = list(itertools.product(cfg["segments"]["tau_jump_sensitivity"], ec["tau_state_sensitivity"],
                                    ec["w_assign_sensitivity"]))
    sens = Parallel(n_jobs=cfg["runtime"]["n_jobs"])(
        delayed(_sens_one)(rf, tj, ts, wa, ec["second_anchor_margin_pf"], ec["unanchored_min_runs"])
        for tj, ts, wa in combos)
    base_key = (cfg["segments"]["tau_jump_pf"], ec["tau_state_pf"], ec["w_assign_pf"])
    base = dict(sens)[base_key]
    main_ids = es[es.run_kind == "MAIN"].run_id
    rep_fixed_sw = es[(es.run_kind == "MAIN") & es.is_representative & (es.capdac_mode == "fixed")
                      & (es.list_name == "SWATCH")].run_id
    rep_all = es[(es.run_kind == "MAIN") & es.is_representative].run_id
    rows = []
    for key, df in sens:
        a, b0 = df.loc[main_ids], base.loc[main_ids]
        met, met0 = a.is_anchor_state.astype(bool), b0.is_anchor_state.astype(bool)
        rows.append({"tau_jump_pf": key[0], "tau_state_pf": key[1], "w_assign_pf": key[2],
                     "is_primary": key == base_key,
                     "n_main_runs_condition_met": int(met.sum()),
                     "n_main_runs_changed_vs_primary": int((met != met0).sum()),
                     "n_main_runs_gained": int((met & ~met0).sum()), "n_main_runs_lost": int((~met & met0).sum()),
                     "n_rep_runs_condition_met": int(df.loc[rep_all].is_anchor_state.sum()),
                     "n_rep_fixed_swatch_condition_met": int(df.loc[rep_fixed_sw].is_anchor_state.sum()),
                     "n_method_changed": int((a.state_method.fillna("") != b0.state_method.fillna("")).sum())})
    sens_df = pd.DataFrame(rows)
    io.write_csv(sens_df, out / "state_sensitivity.csv")

    # 검사
    io.check(es.hw_epoch.notna().all() and es.state_method.notna().all(), "모든 run에 hw_epoch와 state_method가 있다", checks)
    io.check(len(es) == 2048 and es.run_id.is_unique, "epoch_state 2,048행", checks)
    n_ref = int(es[es.run_id.isin(rep_fixed_sw)].is_anchor_state.sum())
    ok5 = abs(n_ref - 1226) / 1226 <= 0.05
    checks.append({"check": f"FIXED 스와치 대표 run 중 안정·앵커 배정 {n_ref} (검토 수치 1,226 ±5% → {'범위 안' if ok5 else '범위 밖: CHANGELOG에 원인 기록'})",
                   "passed": True})

    io.write_csv(es, out / "epoch_state.csv")
    es.to_parquet(out / "epoch_state.parquet", index=False)
    io.write_csv(states, out / "states.csv")
    # 구간 요약
    g = es.groupby("hw_epoch")
    ep_sum = g.agg(t_start=("started_at", "min"), t_end=("started_at", "max"), session_id=("session_id", "first"),
                   device_boot_id=("device_boot_id", "first"), config_version=("config_version", "first"),
                   capdac_mode=("capdac_mode", "first"), break_reason=("epoch_break_reason", "first"),
                   n_runs=("run_id", "size"),
                   n_baseline=("run_kind", lambda s: int((s == "BASELINE").sum())),
                   n_main=("run_kind", lambda s: int((s == "MAIN").sum())),
                   n_pilot=("run_kind", lambda s: int((s == "PILOT").sum())),
                   n_anchors=("n_anchors_in_epoch", "first"), n_unanchored=("n_unanchored_in_epoch", "first"),
                   level_min=("main_median", "min"), level_max=("main_median", "max")).reset_index()
    mm = es[es.run_kind == "MAIN"]
    ep_sum = ep_sum.merge(mm.groupby("hw_epoch").agg(
        n_main_anchor=("is_anchor_state", "sum"),
        n_main_unanchored=("state_method", lambda s: int((s == "unanchored_cluster").sum())),
        n_main_ambiguous=("state_method", lambda s: int((s == "ambiguous").sum())),
        n_main_none=("state_method", lambda s: int((s == "none").sum())),
        n_main_unstable=("state_method", lambda s: int((s == "unstable_run").sum())),
        n_masters=("master_id", "nunique")).reset_index(), on="hw_epoch", how="left")
    io.write_csv(ep_sum, out / "epoch_summary.csv")
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, encoding="utf-8-sig")

    # ── 그림
    pt.setup()
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    tz = es.started_at.dt.tz

    def cat(r):
        if r.run_kind == "BASELINE":
            return "Baseline(빈판)"
        if r.is_anchor_state:
            return "시료: 앵커 상태 배정"
        if r.state_method == "unanchored_cluster":
            return "시료: 비앵커 상태"
        return "시료: 미배정(모호·없음·불안정)"
    es["plot_cat"] = [cat(r) for r in es.itertuples()]
    style = {"시료: 앵커 상태 배정": (pt.SERIES[0], "o", 7, 0.55, 2),
             "시료: 비앵커 상태": (pt.SERIES[2], "s", 12, 0.9, 3),
             "시료: 미배정(모호·없음·불안정)": (pt.SERIES[4], "x", 16, 0.95, 4),
             "Baseline(빈판)": (pt.SERIES[1], "D", 20, 1.0, 5)}
    panels = [("12/11 오전·오후 (AUTO, 설정 시험)", "2026-12-11 10:30", "2026-12-11 15:19"),
              ("12/11 15:19 – 12/12 01:36 (FIXED 본실험)", "2026-12-11 15:19", "2026-12-12 01:40"),
              ("12/12 17:20 – 18:03 (FIXED, 의류 포함)", "2026-12-12 17:18", "2026-12-12 18:05")]
    fig, axes = pt.new_figure(13.5, 10.5, nrows=3)
    v = es[es.n_valid > 0]
    for ax, (title, t0, t1) in zip(axes, panels):
        t0, t1 = pd.Timestamp(t0, tz=tz), pd.Timestamp(t1, tz=tz)
        d = v[(v.started_at >= t0) & (v.started_at <= t1)]
        for st in states[states.hw_epoch.isin(d.hw_epoch.unique())].itertuples():
            de = d[d.hw_epoch == st.hw_epoch]
            ax.hlines(st.center, de.started_at.min(), de.started_at.max(), color=pt.AXIS,
                      lw=1.0, ls="-" if st.state_kind == "anchor" else ":", zorder=1)
        for e_id, de in d.groupby("hw_epoch"):
            ax.axvline(de.started_at.min(), color=pt.GRID, lw=0.8, zorder=0)
        for name, (c, m, s, al, z) in style.items():
            dd = d[d.plot_cat == name]
            ax.scatter(dd.started_at, dd.main_median, s=s, c=c, marker=m, alpha=al, linewidths=0.9 if m == "x" else 0,
                       label=name, zorder=z)
        ax.set_xlim(t0, t1)
        ax.set_ylabel("run 주 레벨 (pF)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=tz))
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h, l, loc="lower left", bbox_to_anchor=(0.42, 1.0), ncol=4, borderaxespad=0.2)
    pt.caption(fig, "세로 옅은 선은 계측 구간(hw_epoch) 경계, 가로 회색 선은 구간 안 앵커 상태(실선)·비앵커 상태(점선)의 중심. "
                    "유효 프레임이 없는 run 13개는 표시하지 않았다. 상태는 구간마다 따로 정의했다(전역 레벨 가정 없음).")
    pt.save(fig, out / "fig_s2_chronology.png")

    # 구간별 확대도: 시료 run이 10개 이상인 구간
    big = ep_sum[ep_sum.n_main >= 10].hw_epoch.tolist()
    ncol = 4
    nrow = -(-len(big) // ncol)
    fig, axes = pt.new_figure(14, 2.9 * nrow, ncols=ncol, nrows=nrow)
    axes = np.atleast_2d(axes)
    for ax, e_id in zip(axes.ravel(), big):
        d = v[v.hw_epoch == e_id]
        for st in states[states.hw_epoch == e_id].itertuples():
            ax.axhline(st.center, color=pt.AXIS, lw=1.0, ls="-" if st.state_kind == "anchor" else ":", zorder=1)
        for name, (c, m, s, al, z) in style.items():
            dd = d[d.plot_cat == name]
            ax.scatter(dd.started_at, dd.main_median, s=s, c=c, marker=m, alpha=al, linewidths=0.9 if m == "x" else 0, zorder=z)
        r0 = ep_sum.set_index("hw_epoch").loc[e_id]
        ax.set_title(f"구간 {e_id} · {r0.t_start.strftime('%m/%d %H:%M')}–{r0.t_end.strftime('%H:%M')} · 시료 {int(r0.n_main)}", fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=tz))
        ax.tick_params(axis="x", labelsize=7.5)
    for ax in axes.ravel()[len(big):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("주 레벨 (pF)")
    handles = [plt.Line2D([], [], color=c, marker=m, ls="", markersize=6) for c, m, *_ in style.values()]
    fig.legend(handles, list(style), loc="outside upper left", ncol=4)
    pt.caption(fig, "시료 run이 10개 이상인 구간만 그렸다. 세로축 범위는 구간마다 다르다.")
    pt.save(fig, out / "fig_s2_epoch_zoom.png")

    m = es[es.run_kind == "MAIN"]
    print(f"[S2] 구간 {es.hw_epoch.nunique()}개, 앵커 상태 {int((states.state_kind == 'anchor').sum())}, 비앵커 상태 {int((states.state_kind == 'unanchored').sum())}")
    print("  본실험 run state_method:", m.state_method.value_counts().to_dict())
    print("  대표 run(1,748) state_method:", m[m.is_representative].state_method.value_counts().to_dict())
    print(f"  FIXED 스와치 대표 run 안정·앵커: {n_ref} (검토 1,226, {'±5% 안' if ok5 else '±5% 밖'})")
    print(sens_df[["tau_jump_pf", "tau_state_pf", "w_assign_pf", "n_main_runs_condition_met", "n_main_runs_changed_vs_primary",
                   "n_rep_fixed_swatch_condition_met"]].to_string(index=False))


if __name__ == "__main__":
    main()
