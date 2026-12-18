"""S0–S6 보고용 그림. 산출물만 읽는다(라벨 없음)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silsok_fdc import io, plotting as pt  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BLUE, ORANGE, AQUA, MAG, GRAY = pt.SERIES[0], pt.SERIES[1], pt.SERIES[2], pt.SERIES[4], pt.NEUTRAL
ORDER = ["V0-mean", "V0-med", "V0-trim10", "V0-trim20", "V0-seg", "V1", "V2", "V3", "V3-loc", "V3-trim",
         "R1", "R3", "R3-loc", "R3-log", "M3", "MR3", "Z3", "V5-pair", "R5-pair"]


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    pt.setup()
    fig_dir = io.out_dir("report") / "figures"
    fig_dir.mkdir(exist_ok=True)
    s2, s3, s4, s5, s6 = (io.out_dir(x) for x in ("s02_epochs_states", "s03_baselines", "s04_variants", "s05_sample_table", "s06_validity"))
    rv = pd.read_parquet(s4 / "run_variants.parquet")
    strict = pd.read_parquet(s5 / "sample_features_strict.parquet")
    cand = pd.read_parquet(s5 / "sample_features_candidate.parquet")
    a2 = rv[rv.is_a2_run]
    states = pd.read_csv(s2 / "states.csv")
    vsum = pd.read_csv(s6 / "variant_summary.csv").set_index("variant")
    fam = pd.read_csv(s4 / "variant_definitions.csv").set_index("variant")

    # 1. 전처리 전후 분포 (시료 단위, 정책 A2, 엄격판)
    panels = [("V0-seg", "원시 레벨 (V0-seg, pF)", "전처리 전"), ("V1", "기록된 ΔC (V1, pF)", "원본 계측 프로그램의 차감"),
              ("V3", "구간·상태 기준 차감 (V3, pF)", "주 경로(가산)"), ("V3-loc", "시간 국소 기준 차감 (V3-loc, pF)", "비교"),
              ("R3", "상대 변화율 (R3, 비)", "주 경로(상대)"), ("Z3", "상태 안 표준화 (Z3, z)", "상태 제거판")]
    fig, axes = pt.new_figure(13, 6.2, ncols=3, nrows=2)
    for ax, (v, xl, tag) in zip(axes.ravel(), panels):
        x = strict[v].dropna()
        lo, hi = np.quantile(x, [0.005, 0.995])
        if v == "V0-seg":
            lo, hi = x.min(), x.max()
        ax.hist(x.clip(lo, hi), bins=70, color=BLUE, edgecolor="white", linewidth=0.3)
        ax.set_xlabel(xl)
        ax.set_title(f"{tag} · 시료 {len(x):,} / 1,748", fontsize=9.5)
        ax.text(0.98, 0.95, f"중앙값 {x.median():.3g}\n로버스트 SD {io.robust_sd(x):.3g}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=pt.INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("시료 수")
    fig.suptitle("전처리 전후 시료 값 분포 (정책 A2, 엄격판)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    pt.caption(fig, "V0-seg의 여러 봉우리는 계측 상태(레벨)의 차이다. V1·V3·V3-loc·R3·Z3는 양 끝 0.5%를 가장자리 칸에 모았다. 값이 없는 시료는 그리지 않았다(패널 제목의 수).")
    pt.save(fig, fig_dir / "fig01_distribution_before_after.png")

    # 2. 계측 상태별 분포
    d = a2[a2.state_id.notna() & (a2.run_stable == 1)]
    cnt = d.groupby("state_id").size()
    keep = cnt[cnt >= 10].index
    t0 = d[d.state_id.isin(keep)].groupby("state_id").started_at.min().sort_values()
    order = t0.index.tolist()
    kind = states.set_index("state_id").state_kind
    rows = [("V0-seg", "원시 레벨 V0-seg (pF)"), ("V1", "기록된 ΔC V1 (pF)"), ("V3", "V3 (pF)"), ("R3", "R3 (비)"), ("M3", "상태 중앙값 제거 M3 (pF)")]
    fig, axes = pt.new_figure(13.5, 12.5, nrows=len(rows), sharex=True)
    for ax, (v, yl) in zip(axes, rows):
        data, pos, cols = [], [], []
        for i, sid in enumerate(order):
            x = d.loc[d.state_id == sid, v].dropna()
            if len(x) >= 5:
                data.append(x.to_numpy()); pos.append(i); cols.append(BLUE if kind[sid] == "anchor" else AQUA)
        bp = ax.boxplot(data, positions=pos, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker=".", markersize=2.5, markerfacecolor=GRAY, markeredgecolor=GRAY, alpha=0.6),
                        medianprops=dict(color=pt.INK, linewidth=1.2), whiskerprops=dict(color=pt.INK2, linewidth=0.8),
                        capprops=dict(color=pt.INK2, linewidth=0.8), boxprops=dict(linewidth=0))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.75)
        if v == "V0-seg":
            b3 = states.set_index("state_id").center
            ax.scatter([i for i, s in enumerate(order) if kind[s] == "anchor"], [b3[s] for s in order if kind[s] == "anchor"],
                       marker="D", s=22, color=ORANGE, zorder=5)
        if v != "V0-seg":
            ax.axhline(0, color=pt.AXIS, lw=0.8)
            allv = np.concatenate(data)
            lo, hi = np.quantile(allv, [0.01, 0.99]); pad = 0.15 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(yl)
        sep = vsum.at[v, "state_sep_index"]
        ax.set_title(f"{v}: 상태 간 분리 지수 {sep:.2f} (상태 중앙값의 SD ÷ 상태 안 산포)" if v != "M3" else f"{v}: 상태 중앙값을 0으로 맞춤(구성상 분리 지수 0). 표준화 조건(시료 30·원단 3 이상)을 만족한 상태만", fontsize=9.5)
    axes[-1].set_xticks(range(len(order)))
    axes[-1].set_xticklabels([f"{s}\n{t0[s].strftime('%d일 %H:%M')}\nn={cnt[s]}" for s in order], fontsize=7.5)
    axes[0].legend(handles=[Patch(facecolor=BLUE, alpha=0.75, label="앵커 상태(같은 구간 Baseline 있음)"),
                            Patch(facecolor=AQUA, alpha=0.75, label="비앵커 상태(Baseline 없음)"),
                            Line2D([], [], marker="D", ls="", color=ORANGE, label="구간·상태 기준값 B3")],
                   loc="lower left", bbox_to_anchor=(0.45, 1.0), ncol=3, borderaxespad=0.2)
    fig.suptitle("계측 상태별 시료 값 분포 (정책 A2 run, 시료 10개 이상인 상태, 시간순)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    pt.caption(fig, "상자는 사분위, 수염은 1.5×IQR. 세로축은 V1·V3·R3·M3에서 1–99% 범위로 잘랐다. 상태와 소재가 겹치므로 상태 간 차이가 계측 효과인지 소재 효과인지는 이 그림으로 구분할 수 없다.")
    pt.save(fig, fig_dir / "fig02_state_distributions.png")

    # 3. 재측정 편차
    imp = pd.read_csv(s6 / "remeasure_deviation_improvement.csv")
    fig, axes = pt.new_figure(13, 6.4, ncols=2)
    ax = axes[0]
    c = imp[imp.pair_group == "같은 구간·다른 상태"].set_index("variant").reindex(ORDER).dropna(subset=["n_pairs"])
    y = np.arange(len(c))[::-1]
    solid = c.n_pairs >= 5
    ax.barh(y[solid.to_numpy()], c.ratio_to_sigma_repeat[solid], color=BLUE, height=0.62)
    ax.barh(y[~solid.to_numpy()], c.ratio_to_sigma_repeat[~solid], color="white", edgecolor=GRAY, height=0.62, hatch="///")
    ax.axvline(cfg["validity"]["t3_factor"], color=pt.INK, lw=1.0, ls="--")
    ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels(c.index)
    for yi, (v, r) in zip(y, c.iterrows()):
        ax.text(r.ratio_to_sigma_repeat * 1.12, yi, f"{r.ratio_to_sigma_repeat:.2g}  (쌍 {int(r.n_pairs)})", va="center", fontsize=7.8, color=pt.INK2)
    ax.set_xlim(0.2, 400)
    ax.set_xlabel("|차| 중앙값 ÷ 그 변형의 같은 상태 재현성 sigma_repeat (로그 축)")
    ax.set_title("같은 시료를 다른 상태에서 다시 쟀을 때의 편차 (T3)\n점선 = 통과 기준 2. 빗금 = 쌍 5개 미만(판정 보류)", fontsize=9.5)
    ax = axes[1]
    for k, (grp, col, mk) in enumerate([("같은 상태", ORANGE, "o"), ("같은 구간·다른 상태", BLUE, "s")]):
        g = imp[imp.pair_group == grp].set_index("variant").reindex(ORDER)
        yy = np.arange(len(ORDER))[::-1]
        ok = g.improvement_pct_vs_raw.notna() & (g.n_pairs >= 5)
        ax.scatter(g.improvement_pct_vs_raw[ok], yy[ok.to_numpy()], color=col, marker=mk, s=38, zorder=3, label=grp)
    ax.axvline(0, color=pt.AXIS, lw=1.0)
    ax.set_yticks(np.arange(len(ORDER))[::-1]); ax.set_yticklabels(ORDER)
    ax.set_xlabel("원시 평균(V0-mean) 대비 |차| 중앙값 개선율 (%), 같은 쌍·같은 단위 기준")
    pt.top_legend(ax, "동일 시료 재측정 편차 개선율", ncol=2)
    ax.set_xlim(-40, 105)
    pt.caption(fig, "개선율 = 1 − (변형의 |차| 중앙값 ÷ 같은 쌍에서 단위를 맞춘 V0-mean의 |차| 중앙값). 상대 계열은 V0-mean 차이를 평균 레벨로 나눈 값과 비교했다. "
                    "쌍 5개 미만과 z 단위(Z3)는 오른쪽 그림에서 뺐다. V5·R5는 같은 쌍으로 오프셋을 추정했으므로 과대 평가다(교차검증 잔차는 표 참조).")
    pt.save(fig, fig_dir / "fig03_remeasure_deviation.png")

    # 4. 활용률
    util = pd.read_csv(s5 / "variant_utilization_samples.csv").set_index("variant").reindex(ORDER)
    fig, ax = pt.new_figure(9.5, 6.2)
    y = np.arange(len(util))[::-1]
    ax.barh(y, util.n_strict, color=BLUE, height=0.62, label="엄격판")
    add = util.n_candidate - util.n_strict
    ax.barh(y, add, left=util.n_strict + 6, color=MAG, height=0.62, label="후보 포함판에서 추가")
    for yi, (v, r) in zip(y, util.iterrows()):
        txt = f"{int(r.n_strict):,} ({r.pct_strict:.1f}%)" + (f" → {int(r.n_candidate):,} ({r.pct_candidate:.1f}%)" if r.n_candidate > r.n_strict else "")
        ax.text(max(r.n_candidate, r.n_strict) + 25, yi, txt, va="center", fontsize=8, color=pt.INK2)
    ax.axvline(1748, color=pt.INK, lw=0.9, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(util.index); ax.set_xlim(0, 2450); ax.set_xlabel("값이 있는 시료 수 (전체 1,748, 점선)")
    pt.top_legend(ax, "변형별 데이터 활용률 (시료 단위, 정책 A2)", ncol=2)
    pt.caption(fig, "모든 시료는 두 판 모두에 남아 있다(1,748행). 막대는 그 변형의 값이 결측이 아닌 시료 수다.")
    pt.save(fig, fig_dir / "fig04_utilization.png")

    # 5. T1: 빈판 교차검증 잔차와 산포 팽창
    loo = pd.read_csv(s3 / "baseline_loo_residuals.csv")
    t1 = pd.read_csv(s6 / "t1_baseline_residuals.csv").set_index("baseline")
    sig = t1.sigma_repeat_pF.iloc[0]
    fig = plt.figure(figsize=(13, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    bins = np.linspace(-1.5, 1.5, 41)
    for k, (col, nm, key) in enumerate([("res_B3", "B3: 구간·상태 중앙값", "B3"), ("res_B4", "B4: 시간 국소(최대 3개)", "B4"),
                                        ("res_prev_single", "직전 Baseline 하나", "B1(직전 Baseline 하나)")]):
        ax = fig.add_subplot(gs[0, k])
        x = loo[col].dropna()
        ax.hist(x.clip(-1.5, 1.5), bins=bins, color=ORANGE, edgecolor="white", linewidth=0.3)
        ax.axvline(-sig, color=pt.INK, lw=1, ls="--"); ax.axvline(sig, color=pt.INK, lw=1, ls="--")
        ax.set_title(f"{nm}\n잔차 로버스트 SD {t1.at[key, 'sigma_baseline_pF']:.3f} pF (n={len(x)})", fontsize=9.5)
        ax.set_xlabel("빈판 교차검증 잔차 (pF)")
        if k == 0:
            ax.set_ylabel("Baseline 수")
    infl = pd.read_csv(s6 / "t1_variance_inflation_by_state.csv")
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(len(infl)); w = 0.2
    for k, (v, col, lab) in enumerate([("V0-seg", GRAY, "원시 레벨 V0-seg (= V3)"), ("V1", BLUE, "기록된 ΔC (V1)"),
                                        ("V2", AQUA, "V2 (연결 Baseline 재요약)"), ("V3-loc", MAG, "V3-loc (시간 국소 기준)")]):
        ax.bar(x + (k - 1.5) * w, infl[f"master_sd_{v}"], width=w - 0.02, color=col, label=lab)
    ax.axhline(sig, color=pt.INK, lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([f"{s}\n시료 {n} · 원단 {m}" for s, n, m in zip(infl.state_id, infl.n, infl.n_masters)], fontsize=8)
    ax.set_ylabel("상태 안 MASTER_ID 중앙값의 SD (pF)")
    pt.top_legend(ax, "Baseline 차감이 원단별 오프셋을 더하는가 (T1 보조: 상태 안 원단 간 SD)", ncol=4)
    pt.caption(fig, f"점선은 같은 시료·같은 상태 재측정 재현성 sigma_repeat = {sig:.3f} pF. 위: 양 끝은 ±1.5 pF에 모았다. 아래: V3는 상태 안에서 상수를 빼므로 V0-seg와 같다. "
                    "원단이 2개뿐인 상태(E022-A1)는 SD를 계산하지 않았다.")
    pt.save(fig, fig_dir / "fig05_t1_baseline_error.png")

    # 6. 교차 상태 쌍: 가산 대 상대
    pv = pd.read_parquet(s4 / "pair_variant_diffs.parquet")
    ref = pd.read_csv(s3 / "baseline_reference.csv").set_index("state_id")
    cs = pv[(pv.pair_kind == "cross_state_same_epoch") & (pv.both_stable == 1)]
    s_, r_ = "E028-A1", "E028-A2"
    p1 = cs[(cs.state_a == s_) & (cs.state_b == r_)]; p2 = cs[(cs.state_a == r_) & (cs.state_b == s_)]
    xr = np.concatenate([p1.level_b, p2.level_a]); ys = np.concatenate([p1.level_a, p2.level_b])
    fig, axes = pt.new_figure(12.5, 5.2, ncols=2)
    ax = axes[0]
    ax.scatter(xr, ys, s=34, color=BLUE, zorder=3, label="같은 시료의 두 측정")
    xx = np.linspace(xr.min() - 0.4, xr.max() + 0.4, 10)
    bs, br = ref.at[s_, "B3"], ref.at[r_, "B3"]
    ax.plot(xx, xx + (bs - br), color=ORANGE, lw=2, label=f"가산 예측: C + ({bs - br:.2f})")
    ax.plot(xx, xx * bs / br, color=AQUA, lw=2, ls="--", label=f"배율 예측: C × {bs / br:.3f}")
    ax.set_xlabel(f"{r_} 상태에서의 레벨 (pF, 기준값 {br:.2f})"); ax.set_ylabel(f"{s_} 상태에서의 레벨 (pF, 기준값 {bs:.2f})")
    pt.top_legend(ax, f"같은 시료를 두 상태에서 잰 값 ({s_} ↔ {r_}, 쌍 {len(xr)}개)", ncol=1)
    ax = axes[1]
    c2 = cs[cs["d_V3"].notna() & cs["d_R3"].notna()]
    za = c2["d_V3"].abs() / vsum.at["V3", "sigma_repeat"]; zr = c2["d_R3"].abs() / vsum.at["R3", "sigma_repeat"]
    for a_, b_ in zip(za, zr):
        ax.plot([0, 1], [a_, b_], color=pt.GRID, lw=1, zorder=1)
    ax.scatter(np.zeros(len(za)), za, color=ORANGE, s=34, zorder=3); ax.scatter(np.ones(len(zr)), zr, color=AQUA, s=34, zorder=3)
    ax.axhline(cfg["validity"]["t3_factor"], color=pt.INK, lw=1, ls="--")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"가산 V3\n중앙값 {za.median():.2f}", f"상대 R3\n중앙값 {zr.median():.2f}"]); ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("교차 상태 |차| ÷ sigma_repeat (각자 단위)"); ax.set_yscale("log")
    ax.set_title(f"보정 후 남는 차이 (쌍 {len(c2)}개, 시료 {c2.task_id.nunique()}개)\n점선 = 통과 기준 2", fontsize=9.5)
    pt.caption(fig, "왼쪽: 두 선은 빈판 기준값만으로 만든 예측이다(시료 쌍으로 맞추지 않음). 오른쪽: 선은 같은 쌍을 잇는다. 쌍이 13개(시료 8개)뿐이라 차이의 95% 구간이 0을 포함한다(T7: 구분 불가).")
    pt.save(fig, fig_dir / "fig06_additive_vs_relative.png")

    # 7. 산포 대 레벨
    svl = pd.read_csv(s6 / "spread_vs_level.csv")
    meta = json.loads((s6 / "spread_vs_level_meta.json").read_text(encoding="utf-8"))
    fig, ax = pt.new_figure(7.6, 5.4)
    for mode, mk, col in (("auto", "o", ORANGE), ("fixed", "s", BLUE)):
        g = svl[svl.capdac_mode == mode]
        ax.scatter(g.level, g.within_master_sd, s=18 + 0.25 * g.n, marker=mk, color=col, alpha=0.9, label=f"{mode.upper()} 모드", zorder=3)
    for r in svl.itertuples():
        ax.annotate(r.state_id, (r.level, r.within_master_sd), xytext=(4, 3), textcoords="offset points", fontsize=6.8, color=pt.INK2)
    xx = np.array([svl.level.min() * 0.9, svl.level.max() * 1.1])
    k = np.exp(np.median(np.log(svl.within_master_sd) - np.log(svl.level)))
    ax.plot(xx, k * xx, color=pt.INK, lw=1, ls="--"); ax.text(xx[1], k * xx[1], " 비례(기울기 1)", fontsize=7.5, va="center", color=pt.INK2)
    ax.axhline(np.median(svl.within_master_sd), color=pt.INK, lw=1, ls=":")
    ax.text(xx[1], np.median(svl.within_master_sd), " 일정(기울기 0)", fontsize=7.5, va="center", color=pt.INK2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(xx[0], xx[1] * 1.45)
    ax.set_xlabel("상태 레벨 (pF, 로그 축)"); ax.set_ylabel("같은 원단 안 시료 간 로버스트 SD (pF, 로그 축)")
    pt.top_legend(ax, f"같은 원단 안 산포는 레벨이 높을수록 크다\n로그–로그 기울기 {meta['loglog_slope']:.2f} (95% {meta['loglog_slope_lo']:.2f}–{meta['loglog_slope_hi']:.2f}), Spearman {meta['spearman_rho']:.2f}", ncol=2)
    pt.caption(fig, "점 크기는 시료 수. 원단당 6개 이상인 원단만 썼다. 감도(배율) 변화와 높은 레벨에서의 접촉 잡음 증가는 이 자료로 구분되지 않는다.")
    pt.save(fig, fig_dir / "fig07_spread_vs_level.png")

    # 8. 특징 분류
    fr = pd.read_csv(s6 / "feature_roles.csv")
    fr = fr[fr.blank_eps2.notna() | fr.icc.notna()].reset_index(drop=True)
    rc = {"instrument": ORANGE, "mixed": GRAY, "material_candidate": BLUE}
    fig, axes = pt.new_figure(12.5, 7.0, ncols=3, sharey=True)
    y = np.arange(len(fr))[::-1]
    cols = fr.role.map(rc)
    axes[0].scatter(fr.blank_eps2, y, c=cols, s=36, zorder=3)
    axes[0].axvline(cfg["validity"]["feature_roles"]["blank_strong_eps2"], color=pt.INK, lw=1, ls="--")
    axes[0].set_xlabel("빈판 의존성: 구간·상태 요인 ε²"); axes[0].set_title("① Baseline run에서 상태에 따라 달라지는가\n점선 = '뚜렷' 기준 0.26", fontsize=9.5)
    axes[1].scatter(fr.icc, y, c=cols, s=36, zorder=3)
    axes[1].axvline(cfg["validity"]["icc_min"], color=pt.INK, lw=1, ls="--")
    axes[1].set_xlabel("재현성: 같은 시료·같은 상태 ICC"); axes[1].set_title("② 다시 재도 같은 값인가\n점선 = 기준 0.5", fontsize=9.5)
    axes[2].hlines(y, fr.effect_lo, fr.effect_hi, color=cols, lw=2, zorder=2)
    axes[2].scatter(fr.effect_delta, y, c=cols, s=36, zorder=3)
    axes[2].axvline(0, color=pt.INK, lw=1)
    axes[2].set_xlabel("빈판 대비 효과: Cliff's delta (95% 구간)"); axes[2].set_title("③ 시료를 올리면 빈판과 달라지는가", fontsize=9.5)
    axes[0].set_yticks(y); axes[0].set_yticklabels(fr.feature)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=ORANGE, label="instrument (소재 모델 입력에서 제외)"),
                        Line2D([], [], marker="o", ls="", color=GRAY, label="mixed"),
                        Line2D([], [], marker="o", ls="", color=BLUE, label="material_candidate (해당 없음)")],
               loc="outside upper left", ncol=3, title="S1 특징의 역할 분류 (라벨 없는 세 검사)", title_fontproperties={"weight": "bold", "size": 11}, alignment="left")
    pt.caption(fig, "레벨 특징(mean_raw … q95)은 상태를 그대로 담으므로 ①이 1에 가깝고, 산포 특징은 빈판에서도 상태에 따라 달라지며 시료 효과가 없다. 재현성 기준 0.5를 넘는 특징은 없다.")
    pt.save(fig, fig_dir / "fig08_feature_roles.png")

    # 9. 등급: 구간별 구성과 등급 C 후보 출처
    fig, axes = pt.new_figure(13, 4.8, ncols=2, gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    g = strict.groupby(["a2_hw_epoch", "grade"]).size().unstack(fill_value=0).reindex(columns=["A", "B", "C"], fill_value=0)
    x = np.arange(len(g)); bottom = np.zeros(len(g))
    for gr, col in (("A", BLUE), ("B", AQUA), ("C", MAG)):
        ax.bar(x, g[gr], bottom=bottom, color=col, width=0.72, label={"A": "A: 대표 run이 안정·앵커 상태", "B": "B: 다른 run이 조건 충족", "C": "C: 조건 충족 run 없음"}[gr], edgecolor="white", linewidth=1.2)
        bottom += g[gr].to_numpy()
    for xi, (ep, r) in zip(x, g.iterrows()):
        ax.text(xi, r.sum() + 6, f"{int(r.sum())}", ha="center", fontsize=7.5, color=pt.INK2)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(e)}" for e in g.index]); ax.set_xlabel("계측 구간(hw_epoch) 번호, 정책 A2 선택 run 기준"); ax.set_ylabel("시료 수")
    tot = strict.grade.value_counts()
    pt.top_legend(ax, f"커버리지 등급: A {tot.get('A', 0):,} / B {tot.get('B', 0):,} / C {tot.get('C', 0):,} (합 1,748)", ncol=3)
    ax = axes[1]
    vs = cand[cand.grade == "C"].value_source.value_counts()
    names = {"cand_borrowed_anchor": "다른 구간 앵커 차용", "cand_unstable_main_level": "불안정 run의 주 레벨", "cand_pair_offset": "쌍 오프셋(B5)", "none": "후보 없음"}
    vs = vs.reindex([k for k in names if k in vs.index])
    yy = np.arange(len(vs))[::-1]
    ax.barh(yy, vs.values, color=[MAG if k != "none" else GRAY for k in vs.index], height=0.6)
    for yi, v_ in zip(yy, vs.values):
        ax.text(v_ + 3, yi, str(int(v_)), va="center", fontsize=8.5, color=pt.INK2)
    ax.set_yticks(yy); ax.set_yticklabels([names[k] for k in vs.index]); ax.set_xlim(0, vs.max() * 1.2)
    ax.set_title(f"등급 C {int(vs.sum())}개의 후보값 출처 (후보 포함판)", fontsize=9.5); ax.set_xlabel("시료 수")
    pt.caption(fig, "후보값은 conf ≤ 0.3으로 표시되며 주 경로에 쓰지 않는다. 후보가 없는 시료도 원시 레벨(V0 계열)은 모두 있다.")
    pt.save(fig, fig_dir / "fig09_grades.png")

    # 10. 타당성 판정 행렬
    tests = ["T1", "T2", "T3", "T4", "T5"]
    vs_ = vsum.reindex(ORDER)
    fig, ax = pt.new_figure(8.6, 6.6)
    ax.set_xlim(-0.5, len(tests) - 0.5); ax.set_ylim(-0.5, len(ORDER) - 0.5); ax.invert_yaxis(); ax.grid(False)
    sym = {"통과": ("✓ 통과", pt.STATUS["good"]), "미통과": ("× 미통과", pt.STATUS["critical"]), "—": ("— 해당 없음·보류", GRAY)}
    for i, v in enumerate(ORDER):
        for j, t in enumerate(tests):
            lab, col = sym[vs_.at[v, t]]
            ax.add_patch(plt.Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, facecolor=col, alpha=0.16 if vs_.at[v, t] != "—" else 0.07, edgecolor="none"))
            ax.text(j, i, lab.split(" ")[0] + " " + lab.split(" ", 1)[1] if vs_.at[v, t] != "—" else "—", ha="center", va="center", fontsize=8.2, color=pt.INK)
    ax.set_xticks(range(len(tests)))
    ax.set_xticklabels(["T1\n빈판 잔차", "T2\n같은 상태\n재현성", "T3\n교차 상태\n일치", "T4\n전환\n불연속", "T5\n빈판 대비\n효과"], fontsize=8.5)
    ax.xaxis.tick_top(); ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("변형별 라벨 없는 타당성 판정 (각 변형의 단위로 평가)", pad=58)
    pt.caption(fig, "— : 그 검사가 해당하지 않거나(차감 없음), 판정에 필요한 쌍·사례가 5개 미만. V5·R5의 T3·T4는 같은 쌍으로 오프셋을 추정한 결과라 과대 평가다. T6·T7은 본문 표 참조.")
    pt.save(fig, fig_dir / "fig10_validity_matrix.png")

    # 11. 상태 분리 지수
    fig, ax = pt.new_figure(8.6, 5.4)
    o2 = [v for v in ORDER if v not in ("M3", "MR3", "Z3")]
    val = vsum.reindex(o2).state_sep_index
    y = np.arange(len(o2))[::-1]
    fc = [pt.FAMILY_COLOR.get(fam.at[v, "family"], GRAY) for v in o2]
    ax.barh(y, val, color=fc, height=0.62)
    for yi, v_ in zip(y, val):
        ax.text(v_ * 1.1, yi, f"{v_:.2f}", va="center", fontsize=8, color=pt.INK2)
    ax.set_xscale("log"); ax.set_xlim(0.1, 120); ax.set_yticks(y); ax.set_yticklabels(o2)
    ax.axvline(1, color=pt.INK, lw=1, ls="--")
    ax.set_xlabel("상태 간 분리 지수 = (구간·상태 중앙값의 SD) ÷ (상태 안 시료 간 산포), 로그 축")
    fams = ["원시 레벨", "가산(차)", "상대(비)", "후보 전용"]
    pt.top_legend(ax, "전처리 후 계측 상태 효과가 얼마나 남는가", ncol=4, handles=[Patch(facecolor=pt.FAMILY_COLOR[f]) for f in fams], labels=fams)
    pt.caption(fig, "1(점선)보다 크면 상태 사이의 차이가 상태 안 시료 간 차이보다 크다. M3·MR3·Z3는 구성상 0이라 뺐다. "
                    "V1·V2·V3-loc는 Baseline 잡음이 분모(상태 안 산포)를 키워 지수가 낮게 보인다. 남은 차이에는 소재 차이도 섞여 있을 수 있다(라벨 없이는 구분 불가).")
    pt.save(fig, fig_dir / "fig11_state_separation.png")
    print("[S6b] 그림", len(list(fig_dir.glob("*.png"))), "개 →", fig_dir)


if __name__ == "__main__":
    main()
