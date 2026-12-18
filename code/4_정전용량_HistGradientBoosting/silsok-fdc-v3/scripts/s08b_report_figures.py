"""S7–S8 보고·발표용 그림. PNG(300 DPI)와 SVG를 함께 저장한다. 산출물만 읽는다."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silsok_fdc import io, modeling as M, plotting as pt  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BLUE, ORANGE, AQUA, YEL, MAG, GREEN, VIO, GRAY = *pt.SERIES[:7], pt.NEUTRAL
KIND_COLOR = {"nc": GRAY, "diel": BLUE, "thick": ORANGE, "ref": MAG, "auto": AQUA}
KIND_KO = {"nc": "음성 대조(계측 상태·품질·두께만)", "diel": "유전율 특징", "thick": "유전율 + 두께", "ref": "참고(모델 입력으로 쓰지 않음)", "auto": "안쪽 fold가 고른 조합"}
MODELS = ["LR", "KNN", "SVM", "RF", "HGB", "XGB", "LGBM", "CAT", "MLP"]
VER = {"strict": "엄격", "candidate": "후보 포함"}
FIG = io.out_dir("report_s7_s8") / "figures"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)


def lab(fs, ver):
    return f"{fs} · {VER.get(ver, ver)}" if len(M.FEATURE_SETS.get(fs, {"versions": [0]})["versions"]) > 1 else fs


def heat(ax, Z, xt, yt, cmap, vmin, vmax, fmt="{:.2f}", fs=7.5, thresh=None):
    im = ax.imshow(Z, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xt)), xt)
    ax.set_yticks(range(len(yt)), yt)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    thresh = vmin + 0.6 * (vmax - vmin) if thresh is None else thresh
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if not np.isnan(Z[i, j]):
                ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=fs, color="white" if Z[i, j] > thresh else pt.INK)
    return im


def main():
    pt.setup()
    plt.rcParams.update({"svg.fonttype": "none"})
    cm = M.load_cfg_m()
    classes = cm["classes"]
    s7, s8 = io.out_dir("s07_confound_controls"), io.out_dir("s08_dielectric_only")
    ev7 = json.loads((s7 / "evidence_grade.json").read_text(encoding="utf-8"))
    chance = ev7["chance"]
    rows = pd.read_csv(s8 / "screen_results.csv")
    nr = pd.read_csv(s8 / "nested_results.csv")
    d = M.frames()["strict"]

    # ---- 1. 소재 × (구간·상태) 교란
    ct = pd.crosstab(d.stratum, d.label)[classes]
    order = d.groupby("stratum").a2_started_at.min().sort_values().index
    ct = ct.loc[order]
    lev = d.groupby("stratum").a2_state_level.median().reindex(order)
    nm = d.groupby("stratum").master_id.nunique().reindex(order)
    fig, ax = pt.new_figure(7.6, 9.2)
    Z = ct.to_numpy(dtype=float)
    Zs = np.where(Z > 0, Z, np.nan)
    yt = [f"{s}  ({'' if np.isnan(l) else f'{l:.1f} pF, '}원단 {n})" for s, l, n in zip(order, lev, nm)]
    heat(ax, Zs, classes, yt, pt.SEQ, 0, np.nanmax(Z), "{:.0f}")
    ax.set_title("소재 × 계측 구간·상태별 스와치 수 (시간순)")
    ax.set_xlabel("소재(소분류)")
    single = int(((ct > 0).sum(axis=1) == 1).sum())
    pt.caption(fig, f"묶음 {len(ct)}개 중 {single}개는 한 소재만 측정됐다. 빈칸은 0. 'NA:'는 상태가 확정되지 않은 시료(등급 C). 괄호: 상태 레벨, MASTER_ID 수.")
    save(fig, "fig01_confound_class_by_state")

    # ---- 2. fold별 소재 분포
    dist = pd.read_csv(s7 / "fold_class_distribution.csv")
    d0 = dist[dist.repeat == 0]
    fig, axes = pt.new_figure(9.5, 3.4, ncols=2)
    a = d0.pivot(index="outer_fold", columns="class", values="n_test_samples")[classes]
    b = d0.pivot(index="outer_fold", columns="class", values="n_test_masters")[classes]
    heat(axes[0], a.to_numpy(float), classes, [f"fold {i}" for i in a.index], pt.SEQ, 0, a.to_numpy().max(), "{:.0f}", 8)
    axes[0].set_title("시험 fold의 시료 수 (반복 0)")
    heat(axes[1], b.to_numpy(float), classes, [f"fold {i}" for i in b.index], pt.SEQ, 0, b.to_numpy().max() * 1.6, "{:.0f}", 8)
    axes[1].set_title("시험 fold의 MASTER_ID 수 (반복 0)")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=7.5)
    pt.caption(fig, "같은 MASTER_ID는 한 fold에만 들어간다. 면·폴리는 MASTER_ID가 5개라 fold마다 하나씩이다. 반복 0의 바깥 fold는 분광 프로젝트의 기존 분할과 같다.")
    save(fig, "fig02_fold_class_distribution")

    # ---- 3. 음성 대조
    # 보고서 표와 같은 기준(반복별 fold 밖 예측을 모아 계산한 Macro F1)을 쓴다
    ncs = rows[rows.kind == "nc"].rename(columns={"feature_set": "control", "macro_f1": "macro_f1_mean"})
    names = ["NC1", "NC1-순서", "NC1-상태", "NC1-레벨", "NC2", "NC3", "NC4", "NC1+TH"]
    desc = {"NC1": "NC1\n구간·상태 레벨\n·순서·모드", "NC2": "NC2\nNC1 + 계측 기인\n특징 + Baseline", "NC3": "NC3\n등급·결측\n·conf", "NC4": "NC4\n두께만", "NC1+TH": "NC1 + 두께", "NC1-순서": "측정 순서만", "NC1-상태": "구간·상태\n·모드만", "NC1-레벨": "상태 레벨만"}
    fig, ax = pt.new_figure(8.2, 4.2)
    for i, n in enumerate(names):
        g = ncs[ncs.control == n].set_index("model").reindex(MODELS)
        ax.bar(i, g.macro_f1_mean.max(), width=0.62, color=GRAY, alpha=0.35, zorder=1)
        ax.scatter(np.full(len(g), i) + np.linspace(-0.2, 0.2, len(g)), g.macro_f1_mean, s=20, color=pt.INK, zorder=3)
        ax.text(i, g.macro_f1_mean.max() + 0.015, f"{g.macro_f1_mean.max():.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.axhline(chance["uniform_macro_f1"], color=pt.STATUS["critical"], lw=1.2, ls="--")
    ax.text(len(names) - 0.55, chance["uniform_macro_f1"] + 0.01, f"무작위 추측 {chance['uniform_macro_f1']:.2f}", color=pt.INK2, fontsize=8, ha="right")
    ax.set_xticks(range(len(names)), [desc[n] for n in names])
    ax.set_ylabel("Macro F1 (MASTER_ID 그룹 5-fold, 반복 5회 평균)")
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, max(0.8, ncs.macro_f1_mean.max() + 0.1))
    ax.set_title("유전율 값 없이 얻는 성능: 음성 대조 모델")
    pt.caption(fig, "막대는 모델 9종 중 최고, 점은 모델별 값. 유전율 측정값을 넣지 않은 모델이므로, 이 높이까지는 소재 신호의 근거가 되지 않는다.")
    save(fig, "fig03_negative_controls")

    # ---- 4. 전처리 × 모델 히트맵
    piv = rows.pivot_table(index=["feature_set", "version"], columns="model", values="macro_f1")[MODELS]
    kinds = rows.drop_duplicates(["feature_set", "version"]).set_index(["feature_set", "version"]).kind
    blocks = []
    for k in ("nc", "diel", "thick", "ref"):
        idx = [i for i in piv.index if kinds[i] == k]
        blocks.append(piv.loc[idx].assign(best=lambda x: x.max(axis=1)).sort_values("best", ascending=False).drop(columns="best"))
    pv = pd.concat(blocks)
    fig, ax = pt.new_figure(8.4, 0.27 * len(pv) + 1.6)
    im = heat(ax, pv.to_numpy(float), [M.MODEL_KO[m].replace("히스토그램 GB", "HistGB").replace("랜덤 포레스트", "RF").replace("로지스틱 회귀", "로지스틱").replace("소규모 MLP", "MLP") for m in MODELS],
              [lab(*i) for i in pv.index], pt.SEQ, chance["uniform_macro_f1"], max(0.85, np.nanmax(pv.to_numpy())), "{:.2f}", 7)
    pos = 0
    for k, b in zip(("nc", "diel", "thick", "ref"), blocks):
        ax.add_patch(plt.Rectangle((-0.5, pos - 0.5), len(MODELS), len(b), fill=False, ec=KIND_COLOR[k], lw=2, clip_on=False))
        pos += len(b)
    ax.tick_params(axis="x", labelsize=7.5, top=True, labeltop=True, bottom=False, labelbottom=False)
    fig.colorbar(im, ax=ax, shrink=0.4, label="Macro F1")
    ax.legend([Patch(fc="none", ec=KIND_COLOR[k], lw=2) for k in ("nc", "diel", "thick", "ref")], [KIND_KO[k] for k in ("nc", "diel", "thick", "ref")],
              loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2, fontsize=8)
    fig.suptitle("전처리(특징 집합) × 모델별 Macro F1 — 스와치 1,678개, 기본 하이퍼파라미터, 반복 5회", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, "fig04_preprocessing_by_model_heatmap")

    # ---- 5. 특징 집합별 최고 모델과 대조선 (핵심)
    best = rows.sort_values("macro_f1", ascending=False).groupby(["feature_set", "version"], sort=False).head(1)
    best = best[best.kind != "nc"].sort_values("macro_f1")
    nc_best = {n: ncs[ncs.control == n].macro_f1_mean.max() for n in ("NC1", "NC2", "NC4")}
    fig, ax = pt.new_figure(8.6, 0.25 * len(best) + 1.8)
    yy = np.arange(len(best))
    ax.barh(yy, best.macro_f1, color=[KIND_COLOR[k] for k in best.kind], height=0.68, zorder=2)
    ax.errorbar(best.macro_f1, yy, xerr=[best.macro_f1 - best.macro_f1_ci_lo, best.macro_f1_ci_hi - best.macro_f1], fmt="none", ecolor=pt.INK, elinewidth=0.9, capsize=2, zorder=3)
    for y_, r in zip(yy, best.itertuples()):
        ax.text(max(r.macro_f1_ci_hi, r.macro_f1) + 0.008, y_, f"{r.macro_f1:.2f}  {r.model}", va="center", fontsize=7.5)
    for (n, v), ls in zip(nc_best.items(), ("-", "--", ":")):
        ax.axvline(v, color=pt.INK, lw=1.2, ls=ls, zorder=4)
    ax.axvline(chance["uniform_macro_f1"], color=pt.STATUS["critical"], lw=1, ls="--", zorder=1)
    ax.set_yticks(yy, [lab(r.feature_set, r.version) for r in best.itertuples()])
    ax.set_xlabel("Macro F1 (95% 구간: MASTER_ID 단위 부트스트랩)")
    ax.set_xlim(0, 1.0)
    h = [Patch(fc=KIND_COLOR[k]) for k in ("diel", "thick", "ref")] + [Line2D([], [], color=pt.INK, ls=ls, lw=1.2) for ls in ("-", "--", ":")] + [Line2D([], [], color=pt.STATUS["critical"], ls="--", lw=1)]
    l = [KIND_KO[k] for k in ("diel", "thick", "ref")] + [f"NC1 계측 상태만 {nc_best['NC1']:.2f}", f"NC2 계측 정보 전체 {nc_best['NC2']:.2f}", f"NC4 두께만 {nc_best['NC4']:.2f}", f"무작위 {chance['uniform_macro_f1']:.2f}"]
    pt.top_legend(ax, "특징 집합별 최고 모델의 Macro F1과 음성 대조", ncol=2, handles=h, labels=l)
    pt.caption(fig, "세로선보다 왼쪽이면 유전율 값이 계측 상태(또는 두께)만 쓴 모델보다 낫지 않다는 뜻이다. 모델 9종 중 최고를 골랐으므로 탐색 결과다.")
    save(fig, "fig05_best_per_feature_set_vs_controls")

    # ---- 6. 엄격판 대 후보 포함판
    svc = pd.read_csv(s8 / "strict_vs_candidate.csv")
    g = svc.groupby("feature_set").agg(s=("macro_f1_strict", "mean"), c=("macro_f1_candidate", "mean"), cs=("accuracy_gradeC_strict", "mean"), cc=("accuracy_gradeC_candidate", "mean")).sort_values("s")
    fig, axes = pt.new_figure(10, 0.36 * len(g) + 1.6, ncols=2, sharey=True)
    for ax, (a, b, ttl, xl) in zip(axes, (("s", "c", "전체 1,678개", "Macro F1 (모델 9종 평균)"), ("cs", "cc", f"등급 C {int(svc.n_gradeC.iloc[0])}개만", "정확도 (모델 9종 평균)"))):
        yy = np.arange(len(g))
        ax.hlines(yy, g[a], g[b], color=pt.AXIS, lw=2, zorder=1)
        ax.scatter(g[a], yy, s=48, color=BLUE, zorder=3, label="엄격판(등급 C는 결측)")
        ax.scatter(g[b], yy, s=48, color=ORANGE, zorder=3, label="후보 포함판(후보값으로 채움)")
        ax.set_yticks(yy, g.index)
        ax.set_xlabel(xl)
        ax.set_title(ttl)
    axes[0].legend(loc="lower right", fontsize=8)
    pt.caption(fig, "같은 fold, 같은 모델에서 등급 C 시료의 V3·R3를 결측으로 둔 경우와 후보값으로 채운 경우의 비교.")
    save(fig, "fig06_strict_vs_candidate")

    # ---- 7. Nested CV 결과와 NC1 대비 차이
    n2 = nr.copy()
    n2["name"] = np.where(n2.stage == "nested_auto", n2.feature_set, n2.apply(lambda r: f"{lab(r.feature_set, r.version)} / {r.model}", axis=1))
    n2 = n2.sort_values("macro_f1")
    col = [KIND_COLOR.get(k, AQUA) for k in n2.kind]
    fig, axes = pt.new_figure(11.5, 0.3 * len(n2) + 1.8, ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    yy = np.arange(len(n2))
    ax = axes[0]
    ax.scatter(n2.macro_f1, yy, s=42, color=col, zorder=3)
    ax.hlines(yy, n2.macro_f1_ci_lo, n2.macro_f1_ci_hi, color=col, lw=2, zorder=2)
    ax.axvline(chance["uniform_macro_f1"], color=pt.STATUS["critical"], lw=1, ls="--")
    ax.set_yticks(yy, n2.name)
    ax.set_xlabel("Macro F1 (Nested CV, 반복 3회, 95% 구간)")
    ax.set_title("정밀 탐색 뒤 성능")
    ax = axes[1]
    dcol, lo, hi = "delta_macro_f1_vs_NC1_best", "delta_vs_NC1_best_ci_lo", "delta_vs_NC1_best_ci_hi"
    ok = n2[dcol].notna()
    ax.scatter(n2[dcol][ok], yy[ok], s=42, color=np.array(col)[ok.to_numpy()], zorder=3)
    ax.hlines(yy[ok], n2[lo][ok], n2[hi][ok], color=np.array(col)[ok.to_numpy()], lw=2, zorder=2)
    ax.axvline(0, color=pt.INK, lw=1.2)
    ax.set_xlabel("Macro F1 차이: 해당 모델 − NC1(계측 상태만)")
    ax.set_title("계측 상태만 쓴 모델 대비")
    fig.legend([Patch(fc=KIND_COLOR[k]) for k in ("nc", "diel", "thick", "auto")], [KIND_KO[k] for k in ("nc", "diel", "thick", "auto")], loc="outside lower center", ncol=4, fontsize=8)
    save(fig, "fig07_nested_cv_vs_nc1")

    # ---- 8. 혼동행렬
    cf = pd.read_csv(s8 / "nested_confusion.csv")
    show = [("AUTO-주경로(V3·R3 엄격)", "주 경로(V3·R3 엄격판)"), ("AUTO-유전율", "유전율 특징 중 안쪽 fold 선택"), ("AUTO-유전율+두께", "유전율 + 두께 중 선택")]
    nc1m = nr[(nr.feature_set == "NC1")].sort_values("macro_f1", ascending=False).iloc[0]
    fig, axes = pt.new_figure(13.5, 3.9, ncols=4)
    panels = [(cf[(cf.feature_set == "NC1") & (cf.model == nc1m.model)], f"NC1 계측 상태만 ({nc1m.model})", nc1m.macro_f1)]
    for fsn, t in show:
        panels.append((cf[cf.feature_set == fsn], t, nr[nr.feature_set == fsn].macro_f1.iloc[0]))
    for ax, (c_, t, f1) in zip(axes, panels):
        Zc = c_.pivot(index="true", columns="pred", values="row_share").loc[classes, classes].to_numpy()
        heat(ax, Zc, classes, classes, pt.SEQ, 0, 1, "{:.2f}", 8)
        ax.set_title(f"{t}\nMacro F1 {f1:.2f}", fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
        ax.set_xlabel("예측")
    axes[0].set_ylabel("실제")
    pt.caption(fig, "행 기준 비율(재현율). Nested CV 반복 3회 평균. 스와치 1,678개 전부.")
    save(fig, "fig08_confusion_matrices")

    # ---- 9. 소재별 F1
    pc = pd.read_csv(s8 / "nested_per_class.csv")
    sel = [("NC1", nc1m.model, "NC1 계측 상태만", GRAY), ("AUTO-주경로(V3·R3 엄격)", None, "주 경로(V3·R3)", BLUE), ("AUTO-유전율", None, "유전율 선택", AQUA), ("AUTO-유전율+두께", None, "유전율 + 두께", ORANGE)]
    fig, ax = pt.new_figure(8.6, 3.8)
    w = 0.2
    for i, (fsn, m, nm_, c_) in enumerate(sel):
        g_ = pc[(pc.feature_set == fsn) & ((pc.model == m) if m else True)].set_index("class").reindex(classes)
        ax.bar(np.arange(len(classes)) + (i - 1.5) * w, g_.f1, width=w * 0.92, color=c_, label=nm_, zorder=2)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    pt.top_legend(ax, "소재별 F1 (Nested CV)", ncol=4)
    save(fig, "fig09_per_class_f1")

    # ---- 10. fold별 변동
    fd = pd.read_csv(s8 / "nested_fold_scores.csv")
    fig, ax = pt.new_figure(8.6, 3.8)
    for i, (fsn, m, nm_, c_) in enumerate(sel):
        g_ = fd[(fd.feature_set == fsn) & ((fd.model == m) if m else True)]
        x = i + (g_.repeat.to_numpy() - 1) * 0.12 + np.linspace(-0.03, 0.03, len(g_))
        ax.scatter(x, g_.macro_f1, s=26, color=c_, alpha=0.85, zorder=3)
        ax.hlines(g_.macro_f1.mean(), i - 0.3, i + 0.3, color=pt.INK, lw=1.5, zorder=4)
        ax.text(i + 0.32, g_.macro_f1.mean(), f"{g_.macro_f1.mean():.2f} ± {g_.macro_f1.std(ddof=1):.2f}", va="center", fontsize=8)
    ax.set_xticks(range(len(sel)), [s[2] for s in sel])
    ax.set_xlim(-0.5, len(sel) - 0.2)
    ax.set_ylabel("fold별 Macro F1")
    ax.set_title("fold별 성능과 표준편차 (바깥 5-fold × 반복 3회 = 점 15개)")
    pt.caption(fig, "가로선은 평균. fold마다 시험 원단이 달라 변동이 크다(fold당 MASTER_ID 약 10개).")
    save(fig, "fig10_fold_variation")

    # ---- 11. 특징 중요도
    imp = pd.read_csv(s8 / "feature_importance.csv")
    rc = {"레벨 변형": BLUE, "혼합(mixed)": AQUA, "계측 기인(instrument)": GRAY, "두께": ORANGE, "두께 정규화": YEL}
    sets = [s for s in ("D3x", "D3x+inst", "D3x+TH") if s in set(imp.feature_set)]
    fig, axes = pt.new_figure(4.6 * len(sets), 5.6, ncols=len(sets))
    for ax, s_ in zip(np.atleast_1d(axes), sets):
        g_ = imp[(imp.feature_set == s_) & (imp.model == "HGB")].sort_values("perm_importance_mean").tail(14)
        ax.barh(range(len(g_)), g_.perm_importance_mean, xerr=g_.perm_importance_sd_folds, color=[rc[r] for r in g_.role], ecolor=pt.INK2, height=0.7, zorder=2)
        ax.set_yticks(range(len(g_)), [f.replace("f_", "") for f in g_.feature], fontsize=7.5)
        ax.axvline(0, color=pt.AXIS, lw=0.8)
        ax.set_title(f"{s_} (HistGB)", fontsize=9.5)
        ax.set_xlabel("순열 중요도 (Macro F1 감소)")
    fig.legend([Patch(fc=c) for c in rc.values()], list(rc.keys()), loc="outside lower center", ncol=5, fontsize=8)
    fig.suptitle("순열 중요도: 시험 fold에서 특징 하나를 뒤섞었을 때 Macro F1 감소 (5-fold 평균 ± SD)", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, "fig11_permutation_importance")

    # ---- 12. 두께 분리 비교
    th = pd.read_csv(s8 / "thickness_ablation.csv")
    g_ = th.groupby(["base", "with_thickness", "version"], sort=False).agg(b=("macro_f1_base", "max"), t=("macro_f1_with_thickness", "max"), n4=("macro_f1_thickness_only_NC4", "max")).reset_index()
    g_ = g_[g_.version == "strict"]
    fig, ax = pt.new_figure(8.2, 3.8)
    x = np.arange(len(g_))
    ax.bar(x - 0.2, g_.b, 0.38, color=BLUE, label="유전율 특징만", zorder=2)
    ax.bar(x + 0.2, g_.t, 0.38, color=ORANGE, label="유전율 + 두께", zorder=2)
    for xi, (b_, t_) in enumerate(zip(g_.b, g_.t)):
        ax.text(xi - 0.2, b_ + 0.01, f"{b_:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, t_ + 0.01, f"{t_:.2f}", ha="center", fontsize=8)
    ax.axhline(g_.n4.iloc[0], color=pt.INK, lw=1.2, ls=":", label=f"두께만(NC4) {g_.n4.iloc[0]:.2f}")
    ax.axhline(nc_best["NC1"], color=pt.INK, lw=1.2, label=f"계측 상태만(NC1) {nc_best['NC1']:.2f}")
    ax.set_xticks(x, [f"{a}\n→ {b}" for a, b in zip(g_.base, g_.with_thickness)], fontsize=8)
    ax.set_ylabel("Macro F1 (모델 9종 중 최고)")
    ax.set_ylim(0, 1)
    pt.top_legend(ax, "두께를 더했을 때: 유전율 특징만 / 유전율 + 두께 / 두께만", ncol=4)
    pt.caption(fig, "두께는 MASTER_ID 대표값이라 같은 원단의 시료는 값이 같다. 두께의 기여는 유전율의 기여로 세지 않는다.")
    save(fig, "fig12_thickness_ablation")

    # ---- 13. 활용률
    ut = pd.read_csv(s8 / "utilization.csv")
    u = ut[ut.kind.isin(["diel"])].copy()
    u["name"] = [lab(a, b) for a, b in zip(u.feature_set, u.version)]
    u = u.sort_values("pct_with_feature_fold_fit_test")
    fig, axes = pt.new_figure(10.5, 0.3 * len(u) + 1.6, ncols=2, sharey=True)
    yy = np.arange(len(u))
    axes[0].barh(yy, u.pct_with_feature_full_fit, color=pt.AXIS, height=0.7, label="전체 시료로 맞췄을 때", zorder=1)
    axes[0].barh(yy, u.pct_with_feature_fold_fit_test, color=BLUE, height=0.42, label="훈련 fold로만 맞췄을 때(시험 시료 기준)", zorder=2)
    for y_, v in zip(yy, u.pct_with_feature_fold_fit_test):
        axes[0].text(v + 1, y_, f"{v:.0f}%", va="center", fontsize=7.5)
    axes[0].set_yticks(yy, u.name)
    axes[0].set_xlim(0, 118)
    axes[0].set_xlabel("특징값이 있는 스와치 비율 (%)")
    axes[0].set_title("특징값 활용률")
    axes[0].legend(loc="lower right", fontsize=7.5)
    axes[1].scatter(u.accuracy_with_feature, yy, s=44, color=BLUE, label="특징값 있는 시료", zorder=3)
    axes[1].scatter(u.accuracy_without_feature, yy, s=44, color=MAG, marker="D", label="특징값 없는 시료(대치·결측으로 예측)", zorder=3)
    axes[1].set_xlabel("정확도 (최고 모델, 반복 0)")
    axes[1].set_title("특징값 유무별 정확도")
    axes[1].legend(loc="lower right", fontsize=7.5)
    pt.caption(fig, "모든 특징 집합에서 평가 대상은 스와치 1,678개 전부다. 특징값이 없는 시료도 지우지 않고 예측에 포함했다.")
    save(fig, "fig13_utilization")

    # ---- 14. NC5 순열 분포
    n5 = pd.read_csv(s7 / "nc5_permutation.csv")
    nd = pd.read_parquet(s7 / "nc5_null_distribution.parquet")
    fsl = cm["nc5"]["feature_sets"]
    fig, axes = pt.new_figure(10.5, 4.2, ncols=2, sharey=True)
    for ax, m in zip(axes, cm["nc5"]["models"]):
        for i, fs_ in enumerate(fsl):
            v = nd[(nd.feature_set == fs_) & (nd.model == m)].macro_f1.to_numpy()
            vp = ax.violinplot(v, positions=[i], widths=0.8, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor(GRAY); b.set_alpha(0.55)
            o = n5[(n5.feature_set == fs_) & (n5.model == m) & (n5.metric == "macro_f1")].iloc[0]
            ax.scatter(i, o.observed, s=46, color=BLUE, zorder=3)
            ax.text(i, max(o.observed, v.max()) + 0.012, f"p={o.perm_p:.3f}", ha="center", fontsize=7.5)
        ax.set_xticks(range(len(fsl)), fsl, fontsize=8)
        ax.set_title(M.MODEL_KO[m])
    axes[0].set_ylabel("Macro F1 (반복 0의 5-fold)")
    fig.legend([Line2D([], [], marker="o", ls="", color=BLUE), Patch(fc=GRAY, alpha=0.55)], ["관측값(실제 라벨)", "같은 구간·상태 안에서 원단 라벨을 뒤섞은 1,000회"], loc="outside lower center", ncol=2, fontsize=8)
    fig.suptitle("NC5: 상태 안 소재 신호가 없을 때의 성능 분포와 관측값", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, "fig14_nc5_permutation")

    # ---- 15. 식별 가능한 부분집합 · 상태 이동
    idn = pd.read_csv(s7 / "identifiable_subsets.csv")
    sh = pd.read_csv(s7 / "state_shift_test.csv")
    fig, axes = pt.new_figure(12, max(3.6, 0.32 * max(len(idn) // 2, 4) + 1.6), ncols=2, gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    if len(idn):
        g_ = idn[idn.features == "V0-seg"].reset_index(drop=True)
        yy = np.arange(len(g_))
        c_ = [BLUE if p else GRAY for p in g_.passes_E1]
        ax.hlines(yy, g_.auc_master_lo, g_.auc_master_hi, color=c_, lw=2)
        ax.scatter(g_.auc_master, yy, s=44, color=c_, zorder=3)
        ax.axvline(0.5, color=pt.INK, lw=1)
        ax.set_yticks(yy, [f"{r.stratum}: {r.class_a} 대 {r.class_b}\n(원단 {r.masters_a} 대 {r.masters_b}, p={r.perm_p:.3f})" for r in g_.itertuples()], fontsize=7.5)
        ax.set_xlim(0, 1)
    ax.set_xlabel("원단 단위 AUC (원단 하나씩 빼고 학습, 95% 구간)")
    ax.set_title("같은 구간·상태 안의 소재 쌍 구분 (원시 주 레벨)")
    ax = axes[1]
    if len(sh):
        g_ = sh[sh.model == "HGB"].copy()
        g_["case"] = g_["class"] + " @ " + g_.target_stratum + g_.target_level_pF.map(lambda v: f" ({v:.0f} pF)")
        p_ = g_.pivot(index="case", columns="feature_set", values="recall_true_class")
        colsx = [c for c in ("NC1", "V0-seg", "V1", "V3", "R3", "D3", "Z3", "D4") if c in p_.columns]
        heat(ax, p_[colsx].to_numpy(float), colsx, p_.index, pt.SEQ, 0, 1, "{:.2f}", 7)
        ax.tick_params(axis="y", labelsize=7)
    ax.set_title("상태 이동 시험: 그 상태의 원단을 모두 빼고 학습했을 때\n같은 소재로 분류된 비율 (HistGB)", fontsize=9.5)
    pt.caption(fig, "왼쪽: 파랑은 순열 p<0.05이고 구간이 0.5를 벗어난 쌍. 오른쪽: 한 소재가 여러 상태에 있을 때, 다른 상태에서 배운 것이 옮겨지는지.")
    save(fig, "fig15_identifiable_subsets_state_shift")

    # ---- 16. 융합 준비도
    fr_ = pd.read_csv(s8 / "fusion_readiness.csv")
    fr_ = fr_.sort_values("log_loss_gain_vs_prior")
    fig, axes = pt.new_figure(12, 0.3 * len(fr_) + 1.6, ncols=2, sharey=True)
    yy = np.arange(len(fr_))
    c_ = [GRAY if "NC" in n else (AQUA if n.startswith("AUTO") else (ORANGE if ("TH" in n or n.startswith("D5")) else BLUE)) for n in fr_.candidate]
    axes[0].barh(yy, fr_.log_loss_gain_vs_prior, color=c_, height=0.7, zorder=2)
    axes[0].axvline(0, color=pt.INK, lw=1)
    axes[0].set_yticks(yy, fr_.candidate, fontsize=7.5)
    axes[0].set_xlabel("로그 손실 개선 (소재 비율만 쓴 예측 대비, 클수록 좋음)")
    axes[0].set_title("fold 밖 예측 확률의 정보량")
    for g, c2, mk in (("A", BLUE, "o"), ("B", AQUA, "s"), ("C", MAG, "D")):
        axes[1].scatter(fr_[f"accuracy_grade_{g}"], yy, s=36, color=c2, marker=mk, label=f"등급 {g}", zorder=3)
    axes[1].set_xlabel("정확도")
    axes[1].set_title("커버리지 등급별 정확도")
    axes[1].legend(loc="lower right", fontsize=8)
    pt.caption(fig, "왼쪽이 0보다 작으면 그 확률을 그대로 융합에 넣을 때 소재 비율만 쓴 것보다 나쁘다(보정 또는 낮은 가중치 필요).")
    save(fig, "fig16_fusion_readiness")
    print(f"[S8b] 그림 {len(list(FIG.glob('*.png')))}개(PNG 300 DPI + SVG) → {FIG}")


if __name__ == "__main__":
    main()
