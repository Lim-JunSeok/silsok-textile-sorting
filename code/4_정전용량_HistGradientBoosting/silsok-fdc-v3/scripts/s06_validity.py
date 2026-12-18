"""S6 — 라벨 없는 타당성 평가 (T1–T7, 감도 식별, 특징 분류, 경로 판정). 라벨을 쓰지 않는다."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy import stats  # noqa: E402

from silsok_fdc import features as F, io, validity as T, variants as V  # noqa: E402
from silsok_fdc.baselines import sigma0  # noqa: E402
from silsok_fdc.io import robust_sd  # noqa: E402

STAGE = "s06_validity"
CROSS = ["cross_state_same_epoch"]
XEP = ["cross_epoch_similar_level", "cross_epoch_diff_level"]


def load_all():
    rf = pd.read_parquet(io.out_dir("s01_run_features") / "run_features.parquet")
    es = pd.read_parquet(io.out_dir("s02_epochs_states") / "epoch_state.parquet")
    runs = es.merge(rf[["run_id"] + [c for c in rf.columns if c not in es.columns]], on="run_id", how="left")
    s3, s4 = io.out_dir("s03_baselines"), io.out_dir("s04_variants")
    return dict(
        runs=runs, rv=pd.read_parquet(s4 / "run_variants.parquet"), pv=pd.read_parquet(s4 / "pair_variant_diffs.parquet"),
        ref=pd.read_csv(s3 / "baseline_reference.csv"), loo=pd.read_csv(s3 / "baseline_loo_residuals.csv"),
        offsets=pd.read_csv(s3 / "pair_offsets.csv"), within=pd.read_parquet(s3 / "within_run_pairs.parquet"),
        states=pd.read_csv(io.out_dir("s02_epochs_states") / "states.csv"),
        strict=pd.read_parquet(io.out_dir("s05_sample_table") / "sample_features_strict.parquet"))


def ref_unit_diff(pv, unit):
    """T2 기준 차이(같은 단위의 원시 재현성)."""
    if unit == "pF":
        return pv["d_V0-seg"]
    if unit in ("비", "로그비"):
        return pv["d_V0-seg"] / ((pv.level_a + pv.level_b) / 2.0)
    return pv["d_Z3"]


def eval_variant(v, unit, D, cfg, seed):
    """변형 하나의 T2·T3·T6 지표."""
    rng = np.random.default_rng(seed)
    nb = cfg["validity"]["bootstrap"]
    pv, a2 = D["pv"], D["a2"]
    kcol = "pair_kind_cand" if v.endswith("+cand") else "pair_kind"
    stable_only = not v.endswith("+cand")
    rows = []
    sws, n_sws = T.within_state_spread(a2, v) if v in a2 else (np.nan, 0)
    sep = T.state_separation(a2, v) if v in a2 else {}
    # T2
    ss = T.pair_stats(pv, v, ["same_state"], kcol, stable_only)
    s2 = T.summarize_abs(ss[f"d_{v}"])
    refd = ref_unit_diff(ss, unit)
    both = ss[refd.notna().to_numpy()]
    rref = T.summarize_abs(ref_unit_diff(both, unit))
    ratio = s2["absmed"] / rref["absmed"] if rref["n"] and rref["absmed"] > 0 else np.nan
    lo, hi = T.cluster_boot(
        both.assign(_r=ref_unit_diff(both, unit).abs(), _v=both[f"d_{v}"].abs()), "task_id",
        lambda d: np.median(d._v) / np.median(d._r) if np.median(d._r) > 0 else np.nan, nb, rng) if len(both) >= 5 else (np.nan, np.nan)
    sig = s2["sigma"]
    # ICC (상태 중심화). 후보 결합 변형은 후보 상태로 묶는다.
    rvv = D["rv"]
    scol = "state_candidate" if v.endswith("+cand") else "state_id"
    m = rvv[rvv[scol].notna() & rvv[v].notna()] if v in rvv else rvv.iloc[:0]
    if stable_only:
        m = m[m.run_stable == 1]
    icc, k, n = T.icc1(m[v] - m.groupby(scol)[v].transform("median"), m.task_id.astype(str) + "|" + m[scol].astype(str)) if len(m) else (np.nan, 0, 0)
    t2max = cfg["validity"]["t2_ratio_max"]
    rows.append(dict(variant=v, unit=unit, test="T2", scope="같은 시료·같은 상태 쌍(풀)", n=s2["n"], value=s2["absmed"],
                     p90=s2["p90"], reference_value=rref["absmed"], ratio=ratio, ci_lo=lo, ci_hi=hi,
                     criterion=f"|차| 중앙값이 같은 단위 원시 기준의 {t2max}배 이하",
                     passed=(bool(ratio <= t2max) if np.isfinite(ratio) else None),
                     note=f"sigma_repeat={sig:.4g} {unit}; ICC={icc:.3f} (묶음 {k}, run {n})"))
    # T3 (같은 구간 교차 상태) 와 구간 간 쌍
    f3 = cfg["validity"]["t3_factor"]
    for scope, kinds in (("같은 구간·다른 상태 쌍", CROSS), ("다른 구간·비슷한 레벨 쌍", XEP[:1]), ("다른 구간·다른 레벨 쌍", XEP[1:])):
        cs = T.pair_stats(pv, v, kinds, kcol, stable_only)
        s3_ = T.summarize_abs(cs[f"d_{v}"])
        lo3, hi3 = T.cluster_boot(cs.assign(_v=cs[f"d_{v}"].abs()), "task_id", lambda d: np.median(d._v), nb, rng) if len(cs) >= 5 else (np.nan, np.nan)
        thr = f3 * sig if np.isfinite(sig) else np.nan
        rows.append(dict(variant=v, unit=unit, test="T3", scope=scope, n=s3_["n"], value=s3_["absmed"], p90=s3_["p90"],
                         reference_value=thr, ratio=(s3_["absmed"] / sig if np.isfinite(sig) and sig > 0 and s3_["n"] else np.nan),
                         ci_lo=lo3, ci_hi=hi3, criterion=f"|차| 중앙값 ≤ {f3} × sigma_repeat(같은 단위)",
                         passed=(bool(s3_["absmed"] <= thr) if s3_["n"] >= 5 and np.isfinite(thr) else None),
                         note="ratio 열 = |차| 중앙값 ÷ sigma_repeat"
                              + ("" if s3_["n"] >= 5 else "; 쌍 5개 미만: 판정 보류")
                              + (f"; 95% 구간 상한 {hi3:.4g}이 기준 {thr:.4g}을 넘음(경계 통과)"
                                 if s3_["n"] >= 5 and np.isfinite(hi3) and s3_["absmed"] <= thr < hi3 else "")))
    # T6: MASTER_ID 간 SD ÷ sigma_repeat (상태별)
    t6 = []
    if v in a2:
        d = a2[a2.state_id.notna() & (a2.run_stable == 1) & a2[v].notna()]
        for sid, g in d.groupby("state_id"):
            mm = g.groupby("master_id")[v].agg(["median", "size"])
            mm = mm[mm["size"] >= cfg["validity"]["t4_min_per_state"]]
            if len(mm) >= 3:
                gg = g[g.master_id.isin(mm.index)]
                wsd = robust_sd(gg[v] - gg.master_id.map(mm["median"]))
                t6.append(dict(variant=v, state_id=sid, n_masters=len(mm), n_samples=len(gg),
                               between_master_sd=float(mm["median"].std(ddof=1)), within_master_sd=wsd,
                               sigma_repeat=sig, snr=float(mm["median"].std(ddof=1) / sig) if np.isfinite(sig) and sig > 0 else np.nan))
    t6 = pd.DataFrame(t6)
    rows.append(dict(variant=v, unit=unit, test="T6", scope=f"상태 {len(t6)}곳(원단 3개 이상)의 중앙값", n=len(t6),
                     value=float(t6.snr.median()) if len(t6) else np.nan, p90=np.nan,
                     reference_value=float(t6.between_master_sd.median()) if len(t6) else np.nan, ratio=np.nan,
                     ci_lo=float(t6.snr.min()) if len(t6) else np.nan, ci_hi=float(t6.snr.max()) if len(t6) else np.nan,
                     criterion="보고만 함 (MASTER_ID 간 SD ÷ sigma_repeat)", passed=None,
                     note="reference_value = MASTER_ID 간 SD 중앙값, ci = 상태별 최소·최대"))
    summ = dict(variant=v, unit=unit, S_ws=sws, n_S_ws=n_sws, sigma_repeat=sig, icc=icc,
                state_sep_index=sep.get("index", np.nan), state_medians_sd=sep.get("between_sd", np.nan),
                state_medians_range=sep.get("range_of_medians", np.nan), n_states=sep.get("n_states", 0))
    return rows, t6, summ


def rep_rows_lookup(rows, variant, test, scope):
    for r in rows:
        if r["variant"] == variant and r["test"] == test and r["scope"] == scope:
            return r
    return {}


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    out = io.out_dir(STAGE)
    io.write_run_meta(STAGE, cfg)
    vc = cfg["validity"]
    nb = vc["bootstrap"]
    seed = cfg["runtime"]["seed"]
    rng = np.random.default_rng(seed)
    D = load_all()
    runs, rv, pv, ref, loo, offsets, within, states, strict = (D[k] for k in
        ("runs", "rv", "pv", "ref", "loo", "offsets", "within", "states", "strict"))
    units = V.variant_units()

    # 후보 결합 변형(엄격 값이 없으면 후보값): 후보 포함판의 재현성 평가용
    rv["V3+cand"] = rv["V3"].fillna(rv["V3-cand"])
    rv["R3+cand"] = rv["R3"].fillna(rv["R3-cand"])
    idx = rv.set_index("run_id")
    for v in ("V3+cand", "R3+cand"):
        pv[f"d_{v}"] = idx[v].reindex(pv.run_b).to_numpy() - idx[v].reindex(pv.run_a).to_numpy()
    units.update({"V3+cand": "pF", "R3+cand": "비"})
    a2 = rv[rv.is_a2_run].copy()
    D.update(rv=rv, pv=pv, a2=a2)
    eval_ids = [v for v in V.VARIANT_IDS if v not in ("V3-cand", "R3-cand")] + ["V3+cand", "R3+cand"]

    res = Parallel(n_jobs=cfg["runtime"]["n_jobs"])(
        delayed(eval_variant)(v, units[v], D, cfg, seed + i) for i, v in enumerate(eval_ids))
    rows = [r for x in res for r in x[0]]
    t6_all = pd.concat([x[1] for x in res], ignore_index=True)
    summ = pd.DataFrame([x[2] for x in res]).set_index("variant")
    sig_rep = summ.sigma_repeat.to_dict()

    # ── T1: 기준값별 빈판 잔차 vs sigma_repeat
    anc = rv[rv.is_anchor_state.astype(bool)]
    band = ref.set_index("state_id").level_band
    ss_all = pv[(pv.pair_kind == "same_state") & (pv.both_stable == 1)]
    sigV = sig_rep["V0-seg"]
    # 상대 단위 재현성: pF와 같은 쌍 집합에서 원시 상대 차이(|차| ÷ 평균 레벨)로 구한다
    sigR = T.summarize_abs(ref_unit_diff(ss_all, "비"))["sigma"]
    t1_src = {
        "B3": (loo.res_B3, loo.res_B3 / loo.B3_loo, "빈판 교차검증(자신 제외 구간·상태 중앙값)"),
        "B4": (loo.res_B4, loo.res_B4 / loo.B4_loo, "빈판 교차검증(자신 제외 시간 국소 최대 3개)"),
        "B1(직전 Baseline 하나)": (loo.res_prev_single, loo.res_prev_single / (loo.level - loo.res_prev_single),
                                   "같은 앵커의 연속한 Baseline 간 차이"),
        "B1(기록값−B3)": (anc.B1 - anc.B3, (anc.B1 - anc.B3) / anc.B3,
                          "시료 run에 실제 연결된 Baseline 평균과 B3의 차(run 가중). 상태가 다른 Baseline 연결 포함"),
        "B2(연결 Baseline−B3)": (anc.B2 - anc.B3, (anc.B2 - anc.B3) / anc.B3, "B2가 정의된 run만"),
    }
    t1_rows = []
    for name, (res_pf, res_rel, how) in t1_src.items():
        s_pf, s_rel = sigma0(res_pf), sigma0(res_rel)
        a = np.abs(res_pf.dropna())
        t1_rows.append(dict(baseline=name, n=int(res_pf.notna().sum()), sigma_baseline_pF=s_pf, sigma_repeat_pF=sigV,
                            ratio_pF=s_pf / sigV, passed_pF=bool(s_pf <= sigV),
                            sigma_baseline_rel=s_rel, sigma_repeat_rel=sigR, ratio_rel=s_rel / sigR,
                            passed_rel=bool(s_rel <= sigR), p90_abs_pF=float(a.quantile(0.9)), max_abs_pF=float(a.max()),
                            share_gt_1pF=float((a > 1).mean()), method=how))
    t1 = pd.DataFrame(t1_rows)
    # 레벨대별 (B3, B4)
    lb = loo.assign(level_band=loo.state_id.map(band))
    t1_band = lb.groupby("level_band").agg(n=("res_B3", lambda s: int(s.notna().sum())), sigma_B3=("res_B3", sigma0),
                                           sigma_B4=("res_B4", sigma0), sigma_prev_single=("res_prev_single", sigma0)).reset_index()
    um = json.loads((io.out_dir("s05_sample_table") / "uncertainty_meta.json").read_text(encoding="utf-8"))
    t1_band["sigma_repeat_pF"] = t1_band.level_band.map({b: um["sigma_repeat_V0seg_pF"][b] for b in ("low", "mid", "high")})
    t1_band["B3_passed"] = t1_band.sigma_B3 <= t1_band.sigma_repeat_pF
    t1_band["B4_passed"] = t1_band.sigma_B4 <= t1_band.sigma_repeat_pF
    io.write_csv(t1, out / "t1_baseline_residuals.csv")
    io.write_csv(t1_band, out / "t1_by_level_band.csv")
    base_of = {"V1": "B1(기록값−B3)", "R1": "B1(기록값−B3)", "V2": "B2(연결 Baseline−B3)", "V3": "B3", "V3-trim": "B3",
               "R3": "B3", "R3-log": "B3", "V3-loc": "B4", "R3-loc": "B4"}
    t1i = t1.set_index("baseline")
    for v in eval_ids:
        b = base_of.get(v)
        if b is None:
            rows.append(dict(variant=v, unit=units[v], test="T1", scope="해당 없음", n=0, value=np.nan, p90=np.nan,
                             reference_value=np.nan, ratio=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                             criterion="Baseline 차감 없음" if v.startswith(("V0", "M", "Z")) else "쌍 오프셋·후보(별도 검증)",
                             passed=None, note=""))
            continue
        rel = units[v] != "pF"
        r = t1i.loc[b]
        rows.append(dict(variant=v, unit=units[v], test="T1", scope=b, n=int(r.n),
                         value=r.sigma_baseline_rel if rel else r.sigma_baseline_pF, p90=np.nan,
                         reference_value=r.sigma_repeat_rel if rel else r.sigma_repeat_pF,
                         ratio=r.ratio_rel if rel else r.ratio_pF, ci_lo=np.nan, ci_hi=np.nan,
                         criterion="sigma_baseline ≤ sigma_repeat (같은 단위)",
                         passed=bool(r.passed_rel if rel else r.passed_pF), note=r.method))

    # T1 보조: Baseline 차감이 상태 안 산포를 키우는가 (라벨 없음, MASTER_ID는 진단 묶음)
    infl = []
    d = a2[a2.is_anchor_state.astype(bool)]
    big = d.groupby("state_id").size()
    for sid in big[big >= 30].index:
        g = d[d.state_id == sid]
        rec = dict(state_id=sid, n=len(g), n_masters=g.master_id.nunique(), n_baseline_blocks=g.baseline_id.nunique())
        for v in ("V0-seg", "V1", "V2", "V3", "V3-loc"):
            x = g[v].dropna()
            rec[f"sd_{v}"] = robust_sd(x - x.median())
            mm = g.groupby("master_id")[v].median().dropna()
            rec[f"master_sd_{v}"] = float(mm.std(ddof=1)) if len(mm) >= 3 else np.nan
        mb = g.groupby("master_id").agg(v1=("V1", "median"), b1=("B1", "median"), v0=("V0-seg", "median"))
        rec["corr_master_V1_vs_B1"] = float(mb.v1.corr(mb.b1)) if len(mb) >= 5 else np.nan
        rec["corr_master_V0seg_vs_B1"] = float(mb.v0.corr(mb.b1)) if len(mb) >= 5 else np.nan
        rec["corr_run_V1_vs_B1"] = float(g["V1"].corr(g.B1))
        infl.append(rec)
    infl = pd.DataFrame(infl)
    io.write_csv(infl, out / "t1_variance_inflation_by_state.csv")
    for v in ("V1", "V2", "V3", "V3-loc"):
        r_m = (infl[f"master_sd_{v}"] / infl["master_sd_V0-seg"]).dropna()
        r_s = (infl[f"sd_{v}"] / infl["sd_V0-seg"]).dropna()
        rows.append(dict(variant=v, unit="pF", test="T1b(보조)", scope=f"시료 30개 이상 앵커 상태 {len(r_m)}곳", n=len(r_m),
                         value=float(r_m.median()) if len(r_m) else np.nan, p90=float(r_m.max()) if len(r_m) else np.nan,
                         reference_value=float(r_s.median()) if len(r_s) else np.nan, ratio=np.nan,
                         ci_lo=float(r_m.min()) if len(r_m) else np.nan, ci_hi=float(r_m.max()) if len(r_m) else np.nan,
                         criterion="보고만 함: 상태 안 MASTER_ID 간 SD가 원시 레벨(V0-seg)의 몇 배인가",
                         passed=None,
                         note="value = MASTER 간 SD 배율의 상태 중앙값, ci = 최소·최대, reference_value = 시료 간 로버스트 SD 배율. "
                              "1보다 크면 Baseline 차감이 원단별 오프셋을 더한다"))

    # ── T3 상태 조합별 (비교 가능 여부)
    comb_rows = []
    cs = pv[(pv.pair_kind == "cross_state_same_epoch") & (pv.both_stable == 1)].copy()
    cs["combo"] = [" ↔ ".join(sorted([a, b])) for a, b in zip(cs.state_a, cs.state_b)]
    for combo, g in cs.groupby("combo"):
        for v in ("V0-seg", "V1", "V3", "V3-loc", "R3", "R3-loc", "R3-log", "V5-pair", "R5-pair"):
            x = g[f"d_{v}"].dropna()
            if len(x) == 0:
                continue
            thr = vc["t3_factor"] * sig_rep[v]
            comb_rows.append(dict(state_combo=combo, variant=v, unit=units[v], n_pairs=len(x),
                                  n_tasks=g.loc[x.index].task_id.nunique(), n_masters=g.loc[x.index].master_id.nunique(),
                                  abs_median=float(x.abs().median()), signed_median=float(x.median()), sd=robust_sd(x),
                                  threshold=thr, comparable=(bool(x.abs().median() <= thr) if len(x) >= 5 else None)))
    comb = pd.DataFrame(comb_rows)
    io.write_csv(comb, out / "state_pair_comparability.csv")

    # ── T4: 같은 MASTER_ID가 한 구간에서 두 상태로 측정된 경우
    t4_rows = []
    st = rv[(rv.run_stable == 1) & rv.state_id.notna()].sort_values("started_at")
    st1 = st.groupby(["task_id", "state_id"]).first().reset_index()
    nmin = vc["t4_min_per_state"]
    for (mid, ep), g in st1.groupby(["master_id", "hw_epoch"]):
        cnt = g.groupby("state_id").size()
        ok = cnt[cnt >= nmin].index.tolist()
        for i in range(len(ok)):
            for j in range(i + 1, len(ok)):
                ga, gb = g[g.state_id == ok[i]], g[g.state_id == ok[j]]
                for v in ("V0-seg", "V1", "V3", "V3-loc", "R3", "R3-loc", "R3-log", "M3", "MR3", "Z3", "V5-pair", "R5-pair"):
                    xa, xb = ga[v].dropna(), gb[v].dropna()
                    if len(xa) < nmin or len(xb) < nmin:
                        continue
                    diff = float(xb.median() - xa.median())
                    bs = [np.median(rng.choice(xb.to_numpy(), len(xb))) - np.median(rng.choice(xa.to_numpy(), len(xa))) for _ in range(nb)]
                    thr = vc["t3_factor"] * sig_rep[v]
                    t4_rows.append(dict(master_id=mid, hw_epoch=ep, state_a=ok[i], state_b=ok[j], variant=v, unit=units[v],
                                        n_a=len(xa), n_b=len(xb), n_tasks_in_both=len(set(ga.task_id) & set(gb.task_id)),
                                        median_diff=diff, ci_lo=float(np.quantile(bs, .025)), ci_hi=float(np.quantile(bs, .975)),
                                        threshold=thr, std_diff=abs(diff) / sig_rep[v] if sig_rep[v] > 0 else np.nan,
                                        passed=bool(abs(diff) <= thr)))
    t4 = pd.DataFrame(t4_rows)
    io.write_csv(t4, out / "t4_cases.csv")
    for v in eval_ids:
        g = t4[t4.variant == v] if len(t4) else t4
        rows.append(dict(variant=v, unit=units[v], test="T4", scope=f"MASTER_ID×구간 {len(g)}건(상태별 {nmin}개 이상)", n=len(g),
                         value=float(g.median_diff.abs().median()) if len(g) else np.nan, p90=np.nan,
                         reference_value=vc["t3_factor"] * sig_rep.get(v, np.nan), ratio=float(g.std_diff.median()) if len(g) else np.nan,
                         ci_lo=np.nan, ci_hi=np.nan, criterion=f"|상태 전후 중앙값 차| ≤ {vc['t3_factor']} × sigma_repeat",
                         passed=(bool(g.passed.mean() >= 0.5) if len(g) else None),
                         note=(f"통과 {int(g.passed.sum())}/{len(g)}건" if len(g) else "해당 사례 없음: 판정 보류")))

    # ── T5: 빈판 대비 효과 (같은 앵커 상태의 시료 값 대 빈판 값)
    blank = runs[(runs.run_kind == "BASELINE") & (runs.state_method == "anchor_member")].merge(
        loo[["baseline_id", "res_B3", "B3_loo", "res_B4", "B4_loo", "res_prev_single"]], left_on="run_id", right_on="baseline_id", how="left")
    prev = blank.main_median - blank.res_prev_single
    blank_val = {
        "V0-mean": blank.mean_raw, "V0-med": blank.median_raw, "V0-trim10": blank.trim10, "V0-trim20": blank.trim20,
        "V0-seg": blank.main_median, "M3": blank.main_median, "MR3": blank.main_median, "Z3": blank.main_median,
        "V3": blank.res_B3, "V3-trim": blank.main_trim10 - blank.B3_loo, "R3": blank.res_B3 / blank.B3_loo,
        "R3-log": np.log(blank.main_median / blank.B3_loo), "V3-loc": blank.res_B4, "R3-loc": blank.res_B4 / blank.B4_loo,
        "V1": blank.res_prev_single, "R1": blank.res_prev_single / prev, "V2": blank.res_prev_single,
        "V5-pair": blank.res_B3, "R5-pair": blank.res_B3 / blank.B3_loo,
        "V3+cand": blank.res_B3, "R3+cand": blank.res_B3 / blank.B3_loo}
    samp_col = {"M3": "V0-seg", "MR3": "V0-seg", "Z3": "V0-seg"}
    sm = rv[(rv.run_stable == 1) & rv.is_anchor_state.astype(bool)]
    fr_cfg = vc["feature_roles"]
    t5_rows = []
    for v in eval_ids:
        col = samp_col.get(v, v)
        parts, w, dl, md = [], [], [], []
        for sid, g in sm.groupby("state_id"):
            bv = blank_val[v][(blank.state_id == sid).to_numpy()].dropna().to_numpy()
            sv = g[col].dropna().to_numpy()
            if len(sv) >= fr_cfg["min_samples_per_group"] and len(bv) >= fr_cfg["min_baselines_per_group"]:
                parts.append((sv, bv)); w.append(min(len(sv), 10 * len(bv)))
                dl.append(T.cliffs_delta(sv, bv)); md.append(np.median(sv) - np.median(bv))
        if parts:
            w_ = np.array(w, float)
            est = float(np.average(dl, weights=w_))
            bd = [np.average([T.cliffs_delta(rng.choice(a, a.size), rng.choice(c, c.size)) for a, c in parts], weights=w_) for _ in range(500)]
            lo, hi = float(np.quantile(bd, .025)), float(np.quantile(bd, .975))
            t5_rows.append(dict(variant=v, n_states=len(parts), n_samples=int(sum(len(a) for a, _ in parts)),
                                n_blanks=int(sum(len(c) for _, c in parts)), cliffs_delta=est, ci_lo=lo, ci_hi=hi,
                                median_shift=float(np.average(md, weights=w_)), shift_min=float(np.min(md)), shift_max=float(np.max(md)),
                                per_state_delta="; ".join(f"{d_:.2f}" for d_ in dl)))
            rows.append(dict(variant=v, unit=units[v], test="T5", scope=f"앵커 상태 {len(parts)}곳", n=int(sum(len(a) for a, _ in parts)),
                             value=est, p90=np.nan, reference_value=float(np.average(md, weights=w_)), ratio=np.nan, ci_lo=lo, ci_hi=hi,
                             criterion="Cliff's delta의 95% 구간이 0을 벗어남", passed=bool(lo > 0 or hi < 0),
                             note="reference_value = 시료 중앙값 − 빈판 중앙값(상태 가중 평균, 변형 단위)"
                                  + ("; V0-seg와 같은 검정(상태 안 순위는 같다)" if v in samp_col else "")))
    t5 = pd.DataFrame(t5_rows)
    io.write_csv(t5, out / "t5_blank_effect.csv")

    # ── T7: 가산 대 상대 (표준화한 교차 상태 차이 비교)
    t7_rows = []
    for va, vr, tag in (("V3", "R3", "B3"), ("V3-loc", "R3-loc", "B4")):
        c2 = cs[cs[f"d_{va}"].notna() & cs[f"d_{vr}"].notna()].copy()
        if len(c2) >= 5:
            c2["za"] = c2[f"d_{va}"].abs() / sig_rep[va]
            c2["zr"] = c2[f"d_{vr}"].abs() / sig_rep[vr]
            lo, hi = T.cluster_boot(c2, "task_id", lambda d_: np.median(d_.za) - np.median(d_.zr), nb, rng)
            dif = float(c2.za.median() - c2.zr.median())
            verdict = "구분 불가" if not (np.isfinite(lo) and (lo > 0 or hi < 0)) else ("상대(R)가 더 일치" if dif > 0 else "가산(V)이 더 일치")
            t7_rows.append(dict(basis=f"T3 쌍 ({tag})", n=len(c2), n_tasks=c2.task_id.nunique(), n_masters=c2.master_id.nunique(),
                                additive_std=float(c2.za.median()), relative_std=float(c2.zr.median()), diff=dif, ci_lo=lo, ci_hi=hi, verdict=verdict))
        if len(t4):
            ta, tr = t4[t4.variant == va].set_index(["master_id", "hw_epoch", "state_a", "state_b"]), t4[t4.variant == vr].set_index(["master_id", "hw_epoch", "state_a", "state_b"])
            j = ta[["std_diff"]].rename(columns={"std_diff": "std_diff_a"}).join(tr[["std_diff"]].rename(columns={"std_diff": "std_diff_r"}), how="inner")
            if len(j):
                t7_rows.append(dict(basis=f"T4 사례 ({tag})", n=len(j), n_tasks=np.nan, n_masters=j.index.get_level_values(0).nunique(),
                                    additive_std=float(j.std_diff_a.median()), relative_std=float(j.std_diff_r.median()),
                                    diff=float(j.std_diff_a.median() - j.std_diff_r.median()), ci_lo=np.nan, ci_hi=np.nan,
                                    verdict="사례 수가 적어 구간 미산출" if len(j) < 5 else ""))
    t7 = pd.DataFrame(t7_rows)
    io.write_csv(t7, out / "t7_additive_vs_relative.csv")
    main_t7 = t7[t7.basis == "T3 쌍 (B3)"].verdict.iloc[0] if len(t7) and (t7.basis == "T3 쌍 (B3)").any() else "판정 불가(쌍 부족)"
    for v in ("V3", "R3"):
        r0 = t7[t7.basis == "T3 쌍 (B3)"]
        rows.append(dict(variant=v, unit=units[v], test="T7", scope="같은 구간·다른 상태 쌍", n=int(r0.n.iloc[0]) if len(r0) else 0,
                         value=float(r0.additive_std.iloc[0] if v == "V3" else r0.relative_std.iloc[0]) if len(r0) else np.nan, p90=np.nan,
                         reference_value=float(r0.relative_std.iloc[0] if v == "V3" else r0.additive_std.iloc[0]) if len(r0) else np.nan,
                         ratio=np.nan, ci_lo=float(r0.ci_lo.iloc[0]) if len(r0) else np.nan, ci_hi=float(r0.ci_hi.iloc[0]) if len(r0) else np.nan,
                         criterion="표준화 |차|(÷ sigma_repeat)가 더 작은 쪽. 차이의 95% 구간이 0을 포함하면 구분 불가",
                         passed=None, note=f"판정: {main_t7}. ci = (가산 − 상대) 차이의 구간"))

    # ── 감도 식별: 상태 조합별 세 추정
    b3 = ref.set_index("state_id")
    gain_rows = []
    wm = within[(within.run_kind == "MAIN") & within.state_main.notna() & within.state_other.notna()]
    combos = sorted(set(zip(offsets[offsets.scope == "same_epoch"].state_s, offsets[offsets.scope == "same_epoch"].state_r)))
    a2s = a2[(a2.run_stable == 1) & a2.state_id.notna()]
    for s, r in combos:
        rec = dict(state_s=s, state_r=r)
        # (1) Baseline 레벨 비 (둘 다 앵커일 때). 구간은 B3 표준오차의 정규 근사.
        if s in b3.index and r in b3.index:
            bs_, br_ = b3.at[s, "B3"], b3.at[r, "B3"]
            se = (bs_ / br_) * np.sqrt((b3.at[s, "B3_se_approx"] / bs_) ** 2 + (b3.at[r, "B3_se_approx"] / br_) ** 2)
            rec.update(g1_baseline_ratio=bs_ / br_, g1_lo=bs_ / br_ - 1.96 * se, g1_hi=bs_ / br_ + 1.96 * se,
                       g1_n=f"{int(b3.at[s, 'n_baselines'])}/{int(b3.at[r, 'n_baselines'])}")
        # (2) 같은 시료 교차 상태 쌍의 Theil–Sen 기울기 (level_s 대 level_r)
        p1 = cs[(cs.state_a == s) & (cs.state_b == r)]; p2 = cs[(cs.state_a == r) & (cs.state_b == s)]
        xs = np.concatenate([p1.level_b, p2.level_a]); ys = np.concatenate([p1.level_a, p2.level_b])
        gid = np.concatenate([p1.task_id, p2.task_id])
        w1 = wm[(wm.state_main == s) & (wm.state_other == r)]; w2 = wm[(wm.state_main == r) & (wm.state_other == s)]
        xs = np.concatenate([xs, w1.level_other, w2.level_main]); ys = np.concatenate([ys, w1.level_main, w2.level_other])
        gid = np.concatenate([gid, w1.task_id, w2.task_id])
        est, lo, hi = T.theil_sen_boot(xs, ys, gid, nb, rng)
        rec.update(g2_pair_slope=est, g2_lo=lo, g2_hi=hi, g2_n=len(xs), g2_tasks=len(set(gid)),
                   g2_x_range=float(np.ptp(xs)) if len(xs) else np.nan,
                   pair_ratio_median=float(np.median(ys / xs)) if len(xs) else np.nan)
        # (3) 상태별 같은 원단 내 산포의 비 (원단당 6개 이상, 원단 중앙값 중심화)
        def wsd(sid):
            g = a2s[a2s.state_id == sid]
            n = g.groupby("master_id")["V0-seg"].transform("size")
            g = g[n >= vc["t4_min_per_state"]]
            return (g["V0-seg"] - g.groupby("master_id")["V0-seg"].transform("median")).to_numpy()
        cs_, cr_ = wsd(s), wsd(r)
        if len(cs_) >= 10 and len(cr_) >= 10:
            bs = [robust_sd(rng.choice(cs_, len(cs_))) / robust_sd(rng.choice(cr_, len(cr_))) for _ in range(nb)]
            rec.update(g3_spread_ratio=robust_sd(cs_) / robust_sd(cr_), g3_lo=float(np.quantile(bs, .025)),
                       g3_hi=float(np.quantile(bs, .975)), g3_n=f"{len(cs_)}/{len(cr_)}")
        ests = [(rec.get(f"g{k}_lo", np.nan), rec.get(f"g{k}_hi", np.nan), rec.get(n_, np.nan))
                for k, n_ in ((1, "g1_baseline_ratio"), (2, "g2_pair_slope"), (3, "g3_spread_ratio"))]
        have = all(np.isfinite(lo_) and np.isfinite(hi_) for lo_, hi_, _ in ests)
        overlap = have and (max(e[0] for e in ests) <= min(e[1] for e in ests))
        informative = have and all((hi_ - lo_) / 2 / abs(e_) <= vc["gain_max_rel_halfwidth"] for lo_, hi_, e_ in ests if e_)
        rec.update(all_three_available=bool(have), intervals_overlap=bool(overlap), intervals_informative=bool(informative),
                   gain_identified=bool(overlap and informative))
        gain_rows.append(rec)
    gain = pd.DataFrame(gain_rows)
    io.write_csv(gain, out / "gain_estimates.csv")
    gain_identified = bool(len(gain) and gain.gain_identified.any())
    state_gain = {}
    if gain_identified:
        for r_ in gain[gain.gain_identified].itertuples():
            state_gain[r_.state_s] = float(np.mean([r_.g1_baseline_ratio, r_.g2_pair_slope, r_.g3_spread_ratio]))
            state_gain[r_.state_r] = 1.0
    with open(out / "gain_decision.json", "w", encoding="utf-8") as f:
        json.dump({"gain_identified": gain_identified, "state_gain": state_gain,
                   "rule": "세 추정(Baseline 레벨 비, 쌍 Theil–Sen 기울기, 원단 내 산포 비)의 95% 구간이 모두 겹치고 각 구간의 상대 반폭이 "
                           f"{vc['gain_max_rel_halfwidth']} 이하"}, f, ensure_ascii=False, indent=2)

    # 산포 대 레벨 (감도 변화 정황): 상태별 원단 내 산포와 상태 레벨
    sl_rows = []
    for sid, g in a2s.groupby("state_id"):
        n = g.groupby("master_id")["V0-seg"].transform("size")
        gg = g[n >= vc["t4_min_per_state"]]
        if gg.master_id.nunique() >= 1 and len(gg) >= 10:
            c = gg["V0-seg"] - gg.groupby("master_id")["V0-seg"].transform("median")
            sl_rows.append(dict(state_id=sid, hw_epoch=int(gg.hw_epoch.iloc[0]), capdac_mode=gg.capdac_mode.iloc[0],
                                level=float(gg["V0-seg"].median()), n=len(gg), n_masters=gg.master_id.nunique(),
                                within_master_sd=robust_sd(c), within_master_rel_sd=robust_sd(c) / float(gg["V0-seg"].median()),
                                frame_noise_mad=float(gg.main_mad.median())))
    svl = pd.DataFrame(sl_rows)
    if len(svl) >= 4:
        rho, p = stats.spearmanr(svl.level, svl.within_master_sd)
        slope = stats.theilslopes(np.log(svl.within_master_sd), np.log(svl.level))
        svl_meta = {"n_states": len(svl), "spearman_rho": float(rho), "spearman_p": float(p),
                    "loglog_slope": float(slope[0]), "loglog_slope_lo": float(slope[2]), "loglog_slope_hi": float(slope[3]),
                    "reading": "기울기 0이면 가산(산포가 레벨과 무관), 1이면 배율(산포가 레벨에 비례)"}
    else:
        svl_meta = {"n_states": len(svl)}
    io.write_csv(svl, out / "spread_vs_level.csv")
    (out / "spread_vs_level_meta.json").write_text(json.dumps(svl_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 특징 분류
    feats = F.SPREAD_FEATURES + F.DISCONT_FEATURES + F.TIME_FEATURES + F.LEVEL_FEATURES + ["n_valid", "capdac"]
    ft = Parallel(n_jobs=cfg["runtime"]["n_jobs"])(
        delayed(T.feature_tests)(runs, f_, fr_cfg, 500, np.random.default_rng(seed + 100 + i)) for i, f_ in enumerate(feats))
    fr_rows = []
    for t_ in ft:
        role, why = T.classify_feature(t_, fr_cfg, vc["icc_min"])
        if t_["feature"] in ("n_valid", "capdac"):
            role, why = "instrument", "측정 조건 변수(정의상 계측 정보). " + why
        no_ev = (role == "mixed" and "효과 없음" in why and "미달" in why)
        t_.update(role=role, reason=why, prior_class=F.PRIOR_CLASS.get(t_["feature"], ""),
                  material_evidence=("없음(효과 없음·재현성 미달)" if no_ev else ("후보" if role == "material_candidate" else
                                     ("계측 정보" if role == "instrument" else "레벨과 혼재"))))
        fr_rows.append(t_)
    for f_ in ("capdac_fixed", "capdac_match"):
        fr_rows.append(dict(feature=f_, role="instrument", reason="측정 조건 변수(정의상 계측 정보). Baseline에 값이 없거나 구간 안에서 상수라 검사 불가",
                            prior_class=F.PRIOR_CLASS.get(f_, "")))
    froles = pd.DataFrame(fr_rows)
    first = ["feature", "prior_class", "role", "material_evidence", "reason"]
    froles = froles[first + [c for c in froles.columns if c not in first]]
    io.write_csv(froles, out / "feature_roles.csv")

    # ── 재측정 편차 개선율
    #   같은 쌍 집합에서 '단위를 맞춘 원시 기준'과 직접 비교한다.
    #   pF 계열: |d(V0-mean)|, |d(V1)|.  상대 계열: |d(V0-mean)| ÷ 평균 레벨, |d(R1)|.  z 계열: 비교 기준 없음.
    #   (상태 안 산포로 나누는 표준화는 쓰지 않는다: 재측정 쌍은 Baseline을 공유하므로 Baseline 잡음이 분모만 키운다.)
    imp_rows = []
    groups = {"같은 상태": (["same_state"], True), "같은 구간·다른 상태": (CROSS, True), "다른 구간": (XEP, True),
              "상태 확정 쌍 전체": (["same_state"] + CROSS + XEP, True), "모든 쌍(미확정 포함)": (None, False)}
    for v in eval_ids:
        kcol = "pair_kind_cand" if v.endswith("+cand") else "pair_kind"
        u = units[v]
        for gname, (kinds, stable_only) in groups.items():
            d_ = pv if kinds is None else pv[pv[kcol].isin(kinds)]
            if stable_only and not v.endswith("+cand"):
                d_ = d_[d_.both_stable == 1]
            d_ = d_[d_[f"d_{v}"].notna()]
            if len(d_) == 0:
                continue
            lvl = (d_.level_a + d_.level_b) / 2.0
            rec = dict(variant=v, unit=u, pair_group=gname, n_pairs=len(d_), n_tasks=d_.task_id.nunique(),
                       abs_median=float(d_[f"d_{v}"].abs().median()), abs_p90=float(d_[f"d_{v}"].abs().quantile(.9)),
                       ratio_to_sigma_repeat=float(d_[f"d_{v}"].abs().median() / sig_rep[v]) if sig_rep.get(v, 0) > 0 else np.nan)
            if u == "pF":
                r0, r1 = d_["d_V0-mean"].abs().median(), d_["d_V1"].abs().median()
            elif u in ("비", "로그비"):
                r0, r1 = (d_["d_V0-mean"].abs() / lvl).median(), d_["d_R1"].abs().median()
            else:
                r0 = r1 = np.nan
            rec.update(ref_raw_same_unit=float(r0), ref_recorded_same_unit=float(r1),
                       improvement_pct_vs_raw=100 * (1 - rec["abs_median"] / r0) if r0 and np.isfinite(r0) else np.nan,
                       improvement_pct_vs_recorded=100 * (1 - rec["abs_median"] / r1) if r1 and np.isfinite(r1) else np.nan)
            imp_rows.append(rec)
    imp = pd.DataFrame(imp_rows)
    io.write_csv(imp, out / "remeasure_deviation_improvement.csv")

    # ── 종합표
    rep = pd.DataFrame(rows)
    order = {f"T{i}": i for i in range(1, 8)}
    rep["_o"] = rep.test.map(order)
    rep["_v"] = rep.variant.map({v: i for i, v in enumerate(eval_ids)})
    rep = rep.sort_values(["_v", "_o", "scope"]).drop(columns=["_o", "_v"])
    cols = ["variant", "unit", "test", "scope", "n", "value", "p90", "reference_value", "ratio", "ci_lo", "ci_hi", "criterion", "passed", "note"]
    io.write_csv(rep[cols], out / "validity_report.csv")
    io.write_csv(t6_all, out / "t6_by_state.csv")

    def verdict(v, test, scope=None):
        r_ = rep[(rep.variant == v) & (rep.test == test)]
        if scope:
            r_ = r_[r_.scope == scope]
        if r_.empty or r_.passed.isna().all():
            return "—"
        return "통과" if bool(r_.passed.iloc[0]) else "미통과"
    util = pd.read_csv(io.out_dir("s05_sample_table") / "variant_utilization_samples.csv").set_index("variant")
    vsum = summ.reset_index()
    vsum["T1"] = [verdict(v, "T1") for v in vsum.variant]
    vsum["T2"] = [verdict(v, "T2") for v in vsum.variant]
    vsum["T3"] = [verdict(v, "T3", "같은 구간·다른 상태 쌍") for v in vsum.variant]
    vsum["T4"] = [verdict(v, "T4") for v in vsum.variant]
    vsum["T5"] = [verdict(v, "T5") for v in vsum.variant]
    g6 = rep[rep.test == "T6"].set_index("variant").value
    vsum["T6_snr_median"] = vsum.variant.map(g6)
    g3 = rep[(rep.test == "T3") & (rep.scope == "같은 구간·다른 상태 쌍")].set_index("variant")
    vsum["T3_std_abs_median"] = vsum.variant.map(g3.ratio)
    vsum["T3_n"] = vsum.variant.map(g3.n)
    g2 = rep[rep.test == "T2"].set_index("variant")
    vsum["T2_ratio"] = vsum.variant.map(g2.ratio)
    vsum["T2_n"] = vsum.variant.map(g2.n)
    vsum["n_strict"] = vsum.variant.map(util.n_strict)
    vsum["n_candidate"] = vsum.variant.map(util.n_candidate)
    vsum = vsum.merge(V.VARIANT_TABLE[["variant", "family", "fit_scope", "role"]], on="variant", how="left")
    io.write_csv(vsum, out / "variant_summary.csv")

    # ── 경로 판정 (계획 §12). 라벨을 쓰기 전에 확정한다.
    t1ok = {b: bool(t1i.at[b, "passed_pF"]) for b in ("B3", "B4")}
    t1ok_rel = {b: bool(t1i.at[b, "passed_rel"]) for b in ("B3", "B4")}
    v3_t3, r3_t3 = verdict("V3", "T3", "같은 구간·다른 상태 쌍"), verdict("R3", "T3", "같은 구간·다른 상태 쌍")
    v3_t4, r3_t4 = verdict("V3", "T4"), verdict("R3", "T4")
    cross_ok = (v3_t3 == "통과" or r3_t3 == "통과")
    decision = {
        "T1": {"B3_pF": t1ok["B3"], "B4_pF": t1ok["B4"], "B3_rel": t1ok_rel["B3"], "B4_rel": t1ok_rel["B4"],
               "B1_recorded_pF": bool(t1i.at["B1(기록값−B3)", "passed_pF"])},
        "T3": {"V3": v3_t3, "R3": r3_t3}, "T4": {"V3": v3_t4, "R3": r3_t4}, "T7": main_t7,
        "gain_identified": gain_identified,
        "primary_before": cfg["variants"]["primary"],
        "rules_applied": [],
    }
    primary = list(cfg["variants"]["primary"])
    if not (t1ok["B3"] or t1ok["B4"]):
        primary = ["V0-seg", "Z3"]
        decision["rules_applied"].append("T1: B3·B4 모두 미통과 → 주 경로를 V0-seg + Z3로 변경, 차감 변형은 비교용")
    elif not t1ok["B3"] and t1ok["B4"]:
        primary = ["V3-loc", "R3-loc"]
        decision["rules_applied"].append("T1: B3 미통과·B4 통과 → 통과한 B4 기준 변형(V3-loc, R3-loc)을 주 경로로")
    else:
        decision["rules_applied"].append("T1: B3 통과 → 주 경로 기준값 유지")
    if not cross_ok:
        decision["rules_applied"].append("T3·T4: 상태 간 비교 불가 → 상태를 넘는 보정을 하지 않는다. 시료는 유지하고 주 경로 특징은 상태 안 값으로만 사용")
        decision["cross_state_comparable"] = False
    else:
        decision["cross_state_comparable"] = True
    if main_t7 == "구분 불가" or main_t7.startswith("판정 불가"):
        decision["rules_applied"].append("T7: 가산·상대 구분 불가 → V3와 R3(해당 기준값)를 모두 유지하고 D3로 결합. 한쪽을 정답으로 지정하지 않는다")
    if not gain_identified:
        decision["rules_applied"].append("감도: 식별 불가 → G3 미생성")
    b5 = offsets[(offsets.scope == "same_epoch") & offsets.usable]
    b5_bad = b5[b5.loso_resid_sd_pf > vc["t3_factor"] * sigV]
    decision["B5"] = {"usable_combos": len(b5), "loso_resid_exceeds_2sigma": b5_bad.state_s.tolist(),
                      "rule": "B5는 후보 열 전용(conf ≤ 0.3). 주 경로 미사용"}
    decision["primary_after"] = primary
    decision["primary_changed"] = primary != list(cfg["variants"]["primary"])
    # 단위별 판정(보고용): 상대 단위로 본 T1, 변형별 상태 간 비교 범위
    ok_combo = comb[(comb.comparable == True)]  # noqa: E712
    v3_ok = sorted(ok_combo[ok_combo.variant == "V3"].state_combo)
    r3_ok = sorted(ok_combo[ok_combo.variant == "R3"].state_combo)
    tested = sorted(comb[comb.comparable.notna() & comb.variant.isin(["V3", "R3"])].state_combo.unique())
    r3_t3_row = rep_rows_lookup(rows, "V3", "T3", "같은 구간·다른 상태 쌍")
    decision["per_unit"] = {
        "sigma_repeat_pF": sigV, "sigma_repeat_rel": sigR,
        "T1_ratio_B3_pF": float(t1i.at["B3", "ratio_pF"]), "T1_ratio_B3_rel": float(t1i.at["B3", "ratio_rel"]),
        "T1_ratio_B4_pF": float(t1i.at["B4", "ratio_pF"]), "T1_ratio_B4_rel": float(t1i.at["B4", "ratio_rel"]),
        "note": "주 경로 변경 규칙(계획 §12)은 pF 단위 T1로 사전 지정했다. 상대 단위 T1은 R 계열 해석용으로 따로 보고한다."}
    decision["cross_state_scope"] = {
        "tested_state_combos": tested, "V3_comparable_combos": v3_ok, "R3_comparable_combos": r3_ok,
        "V3": ("검증된 조합에서 통과(경계): " + ", ".join(v3_ok)) if v3_ok else "상태 안 전용",
        "R3": ("검증된 조합에서 통과: " + ", ".join(r3_ok)) if r3_ok else "상태 안 전용(T3·T4 미통과)",
        "V3_T3_note": r3_t3_row.get("note", ""),
        "untested": "그 밖의 상태 조합과 구간 간 비교는 쌍이 5개 미만이라 검증하지 못했다(비교 가능하다고 가정하지 않는다)"}
    # 시료별 비교 범위 표 (1,748행): 값을 지우지 않고 범위만 표시한다
    v3_states = {x for c_ in v3_ok for x in c_.split(" ↔ ")}
    r3_states = {x for c_ in r3_ok for x in c_.split(" ↔ ")}
    sc = strict[["task_id", "grade", "a2_hw_epoch", "a2_state_id"]].copy()
    sc["V3_scope"] = np.where(sc.grade == "C", "엄격 값 없음",
                              np.where(sc.a2_state_id.isin(v3_states), "상태 간 비교 검증됨(경계 통과, 해당 조합 안에서만)",
                                       "상태 안 비교만(상태 간 미검증)"))
    sc["R3_scope"] = np.where(sc.grade == "C", "엄격 값 없음",
                              np.where(sc.a2_state_id.isin(r3_states), "상태 간 비교 검증됨(해당 조합 안에서만)",
                                       "상태 안 비교만(T3·T4 미통과 또는 미검증)"))
    io.check(len(sc) == cfg["input"]["expect"]["samples"], "sample_scope_flags 1,748행")
    io.write_csv(sc, out / "sample_scope_flags.csv")
    (out / "path_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    print("[S6] T1:"); print(t1[["baseline", "n", "sigma_baseline_pF", "sigma_repeat_pF", "passed_pF", "sigma_baseline_rel", "sigma_repeat_rel", "passed_rel", "share_gt_1pF"]].round(4).to_string(index=False))
    print(t1_band.round(3).to_string(index=False))
    print(vsum[["variant", "unit", "S_ws", "sigma_repeat", "icc", "state_sep_index", "T1", "T2", "T2_ratio", "T3", "T3_std_abs_median", "T3_n", "T4", "T5", "T6_snr_median", "n_strict", "n_candidate"]].round(3).to_string(index=False))
    print("T7:"); print(t7.round(3).to_string(index=False))
    print("감도:"); print(gain.round(3).to_string(index=False))
    print("산포 대 레벨:", svl_meta)
    print("특징 분류:", froles.role.value_counts().to_dict())
    print(froles[["feature", "role", "blank_eps2", "blank_rho_level", "icc", "effect_delta", "effect_lo", "effect_hi"]].round(3).to_string(index=False))
    print("경로 판정:", json.dumps(decision, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
