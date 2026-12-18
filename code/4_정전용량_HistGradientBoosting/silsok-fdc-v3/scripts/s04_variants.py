"""S4 — 전처리 변형 생성 (본실험 run 1,884개 전체). 라벨을 쓰지 않는다."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silsok_fdc import baselines as B, io, variants as V  # noqa: E402

STAGE = "s04_variants"
S1_KEEP = ["sd_raw", "mad_raw", "iqr_raw", "q95_q05", "range_raw", "main_mad", "n_levels", "main_frac",
           "max_abs_jump", "n_transient", "main_slope_per100", "first_last10_diff", "acf1_main",
           "q05", "q25", "q75", "q95", "capdac", "capdac_fixed", "capdac_match", "n_valid"]


def load_run_table():
    rf = pd.read_parquet(io.out_dir("s01_run_features") / "run_features.parquet")
    es = pd.read_parquet(io.out_dir("s02_epochs_states") / "epoch_state.parquet")
    add = [c for c in rf.columns if c not in es.columns]
    return es.merge(rf[["run_id"] + add], on="run_id", how="left")


def sigma_borrow_from_anchors(ref: pd.DataFrame, es: pd.DataFrame, w_assign: float) -> float:
    """인접 구간(60분 이내·같은 모드)에서 레벨이 w_assign 이내인 앵커 쌍의 중심 차이 로버스트 SD. 빈판만 쓴다."""
    ep = es.groupby("hw_epoch").agg(t0=("started_at", "min"), t1=("started_at", "max"), mode=("capdac_mode", "first"))
    a = ref.merge(ep, left_on="hw_epoch", right_index=True).reset_index(drop=True)
    d = []
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            x, y = a.iloc[i], a.iloc[j]
            if x.hw_epoch == y.hw_epoch or x["mode"] != y["mode"] or abs(x.B3 - y.B3) > w_assign:
                continue
            gap = max((y.t0 - x.t1).total_seconds(), (x.t0 - y.t1).total_seconds(), 0) / 60.0
            if gap <= 60:
                d.append(x.B3 - y.B3)
    return (B.sigma0(d) if d else float("nan")), len(d)


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    out = io.out_dir(STAGE)
    io.write_run_meta(STAGE, cfg)
    checks: list = []

    runs = load_run_table()
    an = io.load_cached("analysis_summary")
    s3 = io.out_dir("s03_baselines")
    rb = pd.read_parquet(s3 / "run_baselines.parquet")
    ref = pd.read_csv(s3 / "baseline_reference.csv")
    offsets = pd.read_csv(s3 / "pair_offsets.csv")
    pairs = pd.read_parquet(s3 / "pair_table.parquet")

    main_runs = runs[runs.run_kind == "MAIN"].copy()
    rep_ids = set(an.representative_run_id)
    a2 = V.select_a2_runs(main_runs, rep_ids)
    stats = V.fit_state_stats(main_runs, set(a2), cfg)
    sig_bor, n_bor = sigma_borrow_from_anchors(ref, runs, cfg["epochs"]["w_assign_pf"])
    var = V.compute_variants(main_runs, rb, stats, offsets, ref.set_index("state_id").B3, sig_bor)
    var[V.G3_ID] = np.nan  # S6이 gain_identified=true 를 낸 뒤 두 번째 실행에서만 채운다
    gain_path = io.out_dir("s06_validity") / "gain_decision.json"
    g3_note = "S6 미실행: G3 열 전체 결측"
    if gain_path.exists():
        import json
        gd = json.loads(gain_path.read_text(encoding="utf-8"))
        g3_note = f"gain_identified={gd.get('gain_identified')}: " + ("G3 생성" if gd.get("gain_identified") else "G3 미생성(식별 불가)")
        if gd.get("gain_identified"):
            g = main_runs.state_id.map({k: v for k, v in gd["state_gain"].items()})
            var[V.G3_ID] = (var["V3"].to_numpy() / g.to_numpy())

    keep_meta = ["run_id", "task_id", "list_name", "master_id", "garment_id", "handwritten_no", "started_at",
                 "hw_epoch", "state_id", "state_candidate", "state_method", "is_anchor_state", "state_level",
                 "state_block", "run_stable", "is_representative", "capdac_mode", "qc_status", "baseline_id",
                 "mean_pF_summary", "baseline_mean_pF", "delta_c_pF", "main_median", "thickness_mm"]
    rv = main_runs[keep_meta + [c for c in S1_KEEP if c not in keep_meta]].merge(var, on="run_id").merge(
        rb[["run_id", "B1", "B2", "B3", "B4", "B3_cand", "B3_borrow", "borrow_state", "borrow_dt_min",
            "sigma_baseline_B3", "sigma_baseline_B4", "sigma_baseline_B1", "sigma_baseline_pooled",
            "n_baselines_in_state", "baseline_age_min"]], on="run_id", how="left")
    rv["is_a2_run"] = rv.run_id.isin(set(a2))
    rv = rv.sort_values(["started_at", "run_id"]).reset_index(drop=True)

    # 검사
    io.check(len(rv) == 1884 and rv.run_id.is_unique, "run_variants 1,884행", checks)
    b3min = float(rb.B3.min())
    io.check(b3min >= 4.0, f"R3 분모 B3 최솟값 {b3min:.3f} pF ≥ 4", checks)
    d1 = float((rv["V1"] - rv.delta_c_pF).abs().max())
    io.check(d1 < 1e-8, f"V1이 기록된 ΔC와 일치 (최대 차 {d1:.1e})", checks)
    v0 = rv[rv.n_valid > 0]
    io.check(v0["V0-seg"].notna().all() and len(v0) == 1881, "V0-seg는 유효 프레임이 있는 run 1,881개 모두에 있다", checks)
    io.check(rv[V.G3_ID].isna().all() or gain_path.exists(), "G3는 감도 식별 전에는 전부 결측", checks)
    for v in ["V3", "V2", "Z3", "V5-pair"]:
        key = {"V5-pair": "V5_missing_reason"}.get(v, f"{v}_missing_reason")
        io.check(bool(((rv[v].isna()) == (rv[key] != "")).all()), f"{v}: 결측과 결측 사유가 1:1", checks)

    # 변형별 가용률
    rep = rv[rv.is_representative]
    ids = V.VARIANT_IDS + [V.G3_ID]
    avail = pd.DataFrame({
        "variant": ids,
        "n_runs_available": [int(rv[v].notna().sum()) for v in ids],
        "pct_runs": [100 * rv[v].notna().mean() for v in ids],
        "n_tasks_any_run": [int(rv[rv[v].notna()].task_id.nunique()) for v in ids],
        "n_tasks_rep_run": [int(rep[v].notna().sum()) for v in ids],
        "n_swatch_tasks_any_run": [int(rv[rv[v].notna() & (rv.list_name == "SWATCH")].task_id.nunique()) for v in ids],
        "n_garment_tasks_any_run": [int(rv[rv[v].notna() & (rv.list_name == "GARMENT")].task_id.nunique()) for v in ids],
    }).merge(V.VARIANT_TABLE, on="variant", how="left")
    io.write_csv(avail, out / "variant_availability_runs.csv")
    io.write_csv(V.VARIANT_TABLE, out / "variant_definitions.csv")
    io.write_csv(stats, out / "state_group_stats.csv")

    # 쌍별 변형 차이 (b − a)
    idx = rv.set_index("run_id")
    pv = pairs.copy()
    for v in ids:
        pv[f"d_{v}"] = idx[v].reindex(pv.run_b).to_numpy() - idx[v].reindex(pv.run_a).to_numpy()
    io.write_csv(pv, out / "pair_variant_diffs.csv")
    pv.to_parquet(out / "pair_variant_diffs.parquet", index=False)

    io.write_csv(rv, out / "run_variants.csv")
    rv.to_parquet(out / "run_variants.parquet", index=False)
    a2.rename("a2_run_id").reset_index().to_csv(out / "a2_runs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks + [{"check": g3_note, "passed": True},
                           {"check": f"sigma_borrow {sig_bor:.3f} pF (인접 구간 앵커 쌍 {n_bor}개)", "passed": True}]
                 ).to_csv(out / "checks.csv", index=False, encoding="utf-8-sig")

    print(f"[S4] run_variants {len(rv)}행. {g3_note}. sigma_borrow {sig_bor:.3f} pF (앵커 쌍 {n_bor})")
    print(avail[["variant", "unit", "n_runs_available", "n_tasks_any_run", "n_tasks_rep_run"]].to_string(index=False))
    print("  V3 결측 사유:", rv.V3_missing_reason.replace("", "(값 있음)").value_counts().to_dict())
    print("  상태 묶음(표준화 가능):", int(stats.group_ok.sum()), "/", len(stats))


if __name__ == "__main__":
    main()
