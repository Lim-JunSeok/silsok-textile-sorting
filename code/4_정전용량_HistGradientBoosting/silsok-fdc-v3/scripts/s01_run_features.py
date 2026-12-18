"""S1 — run별 원시 특징 추출 (Baseline 153 + 본실험 1,884 + 예비 11 = 2,048)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from silsok_fdc import features, io  # noqa: E402

STAGE = "s01_run_features"

FLAG_REASON = {"K": "ADJ(조정 프레임)", "H": "한계 초과", "X": "미시도/취소", "P": "포화", "N": "음(-) 범위", "E": "통신 오류"}


def _one(run_id, x, seg_cfg):
    f, labels = features.run_features(x, seg_cfg)
    f["run_id"] = run_id
    return f, labels


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    out = io.out_dir(STAGE)
    io.write_run_meta(STAGE, cfg)
    checks: list = []

    fr = io.load_cached("frames")
    sr = io.load_cached("sample_results")
    bl = io.load_cached("baseline")
    pl = io.load_cached("pilot_results")

    # run 메타 통합 (run_kind: BASELINE / MAIN / PILOT)
    common = ["session_id", "config_version", "capdac", "capdac_mode", "n_requested", "n_valid", "mean_pF", "sd_pF",
              "qc_status", "qc_reasons", "run_status", "started_at", "finished_at", "device_boot_id", "memo"]
    a = sr[["run_id", "task_id", "list_name", "master_id", "garment_id", "handwritten_no", "baseline_id",
            "baseline_mean_pF", "delta_c_pF", "is_remeasure", "thickness_mm"] + common].assign(run_kind="MAIN")
    b = bl.rename(columns={"baseline_id": "run_id"})[["run_id"] + common].assign(run_kind="BASELINE")
    c = pl[["run_id", "pilot_label", "baseline_id", "baseline_mean_pF", "delta_c_pF"] + common].assign(run_kind="PILOT")
    runs = pd.concat([b, a, c], ignore_index=True)
    runs["started_at"] = pd.to_datetime(runs.started_at)
    runs["finished_at"] = pd.to_datetime(runs.finished_at)
    runs = runs.rename(columns={"n_valid": "n_valid_summary", "mean_pF": "mean_pF_summary", "sd_pF": "sd_pF_summary"})
    io.check(len(runs) == 2048, "run 수 2,048", checks)

    fr = fr.sort_values(["run_id", "repeat_index", "frame_id"]).reset_index(drop=True)
    use = (fr.valid == 1) & (fr.frame_type == "REPEAT")
    grouped = {k: v.to_numpy() for k, v in fr[use].groupby("run_id", sort=False).total_pF}
    seg_cfg = cfg["segments"]
    res = Parallel(n_jobs=cfg["runtime"]["n_jobs"], batch_size=64)(
        delayed(_one)(rid, grouped.get(rid, np.empty(0)), seg_cfg) for rid in runs.run_id)
    feat = pd.DataFrame([r[0] for r in res])
    labels = {r[0]["run_id"]: r[1] for r in res}

    # 프레임 진단표
    fr["used"] = use.to_numpy()
    fr["level_group"] = pd.array([pd.NA] * len(fr), dtype="Int64")
    lg = np.full(len(fr), -99, dtype=int)
    pos = fr.index[use].to_numpy()
    rid_used = fr.loc[use, "run_id"].to_numpy()
    # 같은 run의 유효 프레임은 정렬 순서대로 연속이므로 순서대로 채운다
    cur, k = None, 0
    for i, rid in zip(pos, rid_used):
        if rid != cur:
            cur, k = rid, 0
        lg[i] = labels[rid][k]
        k += 1
    fr.loc[use, "level_group"] = lg[use.to_numpy()]
    reason = np.where(fr.used, "", np.where(fr.frame_type == "ADJ", "ADJ 프레임",
                      "무효: " + fr.flag.map(FLAG_REASON).fillna(fr.flag).astype(str)))
    fr["exclude_reason"] = reason
    fr["is_transient"] = (fr.level_group == -1).fillna(False)
    audit_cols = ["frame_id", "run_id", "purpose", "frame_type", "task_id", "repeat_index", "capdac", "capdac_mode",
                  "total_pF", "flag", "valid", "error_code", "timestamp", "used", "level_group", "is_transient",
                  "exclude_reason"]
    fr[audit_cols].to_parquet(out / "frame_audit.parquet", index=False)

    # run별 프레임 종류 집계
    cnt = fr.groupby("run_id").agg(
        n_frames=("frame_id", "size"), n_adj=("frame_type", lambda s: int((s == "ADJ").sum())),
        n_invalid_repeat=("used", lambda s: 0)).drop(columns="n_invalid_repeat")
    inv = fr[(fr.frame_type == "REPEAT") & (fr.valid == 0)].groupby("run_id").agg(
        n_invalid_repeat=("frame_id", "size"), invalid_flags=("flag", lambda s: " ".join(f"{k}:{v}" for k, v in s.value_counts().items())))
    capd = fr[use].groupby("run_id").capdac.agg(capdac_frames_min="min", capdac_frames_max="max")
    rf = runs.merge(feat, on="run_id", how="left").merge(cnt, on="run_id", how="left") \
             .merge(inv, on="run_id", how="left").merge(capd, on="run_id", how="left")
    rf["n_invalid_repeat"] = rf.n_invalid_repeat.fillna(0).astype(int)
    rf["n_frames"] = rf.n_frames.fillna(0).astype(int)
    rf["n_adj"] = rf.n_adj.fillna(0).astype(int)
    rf["capdac_fixed"] = (rf.capdac_mode == "fixed").astype(int)
    # 시료와 연결 Baseline의 CAPDAC 일치 여부
    bcap = bl.set_index("baseline_id").capdac
    rf["baseline_capdac"] = rf.baseline_id.map(bcap)
    rf["capdac_match"] = np.where(rf.baseline_id.isna(), np.nan, (rf.capdac == rf.baseline_capdac).astype(float))
    rf["missing_reason"] = np.where(rf.n_valid == 0, "no_valid_frames: " + rf.qc_reasons.fillna("(qc_reasons 없음)").astype(str), "")

    # 검사
    io.check(int((rf.n_valid != rf.n_valid_summary).sum()) == 0, "n_valid가 원본 summary와 일치", checks)
    has = rf.n_valid > 0
    dm = float((rf.loc[has, "mean_raw"] - rf.loc[has, "mean_pF_summary"]).abs().max())
    ds = float((rf.loc[has, "sd_raw"] - rf.loc[has, "sd_pF_summary"]).abs().max())
    io.check(dm < 1e-8 and ds < 1e-8, f"평균·SD가 원본 summary와 1e-8 이내 일치 ({dm:.1e}/{ds:.1e})", checks)
    nz = rf[rf.n_valid == 0].groupby("run_kind").size().to_dict()
    io.check(nz.get("MAIN", 0) == 3 and rf.loc[rf.n_valid == 0, "missing_reason"].ne("").all(),
             f"유효 프레임 0인 run도 행 유지, 사유 기록 (본실험 3개, 실제 {nz})", checks)
    io.check(len(rf) == 2048 and rf.run_id.is_unique, "run_features 2,048행, run_id 유일", checks)
    io.check(len(fr) == cfg["input"]["expect"]["frames"], "frame_audit 204,080행", checks)

    rf = rf.sort_values(["started_at", "run_id"]).reset_index(drop=True)
    io.write_csv(rf, out / "run_features.csv")
    rf.to_parquet(out / "run_features.parquet", index=False)
    pd.DataFrame([{"feature": k, "prior_class": v} for k, v in features.PRIOR_CLASS.items()]).to_csv(
        out / "feature_prior_class.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, encoding="utf-8-sig")

    z = rf[rf.n_valid == 0].groupby("run_kind").size().to_dict()
    m = rf[rf.run_kind == "MAIN"]
    print(f"[S1] run {len(rf)} / 유효 프레임 0: {z}")
    print("  본실험 레벨 묶음 수 분포:", m.n_levels.value_counts(dropna=False).sort_index().to_dict())
    print("  run_stable (본실험):", m.run_stable.value_counts(dropna=False).to_dict(),
          "| Baseline:", rf[rf.run_kind == "BASELINE"].run_stable.value_counts(dropna=False).to_dict())
    for t in ("tau0p3", "tau0p5", "tau1p0"):
        print(f"  {t}: 다구간 run {(m[f'n_levels_{t}'] > 1).sum()}, 안정 {int(m[f'run_stable_{t}'].sum())}")


if __name__ == "__main__":
    main()
