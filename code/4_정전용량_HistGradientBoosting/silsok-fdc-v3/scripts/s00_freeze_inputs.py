"""S0 — 입력 고정·무결성 검사. 라벨 열은 읽지 않는다."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silsok_fdc import io  # noqa: E402

STAGE = "s00_freeze_inputs"


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    out = io.out_dir(STAGE)
    io.write_run_meta(STAGE, cfg)
    checks: list = []
    exp = cfg["input"]["expect"]

    zp = io.zip_path(cfg)
    zsha = io.sha256_file(zp)
    io.check(zsha == cfg["input"]["zip_sha256"], "ZIP SHA-256이 설정값과 일치", checks)

    zf = io.open_zip(cfg)
    manifest = json.loads(zf.read("manifest.json"))
    names = [n for n in zf.namelist() if not n.endswith("/")]
    mfiles = manifest["files"]
    bad, missing = [], []
    for n, meta in mfiles.items():
        if n not in names:
            missing.append(n)
            continue
        b = zf.read(n)
        if io.sha256_bytes(b) != meta["sha256"] or len(b) != meta["bytes"]:
            bad.append(n)
    extra = sorted(set(names) - set(mfiles) - {"manifest.json"})
    io.check(len(mfiles) == 2067, f"manifest 파일 수 2,067 (실제 {len(mfiles)})", checks)
    io.check(not bad and not missing, f"ZIP 안 파일 해시가 manifest와 일치 (불일치 {len(bad)}, 누락 {len(missing)})", checks)
    io.check(not extra, f"manifest에 없는 파일 없음 (실제 {extra[:3]})", checks)

    # parquet 캐시 (라벨 열 제거)
    tables = {}
    for key, name in io.ZIP_TABLES.items():
        df = io.read_zip_csv(zf, name)
        for c in io.LABEL_COLUMNS:
            assert c not in df.columns
        tables[key] = df
        df.to_parquet(io.cache_dir() / f"{key}.parquet", index=False)

    fr, sr, bl, pl, sl, an = (tables[k] for k in
                              ("frames", "sample_results", "baseline", "pilot_results", "sample_list", "analysis_summary"))

    # 행 수
    io.check(len(sl) == exp["samples"], f"시료 {exp['samples']}", checks)
    io.check((sl.list_name == "SWATCH").sum() == exp["swatches"], f"스와치 {exp['swatches']}", checks)
    io.check((sl.list_name == "GARMENT").sum() == exp["garments"], f"의류 {exp['garments']}", checks)
    io.check(len(sr) == exp["runs"], f"본실험 run {exp['runs']}", checks)
    io.check(len(bl) == exp["baselines"], f"Baseline {exp['baselines']}", checks)
    io.check(len(pl) == exp["pilots"], f"예비실험 {exp['pilots']}", checks)
    io.check(len(fr) == exp["frames"], f"프레임 {exp['frames']}", checks)
    vr = (fr.valid == 1) & (fr.frame_type == "REPEAT")
    io.check(int(vr.sum()) == exp["valid_repeat_frames"], f"유효 REPEAT 프레임 {exp['valid_repeat_frames']}", checks)
    io.check(sl[sl.list_name == "SWATCH"].master_id.nunique() == exp["masters"], f"스와치 MASTER_ID {exp['masters']}", checks)
    io.check(sl.garment_id.nunique() == exp["garment_groups"], f"의류 {exp['garment_groups']}벌", checks)
    io.check(len(an) == exp["samples"] and set(an.task_id) == set(sl.task_id), "analysis_summary의 task_id가 sample_list와 일치", checks)
    io.check(set(sr.task_id) == set(sl.task_id), "모든 시료에 본실험 run이 있다", checks)

    # 키 중복
    io.check(fr.frame_id.is_unique, "frame_id 중복 0", checks)
    io.check(sr.run_id.is_unique, "run_id 중복 0", checks)
    io.check(bl.baseline_id.is_unique, "baseline_id 중복 0", checks)
    io.check(sl.task_id.is_unique, "task_id 중복 0", checks)
    all_run_ids = pd.concat([sr.run_id, bl.baseline_id, pl.run_id])
    io.check(all_run_ids.is_unique, "run 종류 간 ID 중복 0", checks)
    io.check(set(fr.run_id) <= set(all_run_ids), "모든 프레임의 run_id가 run 표에 존재", checks)

    # 레지스터 복원
    rec = fr.signed_raw_code / 524288.0 + 3.125 * fr.capdac
    max_reg = float(np.abs(rec - fr.total_pF).max())
    io.check(max_reg < 1e-8, f"레지스터 복원 최대 오차 {max_reg:.2e} < 1e-8", checks)

    # run 요약과 원시 프레임 일치
    g = fr[vr].groupby("run_id").total_pF.agg(["mean", "std", "size"])
    max_diffs = {}
    for name, df, key in (("sample", sr, "run_id"), ("baseline", bl, "baseline_id"), ("pilot", pl, "run_id")):
        m = df.set_index(key).join(g, how="left")
        n_raw = m["size"].fillna(0).astype(int)
        io.check(bool((n_raw == m.n_valid).all()), f"{name}: n_valid가 원시 프레임과 일치", checks)
        has = m.n_valid > 0
        dm = float((m.loc[has, "mean"] - m.loc[has, "mean_pF"]).abs().max())
        ds = float((m.loc[has & (m.n_valid > 1), "std"] - m.loc[has & (m.n_valid > 1), "sd_pF"]).abs().max())
        io.check(dm < 1e-8 and ds < 1e-8, f"{name}: 평균·SD(ddof=1) 최대 차 {dm:.1e}/{ds:.1e} < 1e-8", checks)
        max_diffs[name] = {"mean": dm, "sd": ds}

    # baseline 참조
    io.check(set(sr.baseline_id) <= set(bl.baseline_id), "모든 본실험 run의 baseline_id가 baseline 표에 존재", checks)
    io.check(set(pl.baseline_id) <= set(bl.baseline_id), "모든 예비 run의 baseline_id가 baseline 표에 존재", checks)
    dd = (sr.mean_pF - sr.baseline_mean_pF - sr.delta_c_pF).abs().max()
    io.check(dd < 1e-8, f"기록된 ΔC = mean − baseline_mean (최대 차 {dd:.1e})", checks)
    io.check(set(an.representative_run_id) <= set(sr.run_id), "대표 run이 본실험 run 표에 존재", checks)

    # ── 모달리티 연결 (분광·현미경). ID 열만 읽는다.
    cov_rows = []
    sp = cfg["input"].get("spectral_path")
    if sp and Path(sp).exists():
        sps = pd.read_csv(Path(sp) / "samples.csv", usecols=["sample_id", "physical_id", "group_id"], dtype="string")
        stf = pd.read_csv(Path(sp) / "task_features.csv", usecols=["sample_id", "representative_run_id", "ended", "calibration_id"], dtype="string")
        fdc_color = set(sl.color_id)
        for lst in ("SWATCH", "GARMENT"):
            ids = set(sl[sl.list_name == lst].color_id)
            linked_s = ids & set(sps.sample_id)
            linked_f = ids & set(stf.sample_id)
            cov_rows.append({"modality": "spectral", "list_name": lst, "n_fdc": len(ids),
                             "n_linked_samples_csv": len(linked_s), "n_linked_task_features": len(linked_f),
                             "n_missing": len(ids - linked_f),
                             "has_date_column": True, "has_order_column": True,
                             "note": "color_id = 분광 sample_id 로 대조. 측정 시각 열 ended, Calibration 열 calibration_id 있음"})
            miss = sorted(ids - linked_f)
            if miss:
                pd.DataFrame({"modality": "spectral", "color_id": miss}).to_csv(
                    out / f"modality_missing_spectral_{lst}.csv", index=False, encoding="utf-8-sig")
        cov_rows.append({"modality": "spectral", "list_name": "(분광에만 있음)", "n_fdc": 0,
                         "n_linked_samples_csv": 0, "n_linked_task_features": 0,
                         "n_missing": len(set(stf.sample_id) - fdc_color), "has_date_column": True,
                         "has_order_column": True, "note": "분광 task_features에 있고 FDC sample_list에 없는 sample_id 수"})
    else:
        cov_rows.append({"modality": "spectral", "list_name": "ALL", "n_fdc": len(sl), "n_linked_samples_csv": 0,
                         "n_linked_task_features": 0, "n_missing": len(sl), "has_date_column": False,
                         "has_order_column": False, "note": "분광 파일을 받지 못함. 점검 불가"})
    mp = cfg["input"].get("microscope_path")
    cov_rows.append({"modality": "microscope", "list_name": "ALL", "n_fdc": len(sl), "n_linked_samples_csv": 0,
                     "n_linked_task_features": 0, "n_missing": len(sl), "has_date_column": False,
                     "has_order_column": False,
                     "note": "현미경 특징·임베딩 파일을 받지 못함. 점검 불가" if not mp else str(mp)})
    io.write_csv(pd.DataFrame(cov_rows), out / "modality_coverage.csv")

    # ── ID 대조 (엑셀). ID·두께 열만 읽고 라벨 열은 읽지 않는다. 덮어쓰지 않는다.
    conflicts = []
    mx, gx = cfg["input"].get("master_xlsx"), cfg["input"].get("garment_xlsx")
    if mx and Path(mx).exists():
        cx = pd.read_excel(mx, sheet_name="COLOR_ID", usecols=["수기번호", "COLOR_ID", "MASTER ID"], dtype="string")
        sheet_ids = set(cx["COLOR_ID"].dropna())
        fdc = sl.set_index("color_id")
        for cid in sorted(sheet_ids - set(fdc.index)):
            conflicts.append({"source": Path(mx).name, "kind": "엑셀에만 있음", "color_id": cid, "detail": ""})
        both = cx[cx["COLOR_ID"].isin(fdc.index)]
        for _, r in both.iterrows():
            f = fdc.loc[r["COLOR_ID"]]
            if str(f.master_id) != str(r["MASTER ID"]):
                conflicts.append({"source": Path(mx).name, "kind": "master_id 불일치", "color_id": r["COLOR_ID"],
                                  "detail": f"엑셀 {r['MASTER ID']} / sample_list {f.master_id}"})
            if str(f.handwritten_no) != str(r["수기번호"]):
                conflicts.append({"source": Path(mx).name, "kind": "수기번호 불일치", "color_id": r["COLOR_ID"],
                                  "detail": f"엑셀 {r['수기번호']} / sample_list {f.handwritten_no}"})
        n_sheet_master = len(sheet_ids)
    else:
        n_sheet_master = None
    if gx and Path(gx).exists():
        px = pd.read_excel(gx, sheet_name="PIECE", usecols=["조각 ID", "옷 번호"], dtype="string")
        gl = sl[sl.list_name == "GARMENT"]
        for pid in sorted(set(px["조각 ID"].dropna()) - set(gl.piece_id)):
            conflicts.append({"source": Path(gx).name, "kind": "엑셀에만 있음", "color_id": pid, "detail": "piece_id"})
        for pid in sorted(set(gl.piece_id) - set(px["조각 ID"].dropna())):
            conflicts.append({"source": Path(gx).name, "kind": "sample_list에만 있음", "color_id": pid, "detail": "piece_id"})
        m = gl.merge(px, left_on="piece_id", right_on="조각 ID", how="inner")
        for _, r in m[m.garment_id.astype(str) != m["옷 번호"].astype(str)].iterrows():
            conflicts.append({"source": Path(gx).name, "kind": "garment_id 불일치", "color_id": r.piece_id,
                              "detail": f"엑셀 {r['옷 번호']} / sample_list {r.garment_id}"})
    cdf = pd.DataFrame(conflicts, columns=["source", "kind", "color_id", "detail"])
    io.write_csv(cdf, out / "id_conflicts.csv")

    inp = {
        "zip": {"path": str(zp), "sha256": zsha, "bytes": zp.stat().st_size},
        "manifest_files": len(mfiles), "manifest_mismatch": len(bad),
        "program_version": manifest.get("program_version"), "exported_at": manifest.get("exported_at"),
        "rows": {k: len(v) for k, v in tables.items()},
        "valid_repeat_frames": int(vr.sum()),
        "register_max_abs_err_pF": max_reg, "summary_vs_raw_max_abs_diff": max_diffs,
        "label_columns_removed": list(io.LABEL_COLUMNS),
        "reference_files": {
            k: ({"path": str(p), "sha256": io.sha256_file(p)} if p and Path(p).is_file() else {"path": p, "sha256": None})
            for k, p in (("master_xlsx", mx), ("garment_xlsx", gx))},
        "master_xlsx_color_ids": n_sheet_master,
        "id_conflicts": len(cdf),
        "config_sha256": cfg["_config_sha256"], "packages": io.package_versions(),
        "checks": checks,
    }
    with open(out / "input_manifest.json", "w", encoding="utf-8") as f:
        json.dump(inp, f, ensure_ascii=False, indent=2)
    print(f"[S0] 검사 {len(checks)}개 통과. 레지스터 최대 오차 {max_reg:.2e}. ID 충돌 {len(cdf)}건.")
    print(pd.DataFrame(cov_rows)[["modality", "list_name", "n_fdc", "n_linked_task_features", "n_missing"]].to_string(index=False))


if __name__ == "__main__":
    main()
