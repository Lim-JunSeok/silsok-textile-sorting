"""S5 — 시료 단위 집계 (정확히 1,748행). 엄격판과 후보 포함판. 라벨을 쓰지 않는다."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silsok_fdc import aggregate as A, io, variants as V  # noqa: E402

STAGE = "s05_sample_table"


def column_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    vt = V.VARIANT_TABLE.set_index("variant")
    rows = []
    for c in df.columns:
        base = c.split("__")[0]
        if base in vt.index:
            pol = c.split("__")[1] if "__" in c else "A2"
            rows.append({"column": c, "group": "변형 값", "unit": vt.at[base, "unit"], "fit_scope": vt.at[base, "fit_scope"],
                         "description": f"{vt.at[base, 'level_estimator']} / 기준 {vt.at[base, 'reference']} / {vt.at[base, 'transform']} (정책 {pol})"})
        elif c == "G3":
            rows.append({"column": c, "group": "변형 값", "unit": "pF", "fit_scope": "sample_fit",
                         "description": "감도 보정. S6에서 식별될 때만 채운다"})
        elif c.startswith("sigma_repeat") or c in ("sigma_ref_pF", "conf_cont", "sigma_total_pF", "sigma_total_rel"):
            rows.append({"column": c, "group": "불확실성·신뢰도", "unit": "pF" if c.endswith("pF") else ("비" if c.endswith("rel") else ""),
                         "fit_scope": "sample_fit",
                         "description": "같은 시료·같은 상태 재측정 쌍에서 추정한 재현성에 의존. 재측정이 이상 시료에 편중되어 과대 추정일 수 있다. 모델링 때 훈련 fold에서 다시 추정"})
        elif c.startswith("sigma_baseline"):
            rows.append({"column": c, "group": "불확실성·신뢰도", "unit": "pF" if c.endswith("pF") else "비", "fit_scope": "baseline_only",
                         "description": "S3 빈판 교차검증 잔차의 로버스트 SD"})
        elif c.startswith("candidate_") or c in ("n_candidates",):
            rows.append({"column": c, "group": "후보값(등급 C)", "unit": "", "fit_scope": "baseline_only 또는 sample_fit(pair_offset)",
                         "description": "근거가 약한 후보값. 주 경로에 쓰지 않는다"})
        elif c.startswith("f_"):
            rows.append({"column": c, "group": "S1 산포·불연속·시간 특징", "unit": "", "fit_scope": "none",
                         "description": "정책 A2 run의 S1 특징. 역할은 feature_roles.csv 참조"})
        elif c.startswith("orig_") or c.startswith("rep_") or c == "representative_run_id":
            rows.append({"column": c, "group": "원본 값", "unit": "", "fit_scope": "none", "description": "원본 summary 값(대표 run)"})
        else:
            rows.append({"column": c, "group": "메타·선택", "unit": "", "fit_scope": "none", "description": ""})
    return pd.DataFrame(rows)


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    out = io.out_dir(STAGE)
    io.write_run_meta(STAGE, cfg)
    checks: list = []
    exp = cfg["input"]["expect"]

    sl = io.load_cached("sample_list")
    an = io.load_cached("analysis_summary")
    rv = pd.read_parquet(io.out_dir("s04_variants") / "run_variants.parquet")
    pv = pd.read_parquet(io.out_dir("s04_variants") / "pair_variant_diffs.parquet")
    ref = pd.read_csv(io.out_dir("s03_baselines") / "baseline_reference.csv")

    strict, cand, unresolved, meta, cand_all = A.build_sample_tables(sl, an, rv, pv, ref, cfg)

    for name, df in (("엄격판", strict), ("후보 포함판", cand)):
        io.check(len(df) == exp["samples"], f"{name} 정확히 1,748행", checks)
        io.check(df.task_id.is_unique and set(df.task_id) == set(sl.task_id), f"{name} task_id가 sample_list와 일치", checks)
        io.check(df["V0-seg"].notna().all(), f"{name}: 원시 레벨(V0-seg)은 모든 시료에 있다", checks)
        io.check(df[["orig_mean_pF", "orig_delta_c_pF", "run_A1"]].notna().all().all(), f"{name}: 원본 값 열이 모두 있다", checks)
    g = strict.grade.value_counts().to_dict()
    io.check(sum(g.values()) == exp["samples"], f"등급 합계 1,748 (A {g.get('A', 0)} / B {g.get('B', 0)} / C {g.get('C', 0)})", checks)
    io.check(strict.loc[strict.grade == "C", ["V3", "R3"]].isna().all().all(), "엄격판: 등급 C의 주 경로 특징은 결측", checks)
    io.check(strict.loc[strict.grade != "C", ["V3", "R3"]].notna().all().all(), "엄격판: 등급 A·B의 주 경로 특징은 모두 있다", checks)
    io.check((strict.run_A1 == strict.representative_run_id).all(), "A1 = 기록된 대표 run", checks)
    io.check(len(unresolved) == g.get("C", 0), "unresolved_samples 행 수 = 등급 C", checks)
    same = (strict.loc[strict.grade != "C", ["V3", "R3"]].to_numpy() == cand.loc[cand.grade != "C", ["V3", "R3"]].to_numpy()).all()
    io.check(bool(same), "등급 A·B의 값은 두 판에서 같다", checks)

    io.write_csv(strict, out / "sample_features_strict.csv")
    io.write_csv(cand, out / "sample_features_candidate.csv")
    strict.to_parquet(out / "sample_features_strict.parquet", index=False)
    cand.to_parquet(out / "sample_features_candidate.parquet", index=False)
    io.write_csv(unresolved, out / "unresolved_samples.csv")
    io.write_csv(cand_all.drop(columns="prio"), out / "candidate_values_all_runs.csv")
    io.write_csv(column_dictionary(strict), out / "column_dictionary.csv")
    with open(out / "uncertainty_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=float)

    # 요약표: 등급 × 목록, 판별 활용률
    grade_tab = pd.crosstab(strict.list_name, strict.grade, margins=True)
    grade_tab.to_csv(out / "grade_by_list.csv", encoding="utf-8-sig")
    ids = [v for v in V.VARIANT_IDS if v not in ("V3-cand", "R3-cand")]
    util = pd.DataFrame({
        "variant": ids,
        "n_strict": [int(strict[v].notna().sum()) for v in ids],
        "pct_strict": [100 * strict[v].notna().mean() for v in ids],
        "n_candidate": [int(cand[v].notna().sum()) for v in ids],
        "pct_candidate": [100 * cand[v].notna().mean() for v in ids],
        "n_strict_swatch": [int(strict.loc[strict.list_name == "SWATCH", v].notna().sum()) for v in ids],
        "n_strict_garment": [int(strict.loc[strict.list_name == "GARMENT", v].notna().sum()) for v in ids],
        "n_candidate_swatch": [int(cand.loc[cand.list_name == "SWATCH", v].notna().sum()) for v in ids],
        "n_candidate_garment": [int(cand.loc[cand.list_name == "GARMENT", v].notna().sum()) for v in ids],
    }).merge(V.VARIANT_TABLE[["variant", "unit", "family", "fit_scope", "role"]], on="variant")
    io.write_csv(util, out / "variant_utilization_samples.csv")
    vs = cand.value_source.value_counts().rename_axis("value_source").reset_index(name="n")
    io.write_csv(vs, out / "candidate_value_sources.csv")
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, encoding="utf-8-sig")

    print(f"[S5] 엄격판·후보 포함판 각 {len(strict)}행. 등급 A {g.get('A', 0)} / B {g.get('B', 0)} / C {g.get('C', 0)} (검토 1,416 / 44 / 288)")
    print(grade_tab.to_string())
    print("  후보 포함판 값 출처:", dict(zip(vs.value_source, vs.n)))
    print("  미확정 사유:", unresolved.unresolved_reason.value_counts().to_dict())
    print("  sigma_repeat(pF):", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta["sigma_repeat_V0seg_pF"].items()})
    print("  sigma_repeat(R3, 비):", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in meta["sigma_repeat_R3_rel"].items()})
    print(f"  sigma_ref {meta['sigma_ref_pF']:.3f} pF | conf_step 분포 {strict.conf_step.value_counts().to_dict()} / 후보판 {cand.conf_step.value_counts().to_dict()}")
    print(util[["variant", "n_strict", "n_candidate"]].T.to_string(header=False))


if __name__ == "__main__":
    main()
