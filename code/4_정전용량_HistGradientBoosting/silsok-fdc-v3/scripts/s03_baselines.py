"""S3 — 기준값 후보 B1–B5, 빈판 교차검증, 같은 시료 run 쌍. 라벨을 쓰지 않는다."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silsok_fdc import baselines as B, io  # noqa: E402

STAGE = "s03_baselines"


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    out = io.out_dir(STAGE)
    io.write_run_meta(STAGE, cfg)
    checks: list = []

    rf = pd.read_parquet(io.out_dir("s01_run_features") / "run_features.parquet")
    es = pd.read_parquet(io.out_dir("s02_epochs_states") / "epoch_state.parquet")
    states = pd.read_csv(io.out_dir("s02_epochs_states") / "states.csv")

    ab = B.anchor_baselines(es)
    loo = B.baseline_loo(ab, cfg["baselines"]["local_k"])
    ref = B.baseline_reference_table(states, loo)
    rb = B.run_baselines(es, rf, ref, ab, cfg)
    pairs = B.build_pair_table(es, states, cfg["epochs"]["tau_state_pf"])
    within = B.build_within_run_pairs(es)
    off_same = B.estimate_pair_offsets(pairs, within, es, cfg, scope="same_epoch")
    off_cross = B.estimate_pair_offsets(pairs, within, es, cfg, scope="cross_epoch")
    offsets = pd.concat([off_same, off_cross], ignore_index=True)
    # 같은 조합의 Baseline 레벨 차·비(앵커끼리일 때)를 나란히 둔다: 가산·배율 가설 대조용
    b3 = ref.set_index("state_id").B3
    offsets["baseline_offset_pf"] = offsets.state_s.map(b3) - offsets.state_r.map(b3)
    offsets["baseline_log_ratio"] = np.log(offsets.state_s.map(b3) / offsets.state_r.map(b3))

    n_main_pilot = int(es.run_kind.isin(["MAIN", "PILOT"]).sum())
    io.check(len(rb) == n_main_pilot == 1895, "run 기준값 표 1,895행(본실험 1,884 + 예비 11)", checks)
    io.check(rb.B1.notna().all(), "B1은 모든 run에 있다", checks)
    io.check(len(loo) == len(ab), "빈판 교차검증 표가 앵커 Baseline 수와 일치", checks)
    m_ids = set(es[es.run_kind == "MAIN"].run_id)
    io.check(set(pairs.run_a) | set(pairs.run_b) <= m_ids, "쌍 표의 run이 모두 본실험 run", checks)

    io.write_csv(ref.drop(columns=["lo", "hi"], errors="ignore"), out / "baseline_reference.csv")
    io.write_csv(loo, out / "baseline_loo_residuals.csv")
    io.write_csv(rb, out / "run_baselines.csv")
    rb.to_parquet(out / "run_baselines.parquet", index=False)
    io.write_csv(pairs, out / "pair_table.csv")
    pairs.to_parquet(out / "pair_table.parquet", index=False)
    io.write_csv(within, out / "within_run_pairs.csv")
    within.to_parquet(out / "within_run_pairs.parquet", index=False)
    io.write_csv(offsets, out / "pair_offsets.csv")
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, encoding="utf-8-sig")

    main_rb = rb[rb.run_id.isin(m_ids)]
    print(f"[S3] 앵커 Baseline {len(ab)}개, 교차검증 잔차 {int(loo.res_B3.notna().sum())}개")
    print("  빈판 잔차 로버스트 SD (pF): B3 %.3f | B4 %.3f | 직전 Baseline 하나 %.3f" % (
        B.sigma0(loo.res_B3), B.sigma0(loo.res_B4), B.sigma0(loo.res_prev_single)))
    print("  기준값 가용 run 수(본실험 1,884): " + ", ".join(
        f"{c} {int(main_rb[c].notna().sum())}" for c in ["B1", "B2", "B3", "B4", "B3_cand", "B3_borrow"]))
    print("  쌍:", pairs.pair_kind.value_counts().to_dict(), "| 시료 수", pairs.task_id.nunique(),
          "| run 내 레벨 쌍", len(within), within.run_kind.value_counts().to_dict() if len(within) else {})
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(offsets[["scope", "state_s", "state_r", "n_pairs", "n_tasks", "n_masters", "n_within_run", "offset_pf", "offset_sd_pf",
                   "baseline_offset_pf", "ratio", "usable", "loso_resid_sd_pf", "lomo_resid_sd_pf"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
