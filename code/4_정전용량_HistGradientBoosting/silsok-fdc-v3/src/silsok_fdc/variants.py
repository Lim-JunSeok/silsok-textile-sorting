"""S4 — 전처리 변형 (계획 v3 §5). 라벨을 쓰지 않는다.

변형 = 레벨 추정량 × 기준값 × 변환. 단위가 다르다: V·M 계열은 pF, R 계열은 무차원 비, Z 계열은 로버스트 z.

시료 분할과의 관계(fit_scope):
  none          — run 자신의 프레임만 쓴다.
  baseline_only — 빈판(Baseline) 측정만 추가로 쓴다. 시료 분할과 무관.
  sample_fit    — 시료 측정에서 추정한 통계량·계수를 쓴다(M3·MR3·Z3의 묶음 중앙값·MAD, V5·R5의 쌍 오프셋).
                  모델링 때는 훈련 fold 시료만으로 다시 추정해야 한다(fit_state_stats, estimate_pair_offsets 의 fit_tasks).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# id, 레벨 추정량, 기준값, 변환, 단위, 계열, fit_scope, 역할, 비고
VARIANTS = [
    ("V0-mean", "평균", "B0", "—", "pF", "원시 레벨", "none", "비교", "v2의 V0"),
    ("V0-med", "중앙값", "B0", "—", "pF", "원시 레벨", "none", "비교", ""),
    ("V0-trim10", "10% 절사평균", "B0", "—", "pF", "원시 레벨", "none", "비교", ""),
    ("V0-trim20", "20% 절사평균", "B0", "—", "pF", "원시 레벨", "none", "비교", ""),
    ("V0-seg", "주 묶음 중앙값", "B0", "—", "pF", "원시 레벨", "none", "비교(재현성 기준)", "모든 유효 run에 존재"),
    ("V1", "평균", "B1", "차", "pF", "가산(차)", "baseline_only", "비교", "기록된 ΔC"),
    ("V2", "중앙값", "B2", "차", "pF", "가산(차)", "baseline_only", "비교", "연결 Baseline이 안정·같은 상태일 때"),
    ("V3", "주 묶음 중앙값", "B3", "차", "pF", "가산(차)", "baseline_only", "주 경로(가산)", ""),
    ("V3-loc", "주 묶음 중앙값", "B4", "차", "pF", "가산(차)", "baseline_only", "비교", "시간 국소 기준"),
    ("V3-trim", "주 묶음 절사평균", "B3", "차", "pF", "가산(차)", "baseline_only", "비교", ""),
    ("R1", "평균", "B1", "(C−B)/B", "비", "상대(비)", "baseline_only", "비교", "기록된 ΔC의 상대 변화율(추가)"),
    ("R3", "주 묶음 중앙값", "B3", "(C−B)/B", "비", "상대(비)", "baseline_only", "주 경로(상대)", ""),
    ("R3-loc", "주 묶음 중앙값", "B4", "(C−B)/B", "비", "상대(비)", "baseline_only", "비교", "시간 국소 기준(추가)"),
    ("R3-log", "주 묶음 중앙값", "B3", "ln(C/B)", "로그비", "상대(비)", "baseline_only", "비교", ""),
    ("M3", "주 묶음 중앙값", "구간·상태 시료 중앙값", "차", "pF", "상태 내 표준화", "sample_fit", "상태별 오프셋 탐색",
     "Baseline 없이 상태별 오프셋 제거(추가). 소재와 상태가 겹치면 소재 차이도 지운다"),
    ("MR3", "주 묶음 중앙값", "구간·상태 시료 중앙값", "C/중앙값−1", "비", "상태 내 표준화", "sample_fit", "상태별 상대 변화율 탐색",
     "상태별 배율 제거(추가). 주의는 M3과 같다"),
    ("Z3", "주 묶음 중앙값", "구간·상태 시료 중앙값·MAD", "로버스트 z", "z", "상태 내 표준화", "sample_fit", "상태 제거판",
     "앵커 상태에서는 V3의 z와 같다. 성능은 '상태 제거 후 남는 신호의 하한'으로만 해석"),
    ("V5-pair", "주 묶음 중앙값", "B5(쌍 오프셋)→기준 상태 B3", "차", "pF", "후보 전용", "sample_fit", "후보값 전용", ""),
    ("R5-pair", "주 묶음 중앙값", "B5(쌍 비)→기준 상태 B3", "(C−B)/B", "비", "후보 전용", "sample_fit", "후보값 전용", "(추가)"),
    ("V3-cand", "주 묶음 중앙값", "B3(불안정 run 주 레벨 배정) 또는 차용 앵커", "차", "pF", "후보 전용", "baseline_only", "후보값 전용",
     "등급 C 후보"),
    ("R3-cand", "주 묶음 중앙값", "B3(불안정 run 주 레벨 배정) 또는 차용 앵커", "(C−B)/B", "비", "후보 전용", "baseline_only", "후보값 전용",
     "등급 C 후보"),
]
VARIANT_TABLE = pd.DataFrame(VARIANTS, columns=["variant", "level_estimator", "reference", "transform", "unit",
                                                "family", "fit_scope", "role", "note"])
VARIANT_IDS = VARIANT_TABLE.variant.tolist()
STRICT_STATE_VARIANTS = ["V2", "V3", "V3-loc", "V3-trim", "R3", "R3-loc", "R3-log"]
SAMPLE_FIT_VARIANTS = ["M3", "MR3", "Z3", "V5-pair", "R5-pair"]
G3_ID = "G3"


def a2_condition(df: pd.DataFrame) -> pd.Series:
    """등급 A·B 조건: run이 안정적이고 앵커 상태에 배정됨."""
    return df.is_anchor_state.astype(bool)


def select_a2_runs(runs: pd.DataFrame, rep_ids: set) -> pd.Series:
    """정책 A2: 대표 run이 조건을 만족하면 그대로, 아니면 시간상 가장 이른 조건 충족 run, 없으면 대표 run.

    반환: task_id → run_id.
    """
    r = runs.sort_values("started_at")
    cond = a2_condition(r)
    rep = r[r.run_id.isin(rep_ids)].set_index("task_id")
    first_ok = r[cond].groupby("task_id").run_id.first()
    rep_ok = rep.run_id[a2_condition(rep).to_numpy()]
    out = rep.run_id.copy()
    alt = first_ok[~first_ok.index.isin(rep_ok.index)]
    out.loc[alt.index] = alt
    return out


def fit_state_stats(runs: pd.DataFrame, a2_run_ids: set, cfg: dict, fit_tasks: set | None = None) -> pd.DataFrame:
    """(구간, 상태) 묶음의 V0-seg 중앙값과 MAD. 각 task_id의 정책 A2 run 하나만 넣는다.

    fit_tasks: 추정에 쓸 task_id 집합. 모델링 때는 훈련 fold 시료만 넣는다. None이면 전체(탐색·보고용).
    """
    vc = cfg["variants"]
    d = runs[runs.run_id.isin(a2_run_ids) & runs.state_id.notna() & (runs.run_stable == 1)]
    if fit_tasks is not None:
        d = d[d.task_id.isin(fit_tasks)]
    rows = []
    for sid, g in d.groupby("state_id"):
        med = float(np.median(g.main_median))
        mad = float(np.median(np.abs(g.main_median - med)))
        n, nm = len(g), g.master_id.nunique()
        rows.append({"state_id": sid, "hw_epoch": g.hw_epoch.iloc[0], "group_median": med, "group_mad": mad,
                     "group_scale": 1.4826 * mad, "n_samples": n, "n_masters": nm,
                     "group_ok": bool(n >= vc["z3_min_samples"] and nm >= vc["z3_min_masters"] and mad > 0)})
    return pd.DataFrame(rows, columns=["state_id", "hw_epoch", "group_median", "group_mad", "group_scale",
                                       "n_samples", "n_masters", "group_ok"])


def compute_variants(runs: pd.DataFrame, rb: pd.DataFrame, state_stats: pd.DataFrame, offsets: pd.DataFrame,
                     ref_b3: pd.Series, sigma_borrow: float = np.nan) -> pd.DataFrame:
    """본실험 run 표에 변형 값을 붙인다.

    runs: S1 특징 + S2 구간·상태(run 단위). rb: S3 run 기준값. state_stats: fit_state_stats 결과.
    offsets: estimate_pair_offsets(scope="same_epoch") 결과. ref_b3: state_id → B3.
    """
    d = runs.merge(rb, on="run_id", how="left")
    valid = d.n_valid > 0
    stable = d.run_stable == 1
    strict_anchor = d.is_anchor_state.astype(bool)
    out = d[["run_id"]].copy()
    C = d.main_median
    out["V0-mean"], out["V0-med"] = d.mean_raw, d.median_raw
    out["V0-trim10"], out["V0-trim20"], out["V0-seg"] = d.trim10, d.trim20, d.main_median
    out["V1"] = d.mean_raw - d.B1
    out["R1"] = (d.mean_raw - d.B1) / d.B1
    out["V2"] = d.median_raw - d.B2
    out["V3"] = np.where(strict_anchor, C - d.B3, np.nan)
    out["V3-loc"] = np.where(strict_anchor, C - d.B4, np.nan)
    out["V3-trim"] = np.where(strict_anchor, d.main_trim10 - d.B3, np.nan)
    out["R3"] = np.where(strict_anchor, (C - d.B3) / d.B3, np.nan)
    out["R3-loc"] = np.where(strict_anchor, (C - d.B4) / d.B4, np.nan)
    out["R3-log"] = np.where(strict_anchor, np.log(C / d.B3), np.nan)

    # 결측 사유
    base_reason = np.select(
        [~valid, ~stable, d.state_method == "ambiguous", d.state_method == "none",
         d.state_method == "unanchored_cluster"],
        ["no_valid_frames", "unstable_run", "ambiguous_state", "no_anchor", "unanchored_state"], default="")
    out["V3_missing_reason"] = base_reason
    out["V3-loc_missing_reason"] = np.where((base_reason == "") & d.B4.isna(), "no_local_baseline", base_reason)
    out["V2_missing_reason"] = np.where(~valid, "no_valid_frames", np.where(d.B2.isna(), d.B2_reason.fillna("no_linked_baseline"), ""))

    # 상태 내 표준화 (시료 추정 통계량)
    ss = state_stats.set_index("state_id") if len(state_stats) else pd.DataFrame(
        columns=["group_median", "group_scale", "group_ok"])
    gm = d.state_id.map(ss.group_median) if len(ss) else pd.Series(np.nan, index=d.index)
    gs = d.state_id.map(ss.group_scale) if len(ss) else pd.Series(np.nan, index=d.index)
    gok = d.state_id.map(ss.group_ok).fillna(False).astype(bool) if len(ss) else pd.Series(False, index=d.index)
    use = stable & d.state_id.notna() & gok
    out["M3"] = np.where(use, C - gm, np.nan)
    out["MR3"] = np.where(use, C / gm - 1.0, np.nan)
    out["Z3"] = np.where(use, (C - gm) / gs, np.nan)
    out["Z3_missing_reason"] = np.select(
        [~valid, ~stable, d.state_id.isna(), ~gok], ["no_valid_frames", "unstable_run", "no_state", "z3_group_too_small"],
        default="")

    # B5: 쌍 오프셋으로 기준 상태로 옮긴다 (후보 전용)
    o = offsets[(offsets.scope == "same_epoch") & offsets.usable] if len(offsets) else offsets
    off = o.set_index("state_s") if len(o) else pd.DataFrame(columns=["state_r", "offset_pf", "log_ratio", "offset_sd_pf", "log_ratio_sd"])
    ref_states = set(o.state_r) if len(o) else set()
    s_in = d.state_id.isin(off.index) & stable
    r_state = d.state_id.map(off.state_r) if len(off) else pd.Series(np.nan, index=d.index)
    b3_r = r_state.map(ref_b3)
    v5 = np.where(s_in, C - d.state_id.map(off.offset_pf) - b3_r, np.nan)
    r5 = np.where(s_in, C / np.exp(d.state_id.map(off.log_ratio).astype(float)) / b3_r - 1.0, np.nan)
    is_ref = d.state_id.isin(ref_states) & strict_anchor
    out["V5-pair"] = np.where(is_ref, out["V3"], v5)
    out["R5-pair"] = np.where(is_ref, out["R3"], r5)
    out["V5_source"] = np.where(is_ref, "reference_state", np.where(s_in, "pair_offset", ""))
    out["V5_sigma_offset_pf"] = np.where(s_in, d.state_id.map(off.offset_sd_pf), np.where(is_ref, 0.0, np.nan))
    out["R5_sigma_offset_rel"] = np.where(s_in, d.state_id.map(off.log_ratio_sd), np.where(is_ref, 0.0, np.nan))
    out["V5_missing_reason"] = np.select([~valid, ~stable, ~(s_in | is_ref)],
                                         ["no_valid_frames", "unstable_run", "no_pair_offset"], default="")

    # 후보값: (1) 불안정 run의 주 레벨이 같은 구간 앵커에 배정된 경우 (2) 다른 구간 앵커 차용
    own = valid & ~strict_anchor & d.B3_cand.notna()
    bor = valid & ~strict_anchor & d.B3_cand.isna() & d.B3_borrow.notna()
    bc = np.where(own, d.B3_cand, np.where(bor, d.B3_borrow, np.nan))
    out["V3-cand"] = np.where(own | bor, C - bc, np.nan)
    out["R3-cand"] = np.where(own | bor, (C - bc) / bc, np.nan)
    out["cand_source"] = np.where(own, "unstable_main_level", np.where(bor, "borrowed_anchor", ""))
    out["cand_B"] = bc
    # 후보의 추가 불확실성(pF): 불안정 run은 주 묶음 산포, 차용은 인접 구간 앵커 간 차이의 로버스트 SD
    out["cand_sigma_extra_pf"] = np.where(own, 1.4826 * d.main_mad, np.where(bor, sigma_borrow, np.nan))
    return out


def variant_units() -> dict:
    return VARIANT_TABLE.set_index("variant").unit.to_dict()
