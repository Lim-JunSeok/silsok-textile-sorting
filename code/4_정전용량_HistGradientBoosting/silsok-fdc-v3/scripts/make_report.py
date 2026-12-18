"""S0–S6 결과 보고서(REPORT_S0_S6.md)를 산출물에서 만든다. 라벨을 쓰지 않는다."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silsok_fdc import io  # noqa: E402


def md(df, fmt=None, index=False):
    fmt = fmt or {}
    if index:
        df = df.reset_index()
    def cell(c, v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        if isinstance(v, (bool, np.bool_)):
            return "예" if v else "아니오"
        if c in fmt:
            return fmt[c].format(v)
        if isinstance(v, (float, np.floating)):
            return f"{v:.3g}"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v).replace("|", "/")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(cell(c, v) for c, v in zip(df.columns, r)) + " |")
    return "\n".join(lines)


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    o = io.ROOT / "outputs"
    s0, s1, s2, s3, s4, s5, s6 = (o / x for x in ("s00_freeze_inputs", "s01_run_features", "s02_epochs_states", "s03_baselines",
                                                 "s04_variants", "s05_sample_table", "s06_validity"))
    man = json.loads((s0 / "input_manifest.json").read_text(encoding="utf-8"))
    rf = pd.read_parquet(s1 / "run_features.parquet")
    es = pd.read_parquet(s2 / "epoch_state.parquet")
    states = pd.read_csv(s2 / "states.csv")
    sens = pd.read_csv(s2 / "state_sensitivity.csv")
    eps = pd.read_csv(s2 / "epoch_summary.csv")
    pairs = pd.read_parquet(s3 / "pair_table.parquet")
    within = pd.read_parquet(s3 / "within_run_pairs.parquet")
    offs = pd.read_csv(s3 / "pair_offsets.csv")
    rv = pd.read_parquet(s4 / "run_variants.parquet")
    vdef = pd.read_csv(s4 / "variant_definitions.csv")
    strict = pd.read_parquet(s5 / "sample_features_strict.parquet")
    cand = pd.read_parquet(s5 / "sample_features_candidate.parquet")
    util = pd.read_csv(s5 / "variant_utilization_samples.csv")
    unres = pd.read_csv(s5 / "unresolved_samples.csv")
    um = json.loads((s5 / "uncertainty_meta.json").read_text(encoding="utf-8"))
    t1 = pd.read_csv(s6 / "t1_baseline_residuals.csv")
    t1b = pd.read_csv(s6 / "t1_by_level_band.csv")
    infl = pd.read_csv(s6 / "t1_variance_inflation_by_state.csv")
    vs = pd.read_csv(s6 / "variant_summary.csv")
    rep = pd.read_csv(s6 / "validity_report.csv")
    comb = pd.read_csv(s6 / "state_pair_comparability.csv")
    t4 = pd.read_csv(s6 / "t4_cases.csv")
    t5 = pd.read_csv(s6 / "t5_blank_effect.csv")
    t7 = pd.read_csv(s6 / "t7_additive_vs_relative.csv")
    gain = pd.read_csv(s6 / "gain_estimates.csv")
    imp = pd.read_csv(s6 / "remeasure_deviation_improvement.csv")
    fr = pd.read_csv(s6 / "feature_roles.csv")
    dec = json.loads((s6 / "path_decision.json").read_text(encoding="utf-8"))
    svl = json.loads((s6 / "spread_vs_level_meta.json").read_text(encoding="utf-8"))
    cov = pd.read_csv(s0 / "modality_coverage.csv")

    m = es[es.run_kind == "MAIN"]
    g = strict.grade.value_counts()
    gl = pd.crosstab(strict.list_name, strict.grade, margins=True, margins_name="합계")
    src = cand.value_source.value_counts()
    sigV, sigR = dec["per_unit"]["sigma_repeat_pF"], dec["per_unit"]["sigma_repeat_rel"]
    v = vs.set_index("variant")
    t1i = t1.set_index("baseline")
    r_ = lambda var, test, scope=None: rep[(rep.variant == var) & (rep.test == test) & ((rep.scope == scope) if scope else True)].iloc[0]
    v3t3 = r_("V3", "T3", "같은 구간·다른 상태 쌍"); r3t3 = r_("R3", "T3", "같은 구간·다른 상태 쌍")
    n_multi = int((m.n_levels > 1).sum())
    ref_sens = sens[sens.is_primary].iloc[0]
    b5 = offs[(offs.scope == "same_epoch")]
    L = []
    A = L.append
    A("# SILSOK FDC1004 유전율 전처리 S0–S6 실행 결과 보고")
    A("")
    A(f"작성일 2026-12-12 · 입력 `SILSOK_FDC_DATA_20261212_이현석_2.zip` (SHA-256 `{man['zip']['sha256'][:8]}…{man['zip']['sha256'][-7:]}`) · 계획 v3와 구현 지침에 따라 실행")
    A("이 보고서는 `scripts/make_report.py`가 산출물에서 만든다. S0–S6은 소재 라벨을 읽지 않았고, S7 이후 모델링은 실행하지 않았다.")
    A("")
    A("## 1. 요약")
    A("")
    A(f"1. **보존**: 시료 1,748개와 원시 기록(프레임 204,080 / run 2,048)을 모두 유지했다. 원본 ZIP은 읽기만 했고 해시가 실행 전후 같다. 엄격판과 후보 포함판 시료표는 각각 정확히 1,748행이다.")
    A(f"2. **커버리지**: 등급 A {g.get('A', 0):,} / B {g.get('B', 0):,} / C {g.get('C', 0):,}. 주 경로 값(V3·R3)이 있는 시료는 엄격판 {int((strict.V3.notna()).sum()):,}개({100 * strict.V3.notna().mean():.1f}%), 후보 포함판 {int(cand.V3.notna().sum()):,}개({100 * cand.V3.notna().mean():.1f}%)다. 원시 레벨(V0 계열)은 1,748개 전부에 있다.")
    A(f"3. **기록된 ΔC(V1)는 쓰기 어렵다**: 실제 연결된 Baseline의 오차(로버스트 SD {t1i.at['B1(기록값−B3)', 'sigma_baseline_pF']:.2f} pF, 1 pF 넘게 어긋난 run {100 * t1i.at['B1(기록값−B3)', 'share_gt_1pF']:.0f}%)가 같은 상태 재측정 재현성({sigV:.2f} pF)보다 크다(T1 미통과). 차감하면 상태 안 원단 간 SD가 중앙값 {r_('V1', 'T1b(보조)').value:.1f}배로 커지고, 원단별 ΔC는 Baseline 값과 상관 {infl.corr_master_V1_vs_B1.max():.2f} ~ {infl.corr_master_V1_vs_B1.min():.2f}로 움직인다.")
    A(f"4. **구간·상태 기준 차감(V3)**: 같은 시료를 다른 상태에서 잰 값의 차이를 {r_('V0-seg', 'T3', '같은 구간·다른 상태 쌍').value:.1f} pF에서 {v3t3.value:.2f} pF로 줄였다(개선율 {imp[(imp.variant == 'V3') & (imp.pair_group == '같은 구간·다른 상태')].improvement_pct_vs_raw.iloc[0]:.1f}%). T1·T2·T3·T4를 통과했지만 여유가 없다: 기준값 오차가 재현성의 {dec['per_unit']['T1_ratio_B3_pF']:.2f}배이고, T3는 쌍 {int(v3t3.n)}개(한 상태 조합)에서 재현성의 {v3t3.ratio:.2f}배(기준 2배)이며 95% 구간 상한은 기준을 넘는다.")
    A(f"5. **상대 변화율(R3)**: 자기 단위의 재현성으로 평가하면 T1(비율 {dec['per_unit']['T1_ratio_B3_rel']:.2f}), T3(재현성의 {r3t3.ratio:.1f}배), T4를 통과하지 못했다. 다만 가산과 상대의 차이는 부트스트랩 구간이 0을 포함해 **구분 불가**(T7)다. 계획 §12에 따라 V3와 R3를 모두 유지하되, R3는 상태 안에서만 의미가 있는 값으로 표시했다.")
    A(f"6. **감도 보정(G3)은 식별 불가**: 세 추정(Baseline 레벨 비, 쌍 기울기, 원단 내 산포 비)이 함께 얻어지는 상태 조합이 없다. 같은 원단 안 산포는 레벨에 따라 커진다(로그–로그 기울기 {svl['loglog_slope']:.2f}, 95% {svl['loglog_slope_lo']:.2f}–{svl['loglog_slope_hi']:.2f}). G3 열은 전부 결측으로 두었다.")
    A(f"7. **신호 크기**: 주 경로에서 MASTER_ID 간 SD ÷ 재현성(T6)의 상태별 중앙값은 V3 {v.at['V3', 'T6_snr_median']:.2f}, R3 {v.at['R3', 'T6_snr_median']:.2f}다. 원단 사이의 차이가 같은 시료를 다시 올렸을 때의 흔들림과 같은 크기다. 재측정이 이상 시료에 치우쳐 재현성이 과대 추정됐을 수 있다.")
    A(f"8. **특징 분류**: 산포 특징 6개는 `instrument`(소재 모델 입력에서 제외), `material_candidate`는 없다. 레벨 특징은 `mixed`다.")
    A(f"9. **주 경로**: 변경 없음(V3, R3 · 정책 A2 · 엄격판). 설정 파일은 바꾸지 않았다. **S7 진행에는 승인이 필요하다**(12절).")
    A("")
    A("## 2. 입력과 무결성 (S0)")
    A("")
    A(md(pd.DataFrame([
        ["ZIP SHA-256", "설정값과 일치"], ["ZIP 안 파일 대 manifest", f"{man['manifest_files']:,}개 전부 일치"],
        ["시료 / 스와치 / 의류", "1,748 / 1,678 / 70 (MASTER_ID 52, 의류 14벌)"],
        ["본실험 run / Baseline / 예비", "1,884 / 153 / 11"], ["프레임 / 유효 REPEAT", "204,080 / 202,995"],
        ["레지스터 복원 최대 오차", f"{man['register_max_abs_err_pF']:.1e} pF"],
        ["요약값 대 원시 프레임(평균·SD)", f"최대 차 {max(max(d.values()) for d in man['summary_vs_raw_max_abs_diff'].values()):.1e}"],
        ["ID 충돌(마스터·의류 엑셀 대 sample_list)", f"{man['id_conflicts']}건"],
        ["검사", f"{len(man['checks'])}개 모두 통과"]], columns=["항목", "결과"])))
    A("")
    A("모달리티 연결: " + "; ".join(f"{r.modality} {r.list_name} {int(r.n_linked_task_features)}/{int(r.n_fdc)}" for r in cov.itertuples() if r.n_fdc) + ". 분광은 `color_id = sample_id`로 1,748개가 모두 연결되고 측정 시각·Calibration 열이 있다. 현미경 특징 파일은 받지 못해 점검하지 못했다. 유전율 S0–S6은 다른 모달리티 없이 진행했다.")
    A("라벨 격리: 로더가 라벨 열 " + ", ".join(f"`{c}`" for c in man["label_columns_removed"]) + "을 제거한다. 캐시와 모든 산출물에 이 열이 없음을 테스트로 확인했다.")
    A("")
    A("## 3. run 특징과 계측 구간·상태 (S1–S2)")
    A("")
    A(f"- 유효 프레임이 없는 run은 본실험 3개, Baseline 10개다(행은 유지, 사유 기록). 구현 지침의 'Baseline 11개'와 다르다: 원본 `n_valid=0`인 Baseline은 10개다.")
    A(f"- 본실험 run 1,884개 중 레벨 묶음이 둘 이상인 run {n_multi}개, `run_stable=1` {int((m.run_stable == 1).sum()):,}개, 불안정 {int((m.run_stable == 0).sum())}개.")
    A(f"- 계측 구간 {es.hw_epoch.nunique()}개, 앵커 상태 {int((states.state_kind == 'anchor').sum())}개, 비앵커 상태 {int((states.state_kind == 'unanchored').sum())}개. 상태는 구간마다 따로 정의했다.")
    sm = m.state_method.value_counts()
    A("- 본실험 run의 상태 판정: " + ", ".join(f"`{k}` {int(n):,}" for k, n in sm.items()) + ".")
    A(f"- 검토 수치 대조: FIXED 스와치 대표 run 중 안정·앵커 배정 {int(ref_sens.n_rep_fixed_swatch_condition_met):,}개(검토 1,226, ±5% 안).")
    A("")
    A("![연대기](figures/fig_s2_chronology.png)")
    A("")
    A("임계값 민감도(27개 조합): 주 설정에서 조건(안정·앵커)을 만족한 본실험 run은 "
      f"{int(ref_sens.n_main_runs_condition_met):,}개다. `tau_state`를 1.0으로 낮추면 {int(sens[sens.tau_state_pf == 1.0].n_main_runs_condition_met.min()):,}–{int(sens[sens.tau_state_pf == 1.0].n_main_runs_condition_met.max()):,}개로 줄고(약 300개 변동), "
      f"1.5와 2.0은 같으며, `w_assign`·`tau_jump`의 영향은 {int(sens[sens.tau_state_pf >= 1.5].n_main_runs_changed_vs_primary.max())}개 이하다. 전체 표는 `state_sensitivity.csv`.")
    A("")
    A("구간별 확대도: `figures/fig_s2_epoch_zoom.png`.")
    A("")
    A("## 4. 기준값 후보와 빈판 교차검증 (S3, T1)")
    A("")
    A(f"재현성 기준: 같은 시료·같은 상태 안정 쌍 {um['sigma_repeat_V0seg_pF']['n_pooled']}개에서 `sigma_repeat` = {sigV:.3f} pF(pF 계열), {sigR:.4f}(상대 계열, 같은 쌍의 |차| ÷ 평균 레벨). 단위가 다른 두 계열을 각자의 기준으로 평가했다.")
    A("")
    t1s = t1[["baseline", "n", "sigma_baseline_pF", "ratio_pF", "passed_pF", "sigma_baseline_rel", "ratio_rel", "passed_rel", "share_gt_1pF", "method"]].copy()
    t1s.columns = ["기준값", "n", "σ_baseline (pF)", "÷σ_repeat", "통과(pF)", "σ_baseline (비)", "÷σ_repeat(비)", "통과(비)", "1 pF 초과 비율", "계산 방법"]
    A(md(t1s, {"σ_baseline (pF)": "{:.3f}", "÷σ_repeat": "{:.2f}", "σ_baseline (비)": "{:.4f}", "÷σ_repeat(비)": "{:.2f}", "1 pF 초과 비율": "{:.1%}"}))
    A("")
    tb = t1b.copy(); tb.columns = ["레벨대(앵커 중심 삼분위)", "잔차 수", "σ B3", "σ B4", "σ 직전 하나", "σ_repeat (pF)", "B3 통과", "B4 통과"]
    A(md(tb, {c: "{:.3f}" for c in ["σ B3", "σ B4", "σ 직전 하나", "σ_repeat (pF)"]}))
    A("")
    A("- B3·B4는 풀 기준으로 통과한다. 낮은 레벨대에서는 시료 재현성(0.055 pF)이 매우 좋아 두 기준값 모두 그보다 나쁘다. 이 레벨대에서 상태·구간을 넘는 비교는 기준값 오차가 지배한다.")
    A("- B3는 한 구간·상태 안에서 상수이므로 상태 안 시료 간 비교에는 오차를 더하지 않는다. B3의 오차는 상태·구간 사이의 공통 어긋남으로만 나타난다.")
    A(f"- B4(시간 국소)는 빈판끼리는 잘 맞지만(σ {t1i.at['B4', 'sigma_baseline_pF']:.3f}), 시료에 적용하면 상태 안 원단 간 SD가 최대 {r_('V3-loc', 'T1b(보조)').ci_hi:.1f}배가 된다(아래 그림). 시료 레벨이 Baseline의 흔들림을 따라가지 않기 때문이다. T1은 통과지만 이 점 때문에 주 경로로 올리지 않았다.")
    A("")
    A("![T1](figures/fig05_t1_baseline_error.png)")
    A("")
    i2 = infl[["state_id", "n", "n_masters", "master_sd_V0-seg", "master_sd_V1", "master_sd_V2", "master_sd_V3-loc", "corr_master_V1_vs_B1", "corr_master_V0seg_vs_B1"]].copy()
    i2.columns = ["상태", "시료", "원단", "원단 간 SD: V0-seg(=V3)", "V1", "V2", "V3-loc", "상관(원단 V1, Baseline)", "상관(원단 V0-seg, Baseline)"]
    A(md(i2, {c: "{:.3f}" for c in i2.columns[3:7]} | {c: "{:.2f}" for c in i2.columns[7:]}))
    A("")
    A("### 같은 시료의 재측정 기록")
    A("")
    pk = pairs.groupby("pair_kind").agg(쌍=("task_id", "size"), 시료=("task_id", "nunique"), 원단=("master_id", "nunique"), 둘다안정=("both_stable", "sum")).reset_index()
    pk["pair_kind"] = pk.pair_kind.map({"same_state": "같은 구간·같은 상태", "cross_state_same_epoch": "같은 구간·다른 상태", "cross_epoch_similar_level": "다른 구간·비슷한 레벨",
                                        "cross_epoch_diff_level": "다른 구간·다른 레벨", "unresolved": "한쪽 이상 상태 미확정"})
    A(md(pk.rename(columns={"pair_kind": "쌍 종류", "둘다안정": "둘 다 안정"})))
    A("")
    A(f"재측정이 있는 시료 {pairs.task_id.nunique()}개의 모든 run 쌍 {len(pairs)}개를 `pair_table.csv`에 두었다. 한 run 안에서 레벨이 바뀐 기록 {len(within)}쌍(`within_run_pairs.csv`)도 같은 시료의 교차 상태 근거로 B5 추정에 함께 썼다. 상태 미확정 쌍은 후보 상태(`pair_kind_cand`)로 한 번 더 평가했다.")
    A("")
    A("### B5: 쌍 오프셋(후보 전용)")
    A("")
    b5s = b5[["state_s", "state_r", "n_pairs", "n_tasks", "n_masters", "offset_pf", "offset_sd_pf", "baseline_offset_pf", "ratio", "usable", "loso_resid_sd_pf", "lomo_resid_sd_pf"]].copy()
    b5s.columns = ["상태 s", "기준 상태 r", "쌍", "시료", "원단", "오프셋 (pF)", "오프셋 SD", "Baseline 레벨 차", "레벨 비", "사용 가능(≥5쌍)", "시료 제외 잔차 SD", "원단 제외 잔차 SD"]
    A(md(b5s, {c: "{:.3f}" for c in ["오프셋 (pF)", "오프셋 SD", "Baseline 레벨 차", "레벨 비", "시료 제외 잔차 SD", "원단 제외 잔차 SD"]}))
    A("")
    A(f"사용 가능한 조합은 3개다. 시료 하나를 빼고 추정한 잔차 SD는 0.39–1.22 pF로, E032-U1은 `2 × sigma_repeat`({2 * sigV:.2f} pF)를 넘는다. 세 조합 중 둘은 원단이 하나뿐이라 원단 제외 검증을 할 수 없다. 계획대로 B5는 후보 열에만 두었다(conf ≤ 0.3).")
    A("")
    A("## 5. 전처리 변형과 데이터 활용률 (S4–S5)")
    A("")
    u2 = util.merge(vs[["variant", "T1", "T2", "T3", "T4", "T5"]], on="variant", how="left")[["variant", "unit", "family", "fit_scope", "role", "n_strict", "pct_strict", "n_candidate", "pct_candidate", "n_strict_swatch", "n_strict_garment"]]
    u2.columns = ["변형", "단위", "계열", "추정 범위", "역할", "엄격판 시료", "%", "후보 포함판 시료", "% ", "스와치(엄격)", "의류(엄격)"]
    A(md(u2, {"%": "{:.1f}", "% ": "{:.1f}"}))
    A("")
    A("![활용률](figures/fig04_utilization.png)")
    A("")
    A("- 추정 범위 `baseline_only`는 빈판 측정만 쓰므로 시료 분할과 무관하다. `sample_fit`(M3·MR3·Z3의 상태별 중앙값·MAD, V5·R5의 쌍 오프셋, `sigma_repeat`·`conf_cont`)은 시료에서 추정한다. 이번 표의 값은 전체 시료로 맞춘 탐색용이며, **모델링 때는 훈련 fold 시료만으로 다시 계산한다**(`silsok_fdc/foldsafe.py`, `tests/test_no_leak.py`로 확인).")
    A("- 계산할 수 없는 값은 결측으로 두고 사유를 남겼다. V3 결측 사유(run 기준): " + ", ".join(f"`{k}` {n}" for k, n in rv.V3_missing_reason[rv.V3_missing_reason != ""].value_counts().items()) + ".")
    A("- 계획에 없던 추가 변형: R1, R3-loc(상대 변화율의 기준값 비교), M3·MR3(Baseline 없이 상태별 오프셋·배율 제거), R5-pair, V3-cand·R3-cand. Z3는 비앵커 상태에도 계산했다(앵커 상태에서는 V3의 z와 같다).")
    A("")
    A("### 시료표: 등급과 두 가지 판")
    A("")
    A(md(gl.reset_index().rename(columns={"list_name": "목록"})))
    A("")
    A("![등급](figures/fig09_grades.png)")
    A("")
    A(f"- 정책 A2(주 정책): 대표 run이 조건(안정·앵커 상태)을 만족하면 그대로(A), 아니면 가장 이른 조건 충족 run(B), 없으면 대표 run 유지(C). A1(기록된 대표 run), A3(마지막 PASS), A4(조건 충족 run 전체의 중앙값)의 선택 run과 주요 변형 값도 열로 두었다.")
    A(f"- 등급 C {g.get('C', 0)}개의 사유: " + ", ".join(f"`{k}` {n}" for k, n in unres.unresolved_reason.value_counts().items()) + ".")
    A("- 후보 포함판의 값 출처: " + ", ".join(f"{k} {int(n):,}" for k, n in src.items()) + f". 후보가 없는 {int(src.get('none', 0))}개도 삭제하지 않았다(원시 레벨은 있음).")
    A("- 후보값 우선순위(고정): 같은 구간 앵커 + 불안정 run의 주 레벨 → 쌍 오프셋(B5) → 다른 구간 앵커 차용(같은 모드, 레벨 2 pF 이내, 시간상 가장 가까운 것). 차용의 추가 불확실성은 인접 구간 앵커 간 차이로 구한 1.18 pF다.")
    A(f"- `conf_step`: A 1.0 / B 0.8 / C 후보 있음 0.3 / C 후보 없음 0. `conf_cont` = exp(−(sigma_total/sigma_ref)²), sigma_ref = {um['sigma_ref_pF']:.3f} pF(등급 A의 중앙값), 후보는 0.3 이하로 제한.")
    A("")
    A("## 6. 전처리 전후 분포")
    A("")
    A("![분포](figures/fig01_distribution_before_after.png)")
    A("")
    A("## 7. 계측 상태별 분포")
    A("")
    A("![상태별](figures/fig02_state_distributions.png)")
    A("")
    A("![분리 지수](figures/fig11_state_separation.png)")
    A("")
    sep = vs[["variant", "unit", "n_states", "state_medians_range", "state_medians_sd", "S_ws", "state_sep_index"]].copy()
    sep = sep[~sep.variant.isin(["V3+cand", "R3+cand"])]
    sep.columns = ["변형", "단위", "상태 수(시료 ≥10)", "상태 중앙값 범위", "상태 중앙값 SD", "상태 안 산포 S_ws", "분리 지수"]
    A(md(sep, {"분리 지수": "{:.2f}"}))
    A("")
    A(f"- 원시 레벨은 상태 중앙값이 {v.at['V0-seg', 'state_medians_range']:.1f} pF 범위에 퍼져 분리 지수가 {v.at['V0-seg', 'state_sep_index']:.0f}이다. V3는 {v.at['V3', 'state_sep_index']:.2f}, R3는 {v.at['R3', 'state_sep_index']:.2f}로 줄지만 0은 아니다. 27 pF대 상태는 V3 중앙값이 −0.7 ~ −1.1 pF, 9 pF대는 0 근처다.")
    A("- 남은 상태 간 차이가 계측 효과인지 소재 효과인지는 라벨 없이 판단할 수 없고, 소재와 상태가 겹쳐 있어 라벨이 있어도 분리되지 않을 수 있다(S7의 음성 대조로 확인할 사항).")
    A("- V1·V2·V3-loc의 S_ws가 V0-seg의 1.3–2배인 것은 Baseline 잡음이 더해졌기 때문이다.")
    A(f"- 빈판 대비(T5): 시료 값은 같은 상태의 빈판 값보다 낮은 쪽에 있다(V3 기준 상태 가중 중앙값 차 {t5.set_index('variant').at['V3', 'median_shift']:.2f} pF, Cliff's delta {t5.set_index('variant').at['V3', 'cliffs_delta']:.2f}, 상태별 {t5.set_index('variant').at['V3', 'shift_min']:.2f} ~ {t5.set_index('variant').at['V3', 'shift_max']:.2f} pF). 시료를 올리면 빈판과 구별되는 변화가 있다는 뜻이며, 부호의 물리적 해석은 계측 구성 확인이 필요하다.")
    A("")
    A("## 8. 동일 시료 재측정 편차 개선율")
    A("")
    A("![재측정](figures/fig03_remeasure_deviation.png)")
    A("")
    sel = imp[imp.pair_group.isin(["같은 상태", "같은 구간·다른 상태", "모든 쌍(미확정 포함)"]) & ~imp.variant.isin(["V0-trim10", "V0-trim20", "V3-trim", "R3-log"])]
    s2_ = sel[["variant", "unit", "pair_group", "n_pairs", "n_tasks", "abs_median", "abs_p90", "ratio_to_sigma_repeat", "improvement_pct_vs_raw", "improvement_pct_vs_recorded"]].copy()
    s2_.columns = ["변형", "단위", "쌍 집합", "쌍", "시료", "|차| 중앙값", "|차| P90", "÷ σ_repeat", "개선율 % (원시 평균 대비)", "개선율 % (기록된 ΔC 대비)"]
    A(md(s2_, {"|차| 중앙값": "{:.3g}", "|차| P90": "{:.3g}", "÷ σ_repeat": "{:.2f}", "개선율 % (원시 평균 대비)": "{:.1f}", "개선율 % (기록된 ΔC 대비)": "{:.1f}"}))
    A("")
    A("- 개선율은 같은 쌍 집합에서 단위를 맞춘 기준과 비교했다. pF 계열은 V0-mean·V1의 |차|, 상대 계열은 V0-mean의 |차| ÷ 평균 레벨과 R1의 |차|. 변형마다 값이 있는 쌍이 달라 쌍 수가 다르다.")
    A("- 같은 상태: 평균 대신 주 묶음 중앙값을 쓰면 18% 줄고, 기록된 ΔC는 25% 늘어난다(쌍의 일부가 다른 Baseline에 연결).")
    A("- 다른 상태: V3는 96.8%, R3는 91.6% 줄인다. V5·R5의 98–99%는 같은 쌍으로 오프셋을 맞춘 결과라 과대 평가다(시료 제외 잔차는 4절).")
    A("- `V3+cand`·`R3+cand`는 후보값까지 넣은 평가다. 교차 상태 쌍 41개에서 재현성의 3.1배·3.4배로 엄격 값보다 나쁘다.")
    A("- 전체 표: `remeasure_deviation_improvement.csv`.")
    A("")
    A("## 9. 라벨 없는 타당성 판정 (S6)")
    A("")
    A("![판정](figures/fig10_validity_matrix.png)")
    A("")
    vt = vs[["variant", "unit", "sigma_repeat", "icc", "T1", "T2", "T2_ratio", "T2_n", "T3", "T3_std_abs_median", "T3_n", "T4", "T5", "T6_snr_median"]].copy()
    vt.columns = ["변형", "단위", "σ_repeat", "ICC", "T1", "T2", "T2 배율", "T2 쌍", "T3", "T3 ÷σ_repeat", "T3 쌍", "T4", "T5", "T6 신호 대 재현성"]
    A(md(vt, {"σ_repeat": "{:.3g}", "ICC": "{:.2f}", "T2 배율": "{:.2f}", "T3 ÷σ_repeat": "{:.2f}", "T6 신호 대 재현성": "{:.2f}", "T2 쌍": "{:.0f}", "T3 쌍": "{:.0f}"}))
    A("")
    A("- 기준: T1 σ_baseline ≤ σ_repeat, T2 같은 상태 |차| 중앙값이 같은 단위 원시 기준의 1.1배 이하, T3·T4 |차| ≤ 2 × σ_repeat, T5 Cliff's delta 구간이 0을 벗어남. 모두 그 변형의 단위로 계산했다. 쌍·사례가 5개 미만이면 판정 보류(—).")
    A("- ICC는 같은 시료·같은 상태 run을 상태 중앙값으로 중심화해 구했다. 0.5를 넘는 것은 V2·V3-loc·R1·R3-loc·V1인데, 재측정 쌍이 같은 Baseline을 공유해 Baseline 오차가 '시료 간 차이'로 잡힌 결과다. 원시 레벨은 0.39, V3는 0.48이다.")
    A("- T6이 V1·R1·V2에서 2–3.7로 높은 것도 Baseline 오차가 원단별 오프셋이 된 것이다(4절). 좋은 신호로 읽으면 안 된다.")
    A("")
    A("### T3: 상태 조합별 비교 가능 여부")
    A("")
    c2 = comb[comb.variant.isin(["V0-seg", "V3", "R3", "V5-pair"])][["state_combo", "variant", "unit", "n_pairs", "n_tasks", "n_masters", "abs_median", "sd", "threshold", "comparable"]].copy()
    c2["comparable"] = c2.comparable.map({True: "비교 가능", False: "비교 불가"}).fillna("판정 보류(쌍<5)")
    c2.columns = ["상태 조합", "변형", "단위", "쌍", "시료", "원단", "|차| 중앙값", "차이 SD", "기준(2σ)", "판정"]
    A(md(c2, {"|차| 중앙값": "{:.3g}", "차이 SD": "{:.3g}", "기준(2σ)": "{:.3g}"}))
    A("")
    A(f"V3가 검증된 조합은 E028-A1 ↔ E028-A2 하나다(|차| 중앙값 {comb[(comb.variant == 'V3') & (comb.state_combo == 'E028-A1 ↔ E028-A2')].abs_median.iloc[0]:.2f} pF, 기준 {2 * sigV:.2f} pF). 다른 조합과 구간 간 비교는 쌍이 부족해 검증하지 못했다. 다른 구간·비슷한 레벨 쌍 3개에서 V3 |차| 중앙값은 {r_('V3', 'T3', '다른 구간·비슷한 레벨 쌍').value:.2f} pF였다. 시료별 범위는 `sample_scope_flags.csv`(1,748행)에 표시했다: V3 '검증된 조합 안' 376개, '상태 안 비교만' 1,116개, R3는 전부 '상태 안 비교만'.")
    A("")
    A("### T4: 같은 원단이 한 구간에서 두 상태로 측정된 경우")
    A("")
    t4s = t4[t4.variant.isin(["V0-seg", "V3", "R3", "M3"])][["hw_epoch", "state_a", "state_b", "variant", "n_a", "n_b", "median_diff", "ci_lo", "ci_hi", "threshold", "passed"]].copy()
    t4s = t4s[t4s.state_a.str.contains("-A") & t4s.state_b.str.contains("-A")]
    t4s.columns = ["구간", "상태 a", "상태 b", "변형", "n a", "n b", "중앙값 차", "95% 하한", "상한", "기준", "통과"]
    A(md(t4s, {c: "{:.3g}" for c in ["중앙값 차", "95% 하한", "상한", "기준"]}))
    A("")
    A("앵커 상태끼리의 사례는 3건(원단 3개)이다. V3는 3건 모두 통과, R3는 1건 통과. 비앵커 상태가 낀 사례는 V3·R3를 계산할 수 없다(`t4_cases.csv`).")
    A("")
    A("## 10. 가산 대 상대, 감도 (T7)")
    A("")
    A("![가산 대 상대](figures/fig06_additive_vs_relative.png)")
    A("")
    t7s = t7.copy(); t7s.columns = ["근거", "n", "시료", "원단", "가산(V) ÷σ", "상대(R) ÷σ", "차", "95% 하한", "상한", "판정"]
    A(md(t7s, {c: "{:.2f}" for c in ["가산(V) ÷σ", "상대(R) ÷σ", "차", "95% 하한", "상한"]}))
    A("")
    A("- 점 추정은 가산 쪽이 낫다. E028에서 시료 쌍 오프셋 −13.76 pF는 Baseline 레벨 차 −13.33 pF와 0.43 pF 차이인데, 배율 가설이면 레벨 비 0.481과 Baseline 비 0.510이 같아야 한다. 그러나 쌍 13개(시료 8개)의 차이 구간이 0을 포함하므로 **구분 불가**로 판정한다.")
    A("- 계획 §12에 따라 V3와 R3를 모두 유지하고, S8에서는 D3로 결합한다. 어느 쪽도 정답으로 지정하지 않는다.")
    A("")
    A("![산포 대 레벨](figures/fig07_spread_vs_level.png)")
    A("")
    gs = gain[["state_s", "state_r", "g1_baseline_ratio", "g1_lo", "g1_hi", "g2_pair_slope", "g2_lo", "g2_hi", "g2_n", "g3_spread_ratio", "g3_lo", "g3_hi", "all_three_available", "gain_identified"]].copy()
    gs.columns = ["상태 s", "기준 r", "① Baseline 레벨 비", "하한", "상한", "② 쌍 기울기", "하한 ", "상한 ", "쌍", "③ 산포 비", "하한  ", "상한  ", "세 추정 모두 있음", "식별"]
    A(md(gs, {c: "{:.2f}" for c in gs.columns[2:8]} | {c: "{:.2f}" for c in gs.columns[9:12]}))
    A("")
    A("세 추정이 모두 얻어지는 조합이 없고, 쌍 기울기는 시료 간 레벨 범위(0.3–2.5 pF)가 재현성에 비해 좁아 구간이 매우 넓다. `gain_identified=false`이므로 S4를 다시 돌리지 않았고 G3는 만들지 않았다.")
    A("")
    A("## 11. 특징 분류")
    A("")
    A("![특징](figures/fig08_feature_roles.png)")
    A("")
    f2 = fr[["feature", "prior_class", "role", "material_evidence", "blank_eps2", "blank_rho_level", "icc", "effect_delta", "effect_lo", "effect_hi"]].copy()
    f2.columns = ["특징", "사전 분류", "확정 분류", "소재 정보 근거", "빈판 ε²", "빈판 레벨 상관", "ICC", "빈판 대비 δ", "하한", "상한"]
    A(md(f2, {c: "{:.2f}" for c in f2.columns[4:]}))
    A("")
    A("- `instrument` 10개(산포 6개와 측정 조건 4개)는 소재 모델 입력에서 빼고 음성 대조(NC2)에만 넣는다. `feature_roles.csv`로 고정했다.")
    A("- 불연속·시간 특징 7개는 `mixed`이지만 빈판 대비 효과가 없고 ICC가 0.2 미만이다. `material_candidate`가 없으므로 S8의 특징 집합 D2는 D1과 같아진다.")
    A("")
    A("## 12. 보정 후보별 장단점과 경로 판정")
    A("")
    def u(vn, col="n_strict"):
        return int(util.set_index("variant").at[vn, col])
    pc = pd.DataFrame([
        ["V0-seg (원시 주 레벨)", f"{u('V0-seg'):,}", "모든 시료에 있음. Baseline 잡음이 더해지지 않음. 같은 상태 재현성의 기준", f"계측 상태가 값의 대부분(분리 지수 {v.at['V0-seg', 'state_sep_index']:.0f}). 상태가 다르면 비교 불가", "원본 보존·음성 대조·Z3의 재료"],
        ["V1 (기록된 ΔC)", f"{u('V1'):,}", "모든 시료에 있음. 원본 값", f"T1·T2·T3 미통과. 원단 간 SD {r_('V1', 'T1b(보조)').value:.1f}배, Baseline과 상관 −0.84 ~ −1.00. 상태가 다른 Baseline 연결 포함", "비교용으로만 보존"],
        ["V2 (연결 Baseline 재요약)", f"{u('V2'):,}", "상태가 맞는 Baseline만 써서 큰 오류는 없음", f"Baseline 하나의 오차가 그대로 들어감(원단 간 SD {r_('V2', 'T1b(보조)').value:.1f}배). 활용률 낮음", "비교용"],
        ["V3 (구간·상태 중앙값 차감)", f"{u('V3'):,} → {u('V3', 'n_candidate'):,}", "T1–T5 통과. 상태 안에서는 잡음을 더하지 않음. 교차 상태 차이 96.8% 감소", "T1·T3 모두 경계(여유 없음). 검증된 상태 조합 1개. Baseline이 하나뿐인 상태가 많음. 비앵커 상태는 계산 불가", "**주 경로(가산)**"],
        ["V3-loc (시간 국소 차감)", f"{u('V3-loc'):,}", "빈판 잔차가 가장 작음(0.12 pF). AUTO 구간의 느린 드리프트에 대응", f"시료가 Baseline 흔들림을 따라가지 않아 원단 간 SD 최대 {r_('V3-loc', 'T1b(보조)').ci_hi:.1f}배. 교차 상태 검증 쌍 1개", "비교용"],
        ["R3 (상대 변화율)", f"{u('R3'):,} → {u('R3', 'n_candidate'):,}", "산포가 레벨에 비례하는 정황과 맞음. 같은 상태 재현성은 V3와 동등", "자기 단위 기준으로 T1(1.05배)·T3(5.0배)·T4 미통과. 상태 간 비교 불가", "**주 경로(상대), 상태 안 전용**"],
        ["R3-loc", f"{u('R3-loc'):,}", "상대 단위 T1 통과", "V3-loc과 같은 원단별 오프셋 문제. 검증 쌍 부족", "비교용"],
        ["M3 / MR3 (상태별 시료 중앙값 제거)", f"{u('M3'):,}", "Baseline이 필요 없어 비앵커 상태(E034-U1 등)에도 적용. 상태 오프셋·배율을 구성상 0으로", "상태와 소재가 겹치면 소재 차이도 지움. 시료 30·원단 3 미만 상태 제외. 훈련 fold 재추정 필요", "탐색·Z3와 함께 '상태 제거 후 하한' 해석"],
        ["Z3 (상태 안 로버스트 z)", f"{u('Z3'):,}", "상태 효과를 완전히 제거. 단위 없음", "M3과 같음 + 상태마다 척도가 달라 ICC 0.24", "상태 제거판(D4)"],
        ["V5-pair / R5-pair (쌍 오프셋)", f"{u('V5-pair'):,}", "Baseline 없이 같은 시료 쌍으로 상태를 이음. 비앵커 상태 일부 구제", "조합 3개뿐, 2개는 원단 1개. 시료 제외 잔차 0.39–1.22 pF. 훈련 fold 재추정 필요", "후보 열 전용(conf ≤ 0.3)"],
        ["후보값 (불안정 run 주 레벨·앵커 차용)", f"+{int(src.get('cand_unstable_main_level', 0) + src.get('cand_borrowed_anchor', 0) + src.get('cand_pair_offset', 0))}", "등급 C의 86%에 값을 채움", "교차 상태 편차가 재현성의 3.1배. 차용 앵커의 불확실성 1.18 pF", "후보 포함판 전용"],
        ["G3 (감도 보정)", "0", "—", "식별 불가", "미생성"],
    ], columns=["후보", "시료 수(엄격 → 후보)", "장점", "단점", "판정"])
    A(md(pc))
    A("")
    A("### 경로 판정 (계획 §12, 라벨을 쓰기 전)")
    A("")
    for x in dec["rules_applied"]:
        A(f"- {x}")
    A(f"- 상태 간 비교 범위: V3 — {dec['cross_state_scope']['V3']}. R3 — {dec['cross_state_scope']['R3']}. {dec['cross_state_scope']['untested']}.")
    A(f"- 주 경로: {dec['primary_before']} → {dec['primary_after']} (변경 {'있음' if dec['primary_changed'] else '없음'}). 판정 규칙은 pF 단위 T1로 사전 지정했고, 상대 단위 T1은 R 계열 해석용으로 따로 보고했다.")
    A("")
    A("### 승인 요청")
    A("")
    A("1. 주 경로를 V3(가산)·R3(상대, 상태 안 전용)·정책 A2·엄격판으로 확정하고 S7(교란 진단·음성 대조)로 넘어갈지.")
    A("2. R3를 주 경로에 남길지, 비교용으로 내릴지. 계획의 T7 규칙은 '둘 다 유지'이고, 이 보고서는 그 규칙을 따랐다. R3가 자기 단위 기준으로 T1·T3·T4를 통과하지 못한 점을 근거로 내리는 선택도 가능하다.")
    A("3. V3의 상태 간 비교를 검증된 조합(E028) 밖에서도 허용할지. 허용하지 않으면 S8 이후 평가는 상태 안 비교(Z3·M3, 상태별 층화)가 중심이 된다.")
    A("")
    A("## 13. 한계")
    A("")
    A("- 재현성(`sigma_repeat`)은 재측정된 시료 40개(같은 상태 쌍 83개)에서 나왔고, 재측정은 이상해 보인 시료에 치우쳐 있어 과대 추정일 수 있다. 과대 추정이면 T1은 더 불리해지고 T3·T4는 더 엄격해진다.")
    A("- 교차 상태 검증은 사실상 한 구간의 한 조합(13 pF대 ↔ 27 pF대, 시료 8개)에 한정된다. 구간을 넘는 비교, 5·9 pF대와 27 pF대 사이의 비교는 검증할 자료가 없다.")
    A("- 앵커 상태 39개 중 Baseline이 하나뿐인 곳이 많아 그 상태의 `sigma_baseline`은 같은 레벨대의 풀 값으로 대신했다(`sigma_baseline_pooled`).")
    A("- 상태 판정 임계값은 검토 단계에서 라벨 없이 본 분포를 근거로 정했다. `tau_state`를 1.0으로 낮추면 조건 충족 run이 약 300개 줄어든다.")
    A("- 계측 구간을 `config_version` 변경에서도 끊었기 때문에 15:18의 Baseline(C014)은 15:19 이후 시료(C015)의 기준값에 쓰이지 않았다.")
    A("- S0–S6은 소재 라벨을 쓰지 않았으므로 '전처리가 소재 구분에 도움이 되는가'는 이 보고서의 범위가 아니다. 소재와 계측 상태의 교란은 S7에서 다룬다.")
    A("- 추가 측정이 없어 식별하지 못한 것: 상태 간 감도, 비앵커 상태의 기준값, 편향 없는 재현성.")
    A("")
    A("## 14. 산출물과 재현")
    A("")
    A(md(pd.DataFrame([
        ["s00_freeze_inputs", "input_manifest.json, modality_coverage.csv, id_conflicts.csv, cache/*.parquet"],
        ["s01_run_features", "run_features.csv (2,048행), frame_audit.parquet (204,080행)"],
        ["s02_epochs_states", "epoch_state.csv, states.csv, epoch_summary.csv, state_sensitivity.csv, 그림 2장"],
        ["s03_baselines", "baseline_reference.csv, baseline_loo_residuals.csv, run_baselines.csv, pair_table.csv, within_run_pairs.csv, pair_offsets.csv"],
        ["s04_variants", "run_variants.csv (1,884행), pair_variant_diffs.csv, variant_definitions.csv, state_group_stats.csv"],
        ["s05_sample_table", "sample_features_strict.csv / _candidate.csv (각 1,748행), unresolved_samples.csv, candidate_values_all_runs.csv, column_dictionary.csv"],
        ["s06_validity", "validity_report.csv, variant_summary.csv, gain_estimates.csv, feature_roles.csv, path_decision.json, sample_scope_flags.csv, t1·t4·t5·t6·t7 표, remeasure_deviation_improvement.csv"],
        ["report", "REPORT_S0_S6.md, figures/*.png"]], columns=["폴더 (outputs/)", "파일"])))
    A("")
    A("```bash")
    A("cd ~/silsok-fdc-v3")
    A("bash scripts/run_all.sh                                   # S0–S6, 그림, 보고서, 산출물 해시")
    A("~/silsok-analysis/.env/bin/python -I -m pytest -q tests     # 테스트")
    A("```")
    A("")
    A("환경은 `~/silsok-analysis/.env`(Python 3.12)를 그대로 썼고 패키지를 설치하거나 바꾸지 않았다. 설정은 `config/config.yaml`, 변경 이력과 계획 대비 차이는 `CHANGELOG.md`.")
    out = io.out_dir("report")
    import shutil
    for f in ("fig_s2_chronology.png", "fig_s2_epoch_zoom.png"):
        shutil.copyfile(s2 / f, out / "figures" / f)
    (out / "REPORT_S0_S6.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[report] {out / 'REPORT_S0_S6.md'} ({len(L)}줄)")


if __name__ == "__main__":
    main()
