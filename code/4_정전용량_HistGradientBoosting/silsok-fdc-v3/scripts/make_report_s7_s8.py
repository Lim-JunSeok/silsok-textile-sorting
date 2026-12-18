"""S7–S8 종합 보고서(outputs/report_s7_s8/REPORT_S7_S8.md)를 산출물에서 만든다. 모델을 다시 학습하지 않는다."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silsok_fdc import io  # noqa: E402
from silsok_fdc import modeling as M  # noqa: E402
from make_report import md  # noqa: E402

VER = {"strict": "엄격판", "candidate": "후보 포함판", "선택": "선택"}
KIND = {"nc": "음성 대조", "diel": "유전율", "thick": "유전율+두께", "ref": "참고", "auto": "안쪽 fold 선택"}
F3 = "{:.3f}"


def ci(lo, hi):
    return f"{lo:.2f} ~ {hi:.2f}"


def main():
    cm = M.load_cfg_m()
    o = io.ROOT / "outputs"
    s7, s8 = o / "s07_confound_controls", o / "s08_dielectric_only"
    rep = o / "report_s7_s8"
    rep.mkdir(exist_ok=True)
    classes = cm["classes"]
    FS = M.FEATURE_SETS

    man = pd.read_csv(s7 / "split_manifest.csv", dtype=str)
    smeta = json.loads((s7 / "split_manifest_meta.json").read_text(encoding="utf-8"))
    sval = pd.read_csv(s7 / "split_validation.csv")
    fdist = pd.read_csv(s7 / "fold_class_distribution.csv")
    cov = pd.read_csv(s7 / "fold_refit_coverage.csv")
    cmet = pd.read_csv(s7 / "confound_metrics.csv")
    ncs = pd.read_csv(s7 / "negative_controls_summary.csv")
    nc5 = pd.read_csv(s7 / "nc5_permutation.csv")
    ident = pd.read_csv(s7 / "identifiable_subsets.csv")
    shift = pd.read_csv(s7 / "state_shift_test.csv")
    ev7 = json.loads((s7 / "evidence_grade.json").read_text(encoding="utf-8"))
    checks = pd.read_csv(s7 / "checks.csv")
    rows = pd.read_csv(s8 / "screen_results.csv")
    nr = pd.read_csv(s8 / "nested_results.csv")
    pcs = pd.read_csv(s8 / "per_class_metrics.csv")
    cfm = pd.read_csv(s8 / "confusion_matrices.csv")
    fsc = pd.read_csv(s8 / "fold_scores.csv")
    bs = pd.read_csv(s8 / "preprocessing_summary.csv")
    util = pd.read_csv(s8 / "utilization.csv")
    svc = pd.read_csv(s8 / "strict_vs_candidate.csv")
    th = pd.read_csv(s8 / "thickness_ablation.csv")
    imp = pd.read_csv(s8 / "feature_importance.csv")
    fready = pd.read_csv(s8 / "fusion_readiness.csv")
    prm = pd.read_csv(s8 / "nested_best_params.csv")
    picks = pd.read_csv(s8 / "nested_auto_selection.csv")
    oofi = pd.read_csv(s8 / "oof" / "oof_index.csv")
    rec = json.loads((s8 / "recommendation.json").read_text(encoding="utf-8"))
    chance = ev7["chance"]
    models = cm["screen"]["models"]
    Rs, Rn = cm["screen"]["repeats"], cm["nested"]["repeats"]

    def S(fs, ver="strict", m=None):
        r = rows[(rows.feature_set == fs) & (rows.version == ver)]
        r = r[r.model == m] if m else r.sort_values("macro_f1", ascending=False)
        return r.iloc[0]

    def N(fs, ver="strict", m=None):
        r = nr[(nr.feature_set == fs) & ((nr.version == ver) | (nr.stage == "nested_auto"))]
        r = r[r.model == m] if m else r
        return r.iloc[0]

    def name(fs, ver):
        return f"{fs} ({VER.get(ver, ver)})" if len(FS.get(fs, {}).get("versions", [])) > 1 else fs

    nc1b, nc2b, nc4b = S("NC1"), S("NC2"), S("NC4")
    best_d = rows[rows.kind == "diel"].sort_values("macro_f1", ascending=False).iloc[0]
    auto_d, auto_p = N("AUTO-유전율"), N("AUTO-주경로(V3·R3 엄격)")
    nc1n = float(auto_d.NC1_best_macro_f1)
    v3h, r3h = N("V3", "strict", "HGB"), N("R3", "strict", "HGB")
    L = []
    A = L.append

    # ------------------------------------------------------------ 요약
    A("# SILSOK 유전율(FDC1004) S7–S8 결과 보고서: 교란 진단과 유전율 단독 모델링\n")
    A(f"- 대상: 스와치 {smeta.get('n_swatch', 1678):,}개(MASTER_ID 52개, 소분류 5종). 실제 의류 70개는 학습·선택·평가 어디에도 쓰지 않았다(S10용 보류).")
    A("- 실행 범위: S7(분할·교란 정량·음성 대조), S8(유전율 단독 모델 학습·검증). S9(멀티모달 융합)·S10(의류 외부 검증)은 실행하지 않았다.")
    A("- S0–S6 산출물은 읽기만 했고 바뀌지 않았다(해시 54개 일치, 테스트로 확인).")
    A(f"- 평가: MASTER_ID 그룹 층화 5-fold. 1단계는 반복 {Rs}회, 2단계 Nested CV는 반복 {Rn}회(안쪽 4-fold). 구간은 MASTER_ID 단위 부트스트랩 95% 구간({cm['bootstrap']:,}회).\n")
    A("## 0. 결론\n")
    A(f"1. **유전율 단독 모델은 계측 상태만 쓴 대조 모델을 넘지 못했다(증거 등급 E3).** 유전율 값을 전혀 넣지 않고 구간·상태 레벨·측정 순서·모드만 넣은 NC1의 Macro F1이 {nc1b.macro_f1:.3f}(1단계 최고 모델)·{nc1n:.3f}(Nested)인데, "
      f"유전율 특징 중 가장 높은 조합({name(best_d.feature_set, best_d.version)}, {M.MODEL_KO[best_d.model]})이 {best_d.macro_f1:.3f}, Nested에서 안쪽 fold로 고른 유전율 모델이 {auto_d.macro_f1:.3f}"
      f"(NC1과의 차 {auto_d.delta_macro_f1_vs_NC1_best:+.3f}, 구간 {ci(auto_d.delta_vs_NC1_best_ci_lo, auto_d.delta_vs_NC1_best_ci_hi)})이다.")
    o_ = ncs[ncs.control == "NC1-순서"].macro_f1_mean
    A(f"2. **원인은 측정 순서와 소재의 교란이다.** 같은 소재를 몰아서 측정했기 때문에 측정 순서 하나만으로 Macro F1 {S('NC1-순서').macro_f1:.2f}가 나온다. "
      f"계측 구간과 소재의 Cramér's V는 {cmet[cmet.column == 'a2_hw_epoch'].cramers_v.iloc[0]:.2f}, 구간·상태 묶음의 {int(cmet[cmet.column == 'stratum'].levels_with_single_class.iloc[0])}/{int(cmet[cmet.column == 'stratum'].n_levels.iloc[0])}개는 소재가 한 가지뿐이다.")
    A(f"3. **상태 오프셋을 걷어 낸 보정 특징(V3·R3)만으로는 소재가 거의 구분되지 않는다.** Nested Macro F1은 V3 {v3h.macro_f1:.2f}, R3 {r3h.macro_f1:.2f}(히스토그램 GB)로, 무작위 추측({chance['uniform_macro_f1']:.2f})보다 조금 높고 두께 단독({N('NC4', 'strict', 'HGB').macro_f1:.2f})과 비슷한 수준이다. "
      f"복합 특징의 높은 점수(D3·D3x 0.74~0.80)는 대부분 원시 주 레벨 `V0-seg`에서 나오며, 이 값은 계측 상태 레벨을 그대로 담고 있다(순열 중요도 1위).")
    A(f"4. **상태 안에서의 소재 신호(E1)는 단서 수준이다.** 같은 상태에 두 소재가 함께 있는 부분집합(시료 {ev7['identifiable_samples']}개)에서 {ev7['E1_detail'].split('소재 쌍')[1].strip()}. 확정하려면 소재를 섞어 측정한 자료가 필요하지만, 추가 측정 없이 진행한다는 조건에서는 미확인으로 둔다.")
    A("5. **데이터는 폐기하지 않는다.** 1,678개 전부에 대해 예측과 특징을 남겼고, 멀티모달에서는 유전율을 낮은 가중(0 포함)으로 넣되 계측 상태 대조(NC1·NC2)를 같은 조건으로 함께 돌려 증분만 인정하는 방식을 권한다(11장).\n")

    # ------------------------------------------------------------ 1. 분할
    A("## 1. 공통 분할(split_manifest)\n")
    A(f"- 파일: `outputs/s07_confound_controls/split_manifest.csv` ({len(man):,}행 = 스와치 {int((man.role == 'cv_swatch').sum()):,} + 의류 {int((man.role == 'external_garment').sum())}). "
      "키는 `task_id`·`sample_id`(COLOR_ID)·`master_id`(MASTER_ID). 분광·현미경에서도 같은 파일을 쓰면 fold가 일치한다.")
    A(f"- 구성: 바깥 5-fold × 반복 {cm['splits']['repeats']}회(`outer_r0`…), 바깥 fold마다 안쪽 {cm['splits']['inner_folds']}-fold(`inner_r{{r}}_o{{o}}`). 의류는 모든 fold 열이 −1.")
    A("- 반복 0의 바깥 fold는 분광 프로젝트의 기존 분할(`~/silsok-analysis/splits/folds_v1_samples.csv`)과 같다(MASTER_ID 단위 일치 확인 후 재사용). 안쪽 fold는 새로 만들었다.")
    A("- 검증 결과:\n")
    A(md(checks.rename(columns={"check": "검사", "passed": "통과"})))
    f0 = fdist[fdist.repeat == 0].pivot(index="class", columns="outer_fold", values="n_test_samples").reindex(classes)
    g0 = fdist[fdist.repeat == 0].pivot(index="class", columns="outer_fold", values="n_test_masters").reindex(classes)
    t = pd.DataFrame({"소재": classes} | {f"fold {k}": [f"{int(f0.loc[c, k])} ({int(g0.loc[c, k])})" for c in classes] for k in f0.columns})
    A("\n반복 0 바깥 fold의 시험 시료 수(괄호는 MASTER_ID 수):\n")
    A(md(t))
    A("\n면·폴리는 MASTER_ID가 5개뿐이라 fold마다 하나씩 들어간다. 이 소재의 fold별 점수는 원단 한 종의 결과이므로 변동이 크다.\n")
    A("### fold 안 재추정과 '처음 보는 계측 상태'\n")
    z = cov[cov.split_id.str.fullmatch(r"r\d+_o\d+")]
    A(f"- 시료에서 추정하는 통계(`M3`·`MR3`·`Z3`의 상태별 중앙값·산포, `V5-pair`·`R5-pair`의 쌍 오프셋, 결측 대치값, 표준화)는 훈련 fold의 스와치만으로 다시 계산했다(바깥 {len(z)}개 + 안쪽 {len(cov) - len(z)}개 분할).")
    A(f"- 시험 fold의 시료가 훈련 fold에 없는 계측 상태에 있으면 그 상태의 통계를 빌려 오지 않고 **특징값 없음**으로 둔다. Z3 기준으로 바깥 시험 시료 중 전체 추정 값이 있던 {int(z['Z3__test_full_fit'].sum()):,}건 가운데 "
      f"{int(z['Z3__test_state_not_in_train'].sum()):,}건(반복 10회 합계, 반복당 평균 {z['Z3__test_state_not_in_train'].sum() / cm['splits']['repeats']:.0f}개)이 여기에 해당한다. 이 시료도 평가에서 빼지 않고, 훈련 중앙값 대치(선형·거리 모델) 또는 결측 그대로(부스팅 모델) 예측했다.\n")

    # ------------------------------------------------------------ 2. 교란
    A("## 2. 소재와 계측 상태의 교란\n")
    t = cmet[["variable", "n_levels", "cramers_v", "nmi", "entropy_explained", "majority_rule_accuracy_in_sample", "levels_with_single_class", "share_samples_in_single_class_levels"]].copy()
    t.columns = ["변수", "수준 수", "Cramér's V", "NMI", "소재 엔트로피 설명 비율", "다수결 규칙 정확도(표본 안)", "소재 한 가지뿐인 수준 수", "그 수준에 속한 시료 비율"]
    A(md(t, {c: F3 for c in t.columns[2:6]} | {"그 수준에 속한 시료 비율": "{:.2f}"}))
    A(f"\n- 다수결 규칙 정확도는 '그 수준에서 가장 흔한 소재로 답한다'는 규칙의 표본 안 정확도다(최빈 소재만 답하면 {chance['majority_accuracy']:.2f}).")
    A("- MASTER_ID의 값이 1에 가까운 것은 원단 하나에 소재가 하나이기 때문이며 교란이 아니다. 비교 기준으로만 넣었다.")
    A(f"- 두께는 소재별로 다르다(MASTER 단위 Kruskal–Wallis p = {ev7['thickness_kw_p']:.1e}, ε² = {ev7['thickness_by_class_eps2_master']:.2f}). 계측 상태 레벨도 소재별로 다르다(p = {ev7['level_by_class_kw_p_master']:.1e}).")
    A("- 교차표: `confound_tables.xlsx`(소재 × 구간·상태, 레벨대, 등급; 스와치·의류 별도).\n")

    # ------------------------------------------------------------ 3. 음성 대조
    A("## 3. 음성 대조 모델(NC1–NC5)\n")
    A("유전율 측정값을 넣지 않은 모델이다. 이 점수까지는 소재 신호의 근거가 되지 않는다.\n")
    defs = [("NC1", "구간 ID, 상태 레벨, 전체 측정 순서, 구간 안 순서, CAPDAC 모드"), ("NC1-순서", "분해: 전체 측정 순서만"), ("NC1-상태", "분해: 구간 ID·상태 레벨·모드(순서 제외)"),
            ("NC1-레벨", "분해: 상태 레벨만"), ("NC2", "NC1 + 계측 기인 특징 10개 + Baseline 레벨"), ("NC3", "등급, conf, 결측 표시, run 수, 관측 상태 수"),
            ("NC4", "두께만"), ("NC1+TH", "NC1 + 두께")]
    t = []
    for n, dsc in defs:
        g = rows[(rows.feature_set == n)]
        b = g.sort_values("macro_f1", ascending=False).iloc[0]
        t.append({"대조": n, "입력": dsc, "최고 모델": M.MODEL_KO[b.model], "Accuracy": b.accuracy, "Macro F1": b.macro_f1, "Balanced Acc.": b.balanced_accuracy,
                  "Macro F1 95% 구간": ci(b.macro_f1_ci_lo, b.macro_f1_ci_hi), "모델 9종 범위": f"{g.macro_f1.min():.2f} ~ {g.macro_f1.max():.2f}"})
    A(md(pd.DataFrame(t), {"Accuracy": F3, "Macro F1": F3, "Balanced Acc.": F3}))
    A(f"\n- 기준선: 무작위 추측 Macro F1 {chance['uniform_macro_f1']:.2f}, 최빈 소재 Accuracy {chance['majority_accuracy']:.2f}, Balanced Accuracy {chance['chance_balanced_accuracy']:.2f}.")
    A("- 위 표는 반복별로 fold 밖 예측을 모아 계산한 값(반복 5회 평균)이다. `negative_controls_summary.csv`는 fold별 점수의 평균이라 면·폴리처럼 fold당 원단이 하나인 소재 때문에 0.01~0.03 낮게 나온다.")
    A("- 측정 순서만으로 NC1 전체와 같은 점수가 나온다. 소재별로 날짜를 나눠 측정한 순서가 그대로 정답표 구실을 한다는 뜻이다. 상태 레벨만으로도 0.79가 나오므로 레벨을 담은 특징(원시 레벨, 복합 특징)은 소재가 아니라 상태를 읽을 수 있다.\n")
    A("### NC5: 같은 계측 상태 안에서 원단 라벨을 섞은 순열 대조\n")
    A(f"같은 (구간·상태) 묶음 안에서 MASTER_ID 단위로 소재 라벨을 섞어 {int(nc5.n_perm.iloc[0]):,}번 다시 학습했다(반복 0의 fold). 관측 점수가 순열 분포를 넘어야 '상태가 같아도 남는 신호'다. "
      f"묶음 {ev7['nc5_info']['n_strata']}개 중 소재가 둘 이상 섞인 묶음은 {ev7['nc5_info']['strata_with_2plus_classes']}개(MASTER_ID {ev7['nc5_info']['masters_in_mixed_strata']}/{ev7['nc5_info']['n_masters']}개)뿐이라, 라벨이 실제로 바뀌는 원단이 적고 검정력이 낮다.\n")
    t = nc5[["feature_set", "model", "observed", "null_mean", "null_p95", "perm_p"]].copy()
    t["model"] = t.model.map(lambda m: M.MODEL_KO.get(m, m))
    t["순열 분포 초과"] = t.perm_p < 0.05
    t.columns = ["특징 집합", "모델", "관측 Macro F1", "순열 평균", "순열 95%", "순열 p", "p < 0.05"]
    A(md(t, {c: F3 for c in t.columns[2:6]}))
    npass = int((nc5.perm_p < 0.05).sum())
    A(f"\n- {len(nc5)}건 중 {npass}건이 p < 0.05(다중비교 보정 없음). V3·R3 단독과 V3+R3는 순열 분포 안에 있다. 넘는 것은 원시 레벨이나 여러 특징을 합친 조합이며 초과 폭은 0.03~0.09다.")
    A("- 순열 평균 자체가 높다(D3x 0.71). 라벨을 섞어도 점수가 유지된다는 것은 그 점수가 상태 구조에서 온다는 뜻이다.\n")
    A("### 식별 가능한 부분집합(같은 상태에 두 소재가 함께 있는 경우)\n")
    if len(ident):
        t = ident[["stratum", "class_a", "class_b", "masters_a", "masters_b", "n_a", "n_b", "features", "auc_master", "auc_master_lo", "auc_master_hi", "perm_p", "holm_p", "min_attainable_p"]].copy()
        t.columns = ["구간·상태", "소재 A", "소재 B", "MASTER A", "MASTER B", "시료 A", "시료 B", "특징", "AUC(원단 단위 제외 검증)", "구간 하한", "구간 상한", "순열 p", "Holm p", "도달 가능한 최소 p"]
        A(md(t, {c: F3 for c in t.columns[8:]}))
        A(f"\n- 소재 쌍 {len(ident) // 2}개(묶음 {ident.stratum.nunique()}개, 시료 {ev7['identifiable_samples']}개). 나일론 100% 대 면·나일론(E034-A1)에서 AUC 1.00이지만 원단이 3 대 8개라 보정 뒤에는 유의하지 않다. 같은 쌍이 다른 묶음(E034-A2, NA:34)에서는 재현되지 않았다.")
        A("- 이 부분집합 안에서도 구간 안 시간 흐름과 소재가 겹칠 수 있으므로, 통과하더라도 '상태 레벨이 같을 때'의 근거일 뿐이다.")
    A(f"- **E1 판정: {ev7.get('E1_status', '미확인')}.**\n")
    A("### 상태 이동 시험\n")
    A(f"한 소재가 여러 상태에서 측정된 경우, 한 상태의 원단을 모두 빼고 학습한 뒤 그 상태의 시료가 같은 소재로 분류되는지 본다(사례 {shift.case.nunique()}개, 기본 설정 모델). 소재 신호라면 상태가 바뀌어도 맞아야 한다.\n")
    t = shift.groupby(["feature_set", "model"]).recall_true_class.agg(["mean", "median", "min", "max"]).reset_index()
    t["model"] = t.model.map(M.MODEL_KO)
    t = t.pivot(index="feature_set", columns="model", values="mean").reindex(["NC1", "V0-seg", "V1", "V3", "R3", "V3+R3", "D3", "Z3", "D4"]).reset_index()
    t.columns = ["특징 집합"] + [f"같은 소재로 분류된 비율 평균 ({c})" for c in t.columns[1:]]
    A(md(t, {c: "{:.2f}" for c in t.columns[1:]}))
    A("\n- 보정 특징(V3·R3)은 새 상태로 옮기면 0.06~0.13만 맞는다(무작위 0.2 이하). 보정 뒤에도 상태 간 잔차가 소재 차이보다 크다는 뜻이며, S6에서 V3의 타당성이 검증된 상태 조합 안에서만 확인됐다는 판정과 맞는다.")
    A("- NC1이 0.76으로 가장 높은 것은 빠진 상태가 측정 순서상 같은 소재 사이에 끼어 있기 때문이다(교란의 또 다른 표현).\n")

    # ------------------------------------------------------------ 4. S8 설계
    A("## 4. S8 설계\n")
    A(f"- 대상: 스와치 {int(rows.n_eval.iloc[0]):,}개 전부. 특징값이 없는 시료도 평가에 포함한다(대치 또는 결측 그대로).")
    A("- 모델 9종: " + ", ".join(M.MODEL_KO[m] for m in models) + ". 모두 같은 fold, 같은 평가 지표. 클래스 가중 균형(지원하는 모델).")
    A(f"- 1단계: 기본 하이퍼파라미터로 전처리 {rows[['feature_set', 'version']].drop_duplicates().shape[0]}종 × 모델 9종 = {len(rows)}개 조합, 반복 {Rs}회 × 5-fold.")
    A(f"- 2단계: Nested Group CV(반복 {Rn}회 × 바깥 5 × 안쪽 4, 무작위 탐색 최대 {cm['nested']['n_iter']}개 + 기본값). 후보는 사전 지정 {len(cm['nested']['prespecified'])}개 + 1단계 상위 {cm['nested']['top_k']}개(전처리·판 중복 없이). "
      "'AUTO' 행은 바깥 fold마다 안쪽 점수가 가장 높은 조합을 골라 예측한 것으로, 후보 선택까지 포함한 추정이다.")
    A("- 확증 대상은 사전 지정한 주 경로(V3·R3 엄격판)뿐이다. 나머지 비교는 다중비교 보정이 없는 탐색이다.\n")
    t = pd.DataFrame([{"특징 집합": k, "분류": KIND[v["kind"]], "판": "엄격·후보" if len(v["versions"]) > 1 else "엄격", "특징 수": len(v["num"]) + len(v["cat"]), "내용": v["note"]} for k, v in FS.items()])
    A(md(t))
    A("\n- 엄격판: 근거가 확인된 값만(등급 C는 값 없음). 후보 포함판: 근거가 약한 기준값·차용 기준값으로 계산한 V3·R3도 채운다.")
    A("- '계측 기인 제외 복합'(D3x)은 S6에서 instrument로 분류한 특징 10개를 뺀 조합이다. 다만 `V0-seg`(원시 레벨)가 들어 있어 계측 상태 정보가 남는다(7장).\n")

    # ------------------------------------------------------------ 5. 1단계 결과
    A("## 5. 전처리별·모델별 성능(1단계)\n")
    A("### 5.1 전처리별 최고 모델\n")
    t = bs.sort_values("macro_f1", ascending=False)
    t = pd.DataFrame({"특징 집합": [name(a, b) for a, b in zip(t.feature_set, t.version)], "분류": t.kind.map(KIND), "최고 모델": t.model.map(M.MODEL_KO),
                      "Accuracy": t.accuracy, "Macro F1": t.macro_f1, "Balanced Acc.": t.balanced_accuracy,
                      "Macro F1 95% 구간": [ci(a, b) for a, b in zip(t.macro_f1_ci_lo, t.macro_f1_ci_hi)], "fold 표준편차": t.macro_f1_sd_folds,
                      "NC1과의 차": t.delta_macro_f1_vs_NC1_best, "차의 95% 구간": [ci(a, b) for a, b in zip(t.delta_vs_NC1_best_ci_lo, t.delta_vs_NC1_best_ci_hi)],
                      "모델 9종 평균": t.macro_f1_mean_all_models})
    A(md(t, {c: F3 for c in ("Accuracy", "Macro F1", "Balanced Acc.", "fold 표준편차", "모델 9종 평균")} | {"NC1과의 차": "{:+.3f}"}))
    A(f"\n- 'NC1과의 차'는 NC1 최고 모델({M.MODEL_KO[nc1b.model]}, {nc1b.macro_f1:.3f})과의 차이며, 구간은 같은 MASTER_ID 부트스트랩 표본으로 짝지어 계산했다. 유전율·유전율+두께 조합 가운데 구간 하한이 0을 넘는 것은 없다.")
    A("- 전체 수치(Accuracy·Macro F1·Balanced Accuracy, 모든 조합): `dielectric_only_results.csv`.\n")
    A("### 5.2 전처리 × 모델 Macro F1\n")
    piv = rows.pivot_table(index=["feature_set", "version"], columns="model", values="macro_f1")[models]
    piv = piv.assign(best=piv.max(axis=1)).sort_values("best", ascending=False).drop(columns="best").reset_index()
    t = pd.DataFrame({"특징 집합": [name(a, b) for a, b in zip(piv.feature_set, piv.version)]} | {M.MODEL_KO[m]: piv[m] for m in models})
    A(md(t, {M.MODEL_KO[m]: "{:.2f}" for m in models}))
    A("")
    for metric, lab in (("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced Accuracy")):
        pv = rows.pivot_table(index=["feature_set", "version"], columns="model", values=metric)[models].reset_index()
        pv = pv.set_index(["feature_set", "version"]).loc[list(zip(piv.feature_set, piv.version))].reset_index()
        t = pd.DataFrame({"특징 집합": [name(a, b) for a, b in zip(pv.feature_set, pv.version)]} | {M.MODEL_KO[m]: pv[m] for m in models})
        A(f"<details><summary>전처리 × 모델 {lab}</summary>\n")
        A(md(t, {M.MODEL_KO[m]: "{:.2f}" for m in models}))
        A("\n</details>\n")
    A("읽는 법:\n")
    A(f"- **원시 레벨(V0)**: {S('V0-seg').macro_f1:.2f}. 계측 상태 레벨을 그대로 담고 있어 NC1-레벨({S('NC1-레벨').macro_f1:.2f})보다 낮다. 즉 원시 레벨의 점수는 상태 레벨로 설명된다.")
    A(f"- **기존 ΔC(V1)**: {S('V1').macro_f1:.2f}. 기록된 Baseline의 잡음 때문에 원시 레벨보다도 낮다.")
    A(f"- **V3·R3**: 엄격판 {S('V3').macro_f1:.2f}·{S('R3').macro_f1:.2f}, 후보 포함판 {S('V3', 'candidate').macro_f1:.2f}·{S('R3', 'candidate').macro_f1:.2f}. 상태 오프셋을 뺀 뒤에는 소재 구분력이 거의 남지 않는다.")
    A(f"- **M3·Z3(상태별 중앙값·표준화)**: {S('M3').macro_f1:.2f}·{S('Z3').macro_f1:.2f}. 상태 안에서 소재가 한 가지인 경우가 많아, 상태 중앙값을 빼면 소재 차이도 함께 빠진다.")
    A(f"- **V5·R5(쌍 오프셋)**: {S('V5-pair').macro_f1:.2f}·{S('R5-pair').macro_f1:.2f}. 값이 있는 시료가 적다(활용률 8장).")
    A(f"- **복합**: V3+R3 {S('V3+R3').macro_f1:.2f}(후보 {S('V3+R3', 'candidate').macro_f1:.2f}), D3 {S('D3').macro_f1:.2f}, D3x {S('D3x').macro_f1:.2f}. 원시 레벨을 넣는 순간 점수가 뛴다.")
    A(f"- **두께 결합**: 두께를 더하면 대부분 낮아진다(9장). 두께 단독은 {nc4b.macro_f1:.2f}.\n")

    # ------------------------------------------------------------ 6. Nested
    A("## 6. Nested Group CV(정밀 탐색)\n")
    t = nr.copy()
    t = pd.DataFrame({"후보": [a if s == "nested_auto" else name(a, b) for a, b, s in zip(t.feature_set, t.version, t.stage)],
                      "모델": [M.MODEL_KO.get(m, m) for m in t.model], "선정": t.candidate_source,
                      "Accuracy": t.accuracy, "Macro F1": t.macro_f1, "Balanced Acc.": t.balanced_accuracy,
                      "Macro F1 95% 구간": [ci(a, b) for a, b in zip(t.macro_f1_ci_lo, t.macro_f1_ci_hi)], "fold 표준편차": t.macro_f1_sd_folds,
                      "NC1과의 차": t.delta_macro_f1_vs_NC1_best, "차의 95% 구간": [ci(a, b) for a, b in zip(t.delta_vs_NC1_best_ci_lo, t.delta_vs_NC1_best_ci_hi)],
                      "두께 단독과의 차": t.delta_macro_f1_vs_NC4_best})
    A(md(t, {c: F3 for c in ("Accuracy", "Macro F1", "Balanced Acc.", "fold 표준편차")} | {"NC1과의 차": "{:+.3f}", "두께 단독과의 차": "{:+.3f}"}))
    A(f"\n- 비교 기준 NC1은 Nested 안에서 로지스틱·히스토그램 GB 중 안쪽 fold로 고른 것({nc1n:.3f})이다.")
    pk = picks[picks.pool == "AUTO-유전율"].groupby(["feature_set", "version", "model"]).size().sort_values(ascending=False)
    A("- AUTO-유전율이 바깥 fold에서 고른 조합: " + ", ".join(f"{name(a, b)}·{M.MODEL_KO[m]} {n}회" for (a, b, m), n in pk.items()) + f" (총 {Rn * 5}회). 두께 포함 후보는 한 번도 선택되지 않아 AUTO-유전율+두께와 결과가 같다.")
    gain = (nr[nr.stage == "nested"].inner_macro_f1_mean - nr[nr.stage == "nested"].inner_default_macro_f1_mean)
    A(f"- 하이퍼파라미터 탐색의 이득(안쪽 fold 기준 최고 − 기본값)은 평균 {gain.mean():+.3f}, 최대 {gain.max():+.3f}다. 탐색으로 결론이 바뀌지 않는다. fold별 선택값: `nested_best_params.csv`.")
    A(f"- **주 경로(V3·R3 엄격판) 판정**: 안쪽 fold 선택 Macro F1 {auto_p.macro_f1:.3f}, NC1과의 차 {auto_p.delta_macro_f1_vs_NC1_best:+.3f}(구간 {ci(auto_p.delta_vs_NC1_best_ci_lo, auto_p.delta_vs_NC1_best_ci_hi)}). 구간 전체가 0 아래이므로 **E3(대조를 넘지 못함)**.\n")

    A("### 6.1 소재별 Precision / Recall / F1\n")
    keyc = [("nested", "V3", "strict", "HGB"), ("nested", "R3", "strict", "HGB"), ("nested", "V3+R3", "strict", "HGB"), ("nested", "D3", "strict", "HGB"),
            ("nested_auto", "AUTO-유전율", "선택", "안쪽 fold 선택"), ("nested", "NC1", "strict", "HGB"), ("nested", "NC4", "strict", "HGB")]
    t = []
    for st, fs, ver, m in keyc:
        g = pcs[(pcs.stage == st) & (pcs.feature_set == fs) & (pcs.version == ver) & (pcs.model == m)].set_index("class").reindex(classes)
        if g.f1.isna().all():
            continue
        r = {"후보": fs if st == "nested_auto" else f"{fs}·{M.MODEL_KO.get(m, m)}"}
        for c in classes:
            r[c] = f"{g.precision[c]:.2f} / {g.recall[c]:.2f} / {g.f1[c]:.2f}"
        t.append(r)
    A(md(pd.DataFrame(t)))
    A("\n칸은 Precision / Recall / F1(Nested, 반복 평균). 모든 조합의 소재별 지표: `per_class_metrics.csv`.\n")
    A("### 6.2 혼동행렬\n")
    for st, fs, ver, m, ttl in (("nested_auto", "AUTO-유전율", "선택", "안쪽 fold 선택", "유전율 모델(안쪽 fold 선택)"), ("nested", "V3+R3", "strict", "HGB", "주 경로 V3+R3 엄격판·히스토그램 GB"),
                                ("nested", "NC1", "strict", "HGB", "대조 NC1·히스토그램 GB")):
        g = cfm[(cfm.stage == st) & (cfm.feature_set == fs) & (cfm.version == ver) & (cfm.model == m)]
        pv = g.pivot(index="true", columns="pred", values="row_share").reindex(index=classes, columns=classes)
        cn = g.pivot(index="true", columns="pred", values="count_mean").reindex(index=classes, columns=classes)
        t = pd.DataFrame({"실제 \\ 예측": classes} | {c: [f"{cn.loc[r_, c]:.0f} ({100 * pv.loc[r_, c]:.0f}%)" for r_ in classes] for c in classes})
        A(f"**{ttl}** — 시료 수(행 비율), 반복 평균\n")
        A(md(t))
        A("")
    A("모든 조합의 혼동행렬: `confusion_matrices.csv`.\n")
    A("### 6.3 fold별 성능과 표준편차\n")
    t = []
    for st, fs, ver, m in keyc:
        g = fsc[(fsc.stage == st) & (fsc.feature_set == fs) & (fsc.version == ver) & (fsc.model == m)]
        if not len(g):
            continue
        t.append({"후보": fs if st == "nested_auto" else f"{fs}·{M.MODEL_KO.get(m, m)}", "fold 수": len(g), "Macro F1 평균": g.macro_f1.mean(), "표준편차": g.macro_f1.std(ddof=1),
                  "최소": g.macro_f1.min(), "최대": g.macro_f1.max(), "Accuracy 평균": g.accuracy.mean(), "Accuracy 표준편차": g.accuracy.std(ddof=1)})
    A(md(pd.DataFrame(t), {c: F3 for c in ("Macro F1 평균", "표준편차", "최소", "최대", "Accuracy 평균", "Accuracy 표준편차")}))
    A("\n- fold별 평균은 fold 밖 예측을 모아 계산한 값(6장 표)보다 낮게 나온다. 면·폴리가 fold당 원단 하나라 그 fold의 F1이 0이 되기 쉽기 때문이다.")
    A("- fold 사이 변동이 크다(표준편차 0.05~0.12). MASTER_ID 52개로는 0.05 이하의 차이를 가릴 수 없다. 모든 fold 점수: `fold_scores.csv`.\n")

    # ------------------------------------------------------------ 7. 중요도
    A("## 7. 특징 중요도\n")
    A("바깥 시험 fold에서 계산한 순열 중요도(Macro F1 감소, 반복 0의 5-fold 평균, 기본 설정 모델). 로지스틱은 표준화 계수 절댓값, 랜덤 포레스트는 불순도 감소도 함께 저장했다(`feature_importance.csv`).\n")
    for fs in cm["importance"]["feature_sets"]:
        g = imp[imp.feature_set == fs].pivot(index="feature", columns="model", values="perm_importance_mean")
        role = imp[imp.feature_set == fs].drop_duplicates("feature").set_index("feature").role
        g = g.assign(m=g.mean(axis=1)).sort_values("m", ascending=False).head(8)
        t = pd.DataFrame({"특징": g.index, "분류": role.reindex(g.index).to_numpy()} | {M.MODEL_KO[m]: g[m].to_numpy() for m in cm["importance"]["models"]})
        A(f"**{fs}** (상위 8개)\n")
        A(md(t, {M.MODEL_KO[m]: "{:+.3f}" for m in cm["importance"]["models"]}))
        A("")
    A("- 어느 조합에서나 `V0-seg`(원시 주 레벨)가 1위다. 이 값은 계측 상태 레벨과 거의 같은 정보이므로, 복합 특징의 점수는 소재가 아니라 상태에서 온 부분이 크다.")
    A("- `D3x+inst`에서 `f_capdac_fixed`(CAPDAC 모드)가 2위다. 계측 기인 특징은 소재 모델 입력에서 빼야 한다는 S6 분류와 일치한다.")
    A("- 두께의 순열 중요도는 fold 간 표준편차가 평균보다 크다(도움이 되는 fold와 해가 되는 fold가 섞임).\n")

    # ------------------------------------------------------------ 8. 엄격 vs 후보, 활용률
    A("## 8. 엄격판 대 후보 포함판, 데이터 활용률\n")
    t = svc.groupby("feature_set").agg(strict=("macro_f1_strict", "mean"), cand=("macro_f1_candidate", "mean"), d=("delta_candidate_minus_strict", "mean"),
                                        dmin=("delta_candidate_minus_strict", "min"), dmax=("delta_candidate_minus_strict", "max"),
                                        sig=("delta_ci_lo", lambda x: int(((x > 0)).sum())), sigm=("delta_ci_hi", lambda x: int((x < 0).sum())),
                                        cs=("accuracy_gradeC_strict", "mean"), cc=("accuracy_gradeC_candidate", "mean"),
                                        as_=("accuracy_gradeAB_strict", "mean"), ac=("accuracy_gradeAB_candidate", "mean")).reset_index()
    t.columns = ["특징 집합", "엄격판 Macro F1(모델 9종 평균)", "후보 포함판", "차(후보 − 엄격)", "모델별 차 최소", "최대", "구간이 0 위인 모델 수", "0 아래인 모델 수",
                 "등급 C 정확도(엄격)", "등급 C 정확도(후보)", "등급 A·B 정확도(엄격)", "등급 A·B 정확도(후보)"]
    A(md(t, {c: F3 for c in t.columns[1:3]} | {c: "{:+.3f}" for c in t.columns[3:6]} | {c: "{:.2f}" for c in t.columns[8:]}))
    nC = int(svc.n_gradeC.iloc[0])
    A(f"\n- 같은 모델·같은 fold에서 비교했다. 등급 C 시료는 {nC}개다.")
    A("- 후보 값은 V3·R3만 쓰는 조합(V3+R3, R3)에서 등급 C 시료의 정확도를 올린다(값이 없어 대치되던 시료에 값이 생기기 때문). 원시 레벨이 이미 들어간 조합(D3·D3x)에서는 차이가 없거나 조금 낮다.")
    A("- 다만 후보 값이 올려 주는 정확도가 소재 정보인지 '후보 값이 붙는 상태'의 정보인지는 가릴 수 없다. 두 판 모두 NC1 아래이므로 어느 쪽을 써도 결론은 같다.\n")
    A("### 데이터 활용률\n")
    u = util[util.kind.isin(["diel", "thick"])].copy()
    t = pd.DataFrame({"특징 집합": [name(a, b) for a, b in zip(u.feature_set, u.version)], "평가 시료": u.n_evaluated, "주 특징값 있음(전체 추정)": u.n_with_feature_full_fit,
                      "비율 %": u.pct_with_feature_full_fit, "fold 안 재추정 뒤 시험 시료 비율 %": u.pct_with_feature_fold_fit_test,
                      "정확도(전체)": u.accuracy_all, "정확도(값 있음)": u.accuracy_with_feature, "정확도(값 없음)": u.accuracy_without_feature})
    A(md(t, {"비율 %": "{:.1f}", "fold 안 재추정 뒤 시험 시료 비율 %": "{:.1f}", "정확도(전체)": "{:.2f}", "정확도(값 있음)": "{:.2f}", "정확도(값 없음)": "{:.2f}"}))
    A("\n- 모든 전처리에서 평가 시료는 1,678개(100%)다. '값 있음'은 그 전처리의 주 특징이 계산된 시료다. 값이 없는 시료는 대치값이나 결측 표시로 예측했다.")
    A("- **값이 있느냐 없느냐가 소재를 알려 주는 경우가 있다.** `V5-pair`·`R5-pair`는 값이 있는 388개가 전부 나일론 100%라 '값 있음' 정확도가 1.00이다(값이 아니라 값의 유무로 맞힌 것). "
      "후보 포함판에서 끝까지 값이 없는 35개는 32개가 면 100%라 '값 없음' 정확도가 0.84다. 결측 여부·등급만 쓴 NC3가 0.79인 것과 같은 현상이며, 이런 점수는 소재 근거가 아니다.\n")

    # ------------------------------------------------------------ 9. 두께
    A("## 9. 두께: 단독, 추가\n")
    t = th.groupby(["base", "with_thickness", "version"]).agg(b=("macro_f1_base", "mean"), w=("macro_f1_with_thickness", "mean"), g=("gain_from_thickness", "mean"),
                                                             gmin=("gain_from_thickness", "min"), gmax=("gain_from_thickness", "max"), n4=("macro_f1_thickness_only_NC4", "mean"),
                                                             npos=("gain_from_thickness", lambda x: int((x > 0).sum()))).reset_index()
    t["version"] = t.version.map(VER)
    t.columns = ["기준 특징", "두께 추가", "판", "기준 Macro F1(모델 9종 평균)", "두께 추가 뒤", "두께 추가 효과", "모델별 최소", "최대", "두께 단독(NC4) 평균", "좋아진 모델 수(9종 중)"]
    A(md(t, {c: F3 for c in ("기준 Macro F1(모델 9종 평균)", "두께 추가 뒤", "두께 단독(NC4) 평균")} | {c: "{:+.3f}" for c in ("두께 추가 효과", "모델별 최소", "최대")}))
    A(f"\n- 두께 단독(NC4): 최고 {nc4b.macro_f1:.2f}({M.MODEL_KO[nc4b.model]}), Nested 히스토그램 GB {N('NC4', 'strict', 'HGB').macro_f1:.2f}. 무작위 추측({chance['uniform_macro_f1']:.2f}) 근처다.")
    A("- 두께를 더하면 레벨이 들어간 조합(V0-seg, D3, D3x)에서는 크게 낮아지고, V3·R3 단독에서는 선형·SVM 계열 일부에서만 오른다(9종 중 2~4종). 두께는 MASTER_ID마다 값이 하나라, 나무 모델이 훈련 원단의 두께를 외워 버리고 새 원단에서 틀린다(원단 식별자 구실).")
    A("- 두께 정규화(V3/두께, R3/두께; D5)도 같은 이유로 이득이 없다. 두께 포함 조합은 유전율 단독 추천안에 넣지 않는다. 멀티모달에서 두께를 쓸 때는 별도 입력으로 넣고 NC4를 함께 대조한다.\n")

    # ------------------------------------------------------------ 10. 증분
    A("## 10. 계측 상태를 아는 모델에 유전율을 더하면 늘어나는가(증분 검증)\n")
    t = []
    for fs in ("NC1+V3R3", "NC1+D3x"):
        if not (rows.feature_set == fs).any():
            continue
        for m in models:
            r = S(fs, "strict", m)
            t.append({"조합": fs, "모델": M.MODEL_KO[m], "Macro F1": r.macro_f1, "같은 모델의 NC1": r.NC1_macro_f1, "증분": r.delta_macro_f1_vs_NC1,
                      "증분 95% 구간": ci(r.delta_vs_NC1_ci_lo, r.delta_vs_NC1_ci_hi), "구간이 0 위": bool(r.delta_vs_NC1_ci_lo > 0)})
    inc = pd.DataFrame(t)
    if len(inc):
        A("NC1의 입력에 유전율 특징을 더한 모델과 같은 모델의 NC1을 같은 fold에서 비교했다. 융합에서 유전율이 줄 수 있는 몫을 가장 직접 보여 주는 비교다(참고 분석, 기본 설정).\n")
        A(md(inc, {"Macro F1": F3, "같은 모델의 NC1": F3, "증분": "{:+.3f}"}))
        npos = int(inc["구간이 0 위"].sum())
        A(f"\n- {len(inc)}건 중 증분 구간이 0을 넘는 것은 {npos}건, 증분 평균은 NC1+V3R3 {inc[inc.조합 == 'NC1+V3R3'].증분.mean():+.3f}, NC1+D3x {inc[inc.조합 == 'NC1+D3x'].증분.mean():+.3f}다. "
          + ("계측 상태를 이미 아는 모델에 유전율을 더해도 일관된 이득이 없다. 다만 NC1이 이미 0.94라 더 오를 여지가 작고, 이 비교로 '소재 정보가 없다'고 말할 수는 없다.\n" if npos <= 2 else "일부 모델에서 이득이 보이지만 탐색 결과이며 다중비교 보정이 없다.\n"))

    # ------------------------------------------------------------ 11. 융합
    A("## 11. 멀티모달 융합에서의 활용 검토(S9는 실행하지 않음)\n")
    A("### 11.1 fold 밖 예측 확률의 질\n")
    t = fready[["candidate", "accuracy", "log_loss", "log_loss_gain_vs_prior", "brier", "ece", "accuracy_grade_A", "accuracy_grade_B", "accuracy_grade_C", "spearman_conf_vs_correct"]].copy()
    t.columns = ["후보", "Accuracy", "로그 손실", "사전확률 대비 개선", "Brier", "ECE", "등급 A 정확도", "등급 B", "등급 C", "conf와 정답 여부의 순위상관"]
    A(md(t, {c: F3 for c in t.columns[1:]}))
    A(f"\n- 사전확률(소재 비율)만 쓴 로그 손실은 {fready.log_loss_prior_only.iloc[0]:.3f}다. **V3·R3 단독 확률은 이보다 나쁘다**(개선이 음수). 그대로 곱하거나 평균하면 다른 모달리티의 확률을 흐린다.")
    A("- D3·D3x의 확률은 사전확률보다 낫지만, 그 정보는 NC1(로그 손실 0.24)이 이미 더 잘 준다. 즉 융합에서 이 확률이 기여한다면 계측 상태가 기여하는 것이다.")
    A("- 신뢰도 `conf_cont`와 정답 여부의 상관은 −0.2~+0.2로 약하다. 현재 자료에서는 conf가 '맞을 가능성'을 가려 주지 못하므로, conf 가중이 이득인지는 S9에서 가중 없는 경우와 비교해 정한다.\n")
    A("### 11.2 권고\n")
    A("1. **폐기하지 않고 낮은 가중으로 넣는다.** 유전율 확률의 가중은 안쪽 fold에서 격자 "
      f"{rec['fusion_inputs']['weight_grid']} 중에서 고르고, **0을 반드시 포함**한다. 선택 결과가 0이면 그 fold에서는 유전율을 쓰지 않은 것으로 기록한다.")
    A("2. **융합에 넣을 유전율 입력은 두 가지를 따로 시험한다.** (a) 상태 제거 특징만: `V3`·`R3`(엄격판, 후보 포함판) — 소재 신호가 있다면 여기에 있다. 점수는 낮지만 교란이 가장 적다. "
      "(b) 레벨 포함 복합 `D3x` — 점수는 높지만 계측 상태를 읽는다. (b)로 얻은 이득은 소재 근거로 쓰지 않는다.")
    A("3. **대조를 같은 조건으로 함께 돌린다.** 분광(+현미경) 단독, + 유전율, + NC1 확률, + NC2 확률, + NC4(두께)를 같은 fold에서 비교하고, '+ 유전율'의 이득이 '+ NC1'의 이득보다 클 때만 유전율의 기여(E2)로 본다. NC1·NC2·NC4의 fold 밖 확률을 이 목적으로 저장했다.")
    A("4. **분광·현미경에도 측정 순서 교란이 있는지 먼저 본다.** 같은 날 같은 순서로 측정했다면 분광 모델도 세션 정보를 읽을 수 있다. 공통 split_manifest와 NC1을 그대로 쓸 수 있다.")
    A("5. **의류(S10)에서는 상태 정보가 통하지 않는다고 가정한다.** 의류 70개의 계측 상태 분포는 스와치와 다르다(`confound_의류_소재x구간x상태.csv`). 레벨을 읽는 모델은 의류에서 무너질 가능성이 높으므로, 의류 평가에는 (a) 입력을 기본으로 하고 (b)는 참고로만 본다.")
    A("6. 계측 기인 특징 10개(`" + "`, `".join(M.INSTRUMENT) + "`)는 소재 모델 입력에서 제외한다.\n")
    A("### 11.3 융합용 산출물\n")
    A(f"- 특징 데이터셋: `outputs/s08_dielectric_only/fusion_inputs/diel_features_swatch.parquet`(1,678행)·`diel_features_garment.parquet`(70행), csv 동일. 라벨 열 없음(라벨·fold는 split_manifest에서 `task_id`로 결합). "
      "V3·R3 엄격/후보, V0-seg, M3·MR3·Z3, V5·R5, mixed 특징 7개, 두께, 등급, conf, σ, 검증 범위 표시 포함.")
    A("- 주의: 이 파일의 `M3`·`MR3`·`Z3`·`V5-pair`·`R5-pair`·`conf_cont`는 전체 시료로 맞춘 값이다. 융합 학습에서는 `silsok_fdc.modeling.assemble(판, 분할 ID, 열)`로 fold 안에서 다시 맞춘 값을 쓴다.")
    A(f"- fold 밖 예측 확률: `outputs/s08_dielectric_only/oof/` {len(oofi)}개 파일(`oof_index.csv`). Nested 후보 {int((oofi.stage == 'nested').sum())}개 + 안쪽 fold 선택 {int((oofi.stage == 'nested_auto').sum())}개(반복 {Rn}회) + 전처리별 최고 모델(반복 {Rs}회). "
      "열: task_id, sample_id, master_id, repeat, outer_fold, y_true, 소재별 확률, pred.")
    A("- 의류에 대한 예측 확률은 만들지 않았다(S10에서 스와치 전체로 학습한 뒤 한 번만 계산).\n")

    # ------------------------------------------------------------ 12. 추천
    A("## 12. 최종 유전율 특징 추천안\n")
    t = pd.DataFrame([
        {"용도": "소재 신호 후보(주 경로)", "특징": "V3, R3 엄격판", "근거": f"상태 오프셋 제거. 단독 Macro F1 {v3h.macro_f1:.2f}·{r3h.macro_f1:.2f}로 낮지만 계측 상태를 직접 읽지 않는다", "주의": "검증된 상태 조합 밖에서는 타당성 미확인. 상태 이동 시험 0.06~0.13"},
        {"용도": "소재 신호 후보(탐색)", "특징": "V3, R3 후보 포함판", "근거": f"등급 C {nC}개에도 값이 생긴다. V3+R3 조합에서 엄격판보다 {S('V3+R3', 'candidate').macro_f1 - S('V3+R3').macro_f1:+.2f}", "주의": "이득이 소재인지 상태인지 구분 불가. 엄격판과 항상 함께 보고"},
        {"용도": "보조(레벨 포함, 탐색)", "특징": "D3x = V3·R3 + V0-seg + M3·Z3 + mixed 7개", "근거": f"유전율 특징 중 최고({S('D3x').macro_f1:.2f}). 순열 대조 NC5를 넘은 조합 중 하나(p = 0.001)", "주의": "점수 대부분이 계측 상태. NC1 대조 없이 쓰지 않는다. 의류에는 기본 입력으로 쓰지 않는다"},
        {"용도": "제외", "특징": "두께 결합(D5, +TH), 두께 정규화", "근거": "두께를 더하면 낮아진다(원단 식별자 구실)", "주의": "두께는 멀티모달에서 별도 입력 + NC4 대조"},
        {"용도": "제외", "특징": "계측 기인 특징 10개, 결측 표시, 등급", "근거": "소재가 아닌 계측 조건. NC2·NC3로만 사용", "주의": "신뢰도 가중(conf)에는 사용할 수 있다"},
        {"용도": "보류", "특징": "V1(기존 ΔC), V2, M3·MR3·Z3 단독, V5·R5", "근거": "단독 0.23~0.33. 비교용으로 유지", "주의": "삭제하지 않는다"},
    ])
    A(md(t))
    A("\n- 감도 보정은 S6 판정대로 식별 불가 상태로 두었다(G3 미생성).")
    A("- 모델은 히스토그램 GB 또는 LightGBM(결측을 그대로 처리)과 로지스틱 회귀(교란이 적은 선형 기준)를 함께 쓴다.\n")

    # ------------------------------------------------------------ 13. 증거 등급
    A("## 13. 증거 등급(계획 v3 §14)\n")
    t = pd.DataFrame([
        {"등급": "E1 상태 안 소재 신호", "판정": ev7.get("E1_status", "미확인"), "근거": ev7["E1_detail"]},
        {"등급": "E2 융합에서의 증분", "판정": "미판정", "근거": "S9 미실행"},
        {"등급": "E3 음성 대조를 넘지 못함", "판정": "해당" if rec["evidence"]["E3_primary_not_above_NC1"] else "해당 없음",
         "근거": f"주 경로 {auto_p.macro_f1:.3f} 대 NC1 {nc1n:.3f}, 차 {auto_p.delta_macro_f1_vs_NC1_best:+.3f}({ci(auto_p.delta_vs_NC1_best_ci_lo, auto_p.delta_vs_NC1_best_ci_hi)}). 원시 레벨·ΔC·복합 특징도 모두 NC1 아래"},
    ])
    A(md(t))
    A("\n보고에 쓸 수 있는 문장: \"현재 자료에서 유전율 단독 분류 성능은 계측 상태만으로 얻는 성능을 넘지 않는다. 소재와 측정 순서가 겹쳐 있는 현재 자료로는 유전율 자체의 소재 구분력을 평가할 수 없었다.\" "
      "쓸 수 없는 문장: \"유전율로 소재를 80% 맞춘다\"(D3x의 0.80은 계측 상태에서 온 점수다), \"유전율에는 소재 정보가 없다\"(교란 때문에 평가하지 못한 것이지 없다고 확인한 것이 아니다).\n")

    # ------------------------------------------------------------ 14. 한계
    A("## 14. 한계\n")
    A("- 소재와 측정 순서·계측 구간이 거의 완전히 겹친다. 어떤 분석으로도 현재 자료만으로는 둘을 분리할 수 없다. 이 보고서의 모든 유전율 점수는 상한이 아니라 '교란이 섞인 값'이다.")
    A("- MASTER_ID 52개(면·폴리 5개). 구간이 넓고(Macro F1 ±0.05~0.10), fold 간 변동이 크다.")
    A("- 주 경로 외의 비교(전처리 40여 종 × 모델 9종)는 다중비교 보정이 없는 탐색이다. 1단계 최고 점수는 선택 편향이 있으며, 그래서 Nested의 안쪽 fold 선택(AUTO) 값을 함께 제시했다.")
    A("- 1단계와 중요도·상태 이동 시험은 기본 하이퍼파라미터다. Nested 탐색 폭은 조합당 최대 21개다.")
    A("- NC5는 소재가 섞인 묶음이 적어 검정력이 낮다. 식별 가능한 부분집합은 시료 373개, 소재 쌍 5개뿐이다.")
    A("- 반복 0의 바깥 fold만 분광 프로젝트와 같다. 반복 1~9는 이 프로젝트에서 만든 분할이며, 분광·현미경에서 같은 manifest를 써야 일치한다.")
    A("- 의류 70개는 평가하지 않았다. 스와치에서의 결론이 의류로 옮겨 간다는 근거는 아직 없다.")
    A("- 추가 측정 없이 E1을 확정할 방법은 없다. 가능하다면 소재를 무작위 순서로 섞은 소규모 재측정(예: 소재당 원단 3~4종, 한 세션)이 가장 적은 비용으로 이 한계를 푼다(이번 범위 밖, 참고).\n")

    # ------------------------------------------------------------ 15. 산출물
    A("## 15. 산출물과 재현\n")
    A("| 요구 항목 | 파일 |\n|---|---|")
    for a, b in [
        ("전처리별·모델별 Accuracy / Macro F1 / Balanced Accuracy", "`s08_dielectric_only/dielectric_only_results.csv`, `preprocessing_summary.csv`"),
        ("소재별 Precision / Recall / F1", "`s08_dielectric_only/per_class_metrics.csv`"),
        ("혼동행렬", "`s08_dielectric_only/confusion_matrices.csv`"),
        ("Fold별 성능·표준편차", "`s08_dielectric_only/fold_scores.csv`(결과표의 `macro_f1_sd_folds`)"),
        ("음성 대조 모델 비교", "`s07_confound_controls/negative_controls.csv`·`_summary.csv`, `nc5_permutation.csv`, `nc5_null_distribution.parquet`"),
        ("특징 중요도·Permutation Importance", "`s08_dielectric_only/feature_importance.csv`·`_folds.csv`"),
        ("주요 후보별 OOF 예측 확률", "`s08_dielectric_only/oof/*.parquet`, `oof_index.csv`"),
        ("공통 split_manifest", "`s07_confound_controls/split_manifest.csv`, `split_manifest_master.csv`, `split_manifest_meta.json`, `split_validation.csv`"),
        ("전처리·모델별 데이터 활용률", "`s08_dielectric_only/utilization.csv`, `s07_confound_controls/fold_refit_coverage.csv`"),
        ("최종 유전율 특징 추천안", "이 보고서 12장, `s08_dielectric_only/recommendation.json`"),
        ("융합용 특징 데이터셋·예측 확률", "`s08_dielectric_only/fusion_inputs/`, `oof/`, `fusion_readiness.csv`"),
        ("교란 정량·교차표", "`s07_confound_controls/confound_metrics.csv`, `confound_tables.xlsx`, `identifiable_subsets.csv`, `state_shift_test.csv`, `evidence_grade.json`"),
        ("엄격판 대 후보 포함판, 두께 비교", "`s08_dielectric_only/strict_vs_candidate.csv`, `thickness_ablation.csv`"),
        ("Nested 탐색 기록", "`s08_dielectric_only/nested_results.csv`, `nested_best_params.csv`, `nested_auto_selection.csv`"),
        ("실행 코드·설정", "`scripts/s07_confound_controls.py`, `s08_dielectric_only.py`, `s08b_report_figures.py`, `make_report_s7_s8.py`, `run_s7_s8.sh`; `src/silsok_fdc/modeling.py`, `splits.py`; `config/modeling.yaml`"),
        ("테스트", "`tests/test_s7_s8.py` 외. 결과는 `outputs/report_s7_s8/test_results.txt`"),
        ("그래프(PNG 300 DPI + SVG)", "`outputs/report_s7_s8/figures/`"),
    ]:
        A(f"| {a} | {b} |")
    A("\n경로는 `~/silsok-fdc-v3/outputs/` 기준이다.\n")
    figs = sorted(p.stem for p in (rep / "figures").glob("*.png")) if (rep / "figures").exists() else []
    if figs:
        A("### 그림\n")
        for f in figs:
            A(f"![{f}](figures/{f}.png)\n")
    A("### 재현\n")
    A("```bash\ncd ~/silsok-fdc-v3\nbash scripts/run_s7_s8.sh        # 중단 뒤 다시 실행하면 저장된 결과에서 이어서 진행\n~/silsok-analysis/.env/bin/python -I -m pytest tests -q\n```\n")
    A(f"- 설정 해시(modeling.yaml): `{cm['_sha256'][:16]}…`. 난수는 작업 키에서 결정되므로 실행 순서·병렬 수와 무관하게 같은 결과가 나온다.")
    A("- 계산 시간(8코어): S7 음성 대조·NC5 순열 약 2.5시간, S8 1단계 약 35분, Nested 약 1.5시간.")
    (rep / "REPORT_S7_S8.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[report S7–S8] {rep / 'REPORT_S7_S8.md'} ({len(L)}줄)", flush=True)


if __name__ == "__main__":
    main()
