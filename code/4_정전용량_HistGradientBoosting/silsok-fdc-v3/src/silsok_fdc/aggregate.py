"""S5 — 시료 단위 집계, 등급, 불확실성 (계획 v3 §6). 라벨을 쓰지 않는다.

sigma_repeat·sigma_ref 는 시료 측정에서 추정하므로 모델링 때는 훈련 fold 시료만으로 다시 추정한다
(repeat_sigma 의 fit_tasks 인자).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import variants as V
from .baselines import sigma0

KEY_POLICY_VARIANTS = ["V0-seg", "V1", "V3", "R3", "Z3"]
BASELINE_DEPENDENT = ["V2", "V3", "V3-loc", "V3-trim", "R3", "R3-loc", "R3-log"]


def select_policies(runs: pd.DataFrame, rep_ids: set) -> pd.DataFrame:
    """정책 A1–A4의 선택 run. runs: 본실험 run(시료당 1개 이상)."""
    r = runs.sort_values("started_at")
    cond = V.a2_condition(r)
    rep = r[r.run_id.isin(rep_ids)].set_index("task_id")
    out = pd.DataFrame(index=rep.index)
    out["run_A1"] = rep.run_id
    a2 = V.select_a2_runs(r, rep_ids)
    out["run_A2"] = a2
    rep_ok = V.a2_condition(rep)
    any_ok = r[cond].groupby("task_id").size().reindex(out.index).fillna(0).astype(int)
    out["n_runs_condition_met"] = any_ok
    out["selection_reason"] = np.where(rep_ok.to_numpy(), "대표 run이 조건 충족(안정·앵커 상태)",
                                       np.where(any_ok.to_numpy() > 0, "대표 run 미충족 → 시간상 가장 이른 조건 충족 run",
                                                "조건 충족 run 없음 → 대표 run 유지(미확정)"))
    out["grade"] = np.where(rep_ok.to_numpy(), "A", np.where(any_ok.to_numpy() > 0, "B", "C"))
    last_pass = r[(r.qc_status == "PASS") & (r.n_valid > 0)].groupby("task_id").run_id.last()
    out["run_A3"] = last_pass.reindex(out.index)
    out["runs_A4"] = r[cond].groupby("task_id").run_id.agg(" ".join).reindex(out.index)
    out["n_runs_total"] = r.groupby("task_id").size().reindex(out.index)
    out["n_runs_valid"] = r[r.n_valid > 0].groupby("task_id").size().reindex(out.index).fillna(0).astype(int)
    return out.reset_index()


def repeat_sigma(pv: pd.DataFrame, variant: str, band_of_state: dict, min_pairs: int,
                 fit_tasks: set | None = None) -> dict:
    """같은 시료·같은 상태 안정 쌍에서 재현성 sigma = 1.4826 × median|차| / sqrt(2).

    레벨대(앵커 중심 삼분위)별로 구하고, 쌍이 min_pairs 미만이면 전체 풀 값을 쓴다.
    단위는 변형의 단위를 따른다(pF, 비, z).
    """
    d = pv[(pv.pair_kind == "same_state") & (pv.both_stable == 1) & pv[f"d_{variant}"].notna()]
    if fit_tasks is not None:
        d = d[d.task_id.isin(fit_tasks)]
    x = d[f"d_{variant}"].to_numpy()
    pooled = sigma0(x) / np.sqrt(2) if x.size else np.nan
    res = {"pooled": pooled, "n_pooled": int(x.size)}
    band = d.state_a.map(band_of_state)
    for b in ("low", "mid", "high"):
        xb = x[(band == b).to_numpy()]
        res[b] = sigma0(xb) / np.sqrt(2) if xb.size >= min_pairs else pooled
        res[f"n_{b}"] = int(xb.size)
        res[f"{b}_is_pooled"] = bool(xb.size < min_pairs)
    return res


def build_sample_tables(sl: pd.DataFrame, an: pd.DataFrame, rv: pd.DataFrame, pv: pd.DataFrame,
                        ref: pd.DataFrame, cfg: dict):
    """엄격판·후보 포함판 시료 표(각 1,748행)와 미확정 시료 표."""
    ag = cfg["aggregate"]
    ids = [v for v in V.VARIANT_IDS if v not in ("V3-cand", "R3-cand")] + [V.G3_ID]
    rep_ids = set(an.representative_run_id)
    pol = select_policies(rv, rep_ids)
    rvi = rv.set_index("run_id")
    band_of_state = ref.set_index("state_id").level_band.to_dict()

    base = sl[["task_id", "list_name", "handwritten_no", "master_id", "color_id", "garment_id", "piece_id",
               "thickness_mm", "thickness_source"]].merge(
        an[["task_id", "representative_run_id", "rep_mean_pF", "rep_delta_c_pF", "rep_baseline_id", "n_runs"]],
        on="task_id", how="left").merge(pol, on="task_id", how="left")
    a1 = rvi.reindex(base.run_A1)
    base["orig_mean_pF"] = a1.mean_pF_summary.to_numpy()
    base["orig_baseline_mean_pF"] = a1.baseline_mean_pF.to_numpy()
    base["orig_delta_c_pF"] = a1.delta_c_pF.to_numpy()

    a2 = rvi.reindex(base.run_A2)
    for c in ["hw_epoch", "state_id", "state_candidate", "state_method", "state_level", "run_stable",
              "capdac_mode", "started_at", "B3", "B4", "n_baselines_in_state", "sigma_baseline_pooled"]:
        base[f"a2_{c}"] = a2[c].to_numpy()
    base["a2_level_band"] = base.a2_state_id.map(band_of_state)
    for v in ids:
        base[v] = a2[v].to_numpy()
    for c in ["sd_raw", "mad_raw", "iqr_raw", "q95_q05", "range_raw", "main_mad", "n_levels", "main_frac",
              "max_abs_jump", "n_transient", "main_slope_per100", "first_last10_diff", "acf1_main",
              "capdac", "capdac_fixed", "capdac_match", "n_valid"]:
        base[f"f_{c}"] = a2[c].to_numpy()
    base["V3_missing_reason"] = a2.V3_missing_reason.to_numpy()

    # 정책별 주요 변형
    a3 = rvi.reindex(base.run_A3)
    for v in KEY_POLICY_VARIANTS:
        base[f"{v}__A1"] = a1[v].to_numpy()
        base[f"{v}__A3"] = a3[v].to_numpy()
    cond_runs = rv[V.a2_condition(rv)]
    g4 = cond_runs.groupby("task_id")
    for v in KEY_POLICY_VARIANTS:
        base[f"{v}__A4"] = base.task_id.map(g4[v].median())
    # 같은 시료의 조건 충족 run이 둘 이상이면 시료 자체 반복 산포(범위/2)를 남긴다
    for v in ("V3", "R3"):
        rng = g4[v].agg(lambda s: (s.max() - s.min()) / 2 if s.notna().sum() >= 2 else np.nan)
        base[f"{v}_own_repeat_halfrange"] = base.task_id.map(rng)
    # 모든 유효 run의 원시 레벨 요약(재측정 전체 보존)
    gv = rv[rv.n_valid > 0].groupby("task_id")["V0-seg"]
    base["V0-seg_all_runs_median"] = base.task_id.map(gv.median())
    base["V0-seg_all_runs_min"] = base.task_id.map(gv.min())
    base["V0-seg_all_runs_max"] = base.task_id.map(gv.max())
    base["n_states_observed"] = base.task_id.map(rv[rv.state_candidate.notna()].groupby("task_id").state_candidate.nunique()).fillna(0).astype(int)

    # 불확실성 (pF 단위와 상대 단위를 따로 둔다)
    rs_v = repeat_sigma(pv, "V0-seg", band_of_state, ag["repeat_pairs_min"])
    rs_r = repeat_sigma(pv, "R3", band_of_state, ag["repeat_pairs_min"])
    rs_z = repeat_sigma(pv, "Z3", band_of_state, ag["repeat_pairs_min"])
    band = base.a2_level_band
    base["sigma_repeat_pF"] = band.map({b: rs_v[b] for b in ("low", "mid", "high")}).fillna(rs_v["pooled"])
    base["sigma_repeat_rel"] = band.map({b: rs_r[b] for b in ("low", "mid", "high")}).fillna(rs_r["pooled"])
    base["sigma_repeat_is_pooled"] = band.map({b: rs_v[f"{b}_is_pooled"] for b in ("low", "mid", "high")}).fillna(True)
    base["sigma_baseline_pF"] = a2.sigma_baseline_B3.to_numpy()
    base["sigma_baseline_rel"] = base.sigma_baseline_pF / base.a2_B3
    base["sigma_offset_pF"] = 0.0
    base["sigma_total_pF"] = np.sqrt(base.sigma_repeat_pF ** 2 + base.sigma_baseline_pF ** 2)
    base["sigma_total_rel"] = np.sqrt(base.sigma_repeat_rel ** 2 + base.sigma_baseline_rel ** 2)
    base.loc[base.grade == "C", ["sigma_total_pF", "sigma_total_rel"]] = np.nan
    sigma_ref = float(base.loc[base.grade == "A", "sigma_total_pF"].median())
    sigma_ref_rel = float(base.loc[base.grade == "A", "sigma_total_rel"].median())

    # ── 후보값 (등급 C): 시료의 모든 run에서 후보를 모은다. 우선순위는 고정.
    #    1) 같은 구간 앵커 + 불안정 run의 주 레벨  2) 쌍 오프셋(B5)  3) 다른 구간 앵커 차용
    order = {"unstable_main_level": 1, "pair_offset": 2, "borrowed_anchor": 3}
    c1 = rv[(rv.n_valid > 0) & rv.cand_source.isin(["unstable_main_level", "borrowed_anchor"])]
    c1 = pd.DataFrame({"task_id": c1.task_id, "run_id": c1.run_id, "candidate_source": c1.cand_source,
                       "candidate_V3": c1["V3-cand"], "candidate_R3": c1["R3-cand"], "candidate_B": c1.cand_B,
                       "candidate_sigma_extra_pF": c1.cand_sigma_extra_pf, "started_at": c1.started_at,
                       "candidate_borrow_state": c1.borrow_state, "candidate_borrow_dt_min": c1.borrow_dt_min})
    c2 = rv[(rv.V5_source == "pair_offset")]
    c2 = pd.DataFrame({"task_id": c2.task_id, "run_id": c2.run_id, "candidate_source": "pair_offset",
                       "candidate_V3": c2["V5-pair"], "candidate_R3": c2["R5-pair"], "candidate_B": np.nan,
                       "candidate_sigma_extra_pF": c2.V5_sigma_offset_pf, "started_at": c2.started_at,
                       "candidate_borrow_state": None, "candidate_borrow_dt_min": np.nan})
    cand = pd.concat([c1, c2], ignore_index=True)
    cand["prio"] = cand.candidate_source.map(order)
    cand = cand.sort_values(["task_id", "prio", "started_at"])
    cand_list = cand.groupby("task_id").apply(
        lambda g: "; ".join(f"{s}:{v:.4f}" for s, v in zip(g.candidate_source, g.candidate_V3)), include_groups=False)
    best = cand.groupby("task_id").first()
    is_c = base.grade == "C"
    for c in ["candidate_source", "candidate_V3", "candidate_R3", "candidate_B", "candidate_sigma_extra_pF",
              "candidate_borrow_state", "candidate_borrow_dt_min"]:
        base[c] = np.where(is_c, base.task_id.map(best[c]), None if c in ("candidate_source", "candidate_borrow_state") else np.nan)
    base["candidate_run_id"] = np.where(is_c, base.task_id.map(best.run_id), None)
    base["candidate_list"] = np.where(is_c, base.task_id.map(cand_list), None)
    base["n_candidates"] = np.where(is_c, base.task_id.map(cand.groupby("task_id").size()).fillna(0), 0).astype(int)
    has_cand = is_c & base.candidate_V3.notna()
    # 후보의 sigma_total: 재현성(풀) + 기준값 오차 + 후보 고유의 추가 불확실성.
    #   불안정 run·쌍 오프셋은 앵커 기준값 오차(전형값)를 더하고, 차용 앵커는 sigma_borrow가 기준값 오차를 대신한다.
    sb_typ = float(ref.sigma_baseline_B3.median())
    extra = pd.to_numeric(base.candidate_sigma_extra_pF, errors="coerce")
    sb_c = np.where(base.candidate_source == "borrowed_anchor", 0.0, sb_typ)
    sig_c = np.sqrt(rs_v["pooled"] ** 2 + sb_c ** 2 + extra ** 2)
    base["candidate_sigma_total_pF"] = np.where(has_cand, sig_c, np.nan)

    # 신뢰도
    st = ag["conf_step"]
    base["conf_step"] = np.where(base.grade == "A", st["A"], np.where(base.grade == "B", st["B"],
                                 np.where(has_cand, st["C_candidate"], st["C_none"])))
    cont = np.exp(-(base.sigma_total_pF / sigma_ref) ** 2)
    cont_c = np.minimum(st["C_candidate"], np.exp(-(base.candidate_sigma_total_pF / sigma_ref) ** 2))
    base["conf_cont"] = np.where(base.grade != "C", cont, np.where(has_cand, cont_c, 0.0))
    base["conf_cont"] = base.conf_cont.fillna(0.0)
    base["sigma_ref_pF"] = sigma_ref

    strict = base.copy()
    strict["dataset_version"] = "strict"
    strict["value_source"] = np.where(strict.grade == "C", "none", "strict")
    # 엄격판: 기준값 의존 변형은 등급 A·B만. (C는 선택 run이 조건을 만족하지 않아 구성상 결측)
    for v in BASELINE_DEPENDENT:
        strict.loc[strict.grade == "C", v] = np.nan

    candv = base.copy()
    candv["dataset_version"] = "candidate"
    candv["value_source"] = np.where(candv.grade != "C", "strict",
                                     np.where(has_cand, "cand_" + candv.candidate_source.fillna("").astype(str), "none"))
    candv.loc[has_cand, "V3"] = pd.to_numeric(candv.loc[has_cand, "candidate_V3"])
    candv.loc[has_cand, "R3"] = pd.to_numeric(candv.loc[has_cand, "candidate_R3"])
    candv.loc[has_cand, "R3-log"] = np.log1p(pd.to_numeric(candv.loc[has_cand, "candidate_R3"]))
    candv.loc[has_cand, "sigma_total_pF"] = candv.loc[has_cand, "candidate_sigma_total_pF"]
    candv.loc[has_cand, "sigma_offset_pF"] = np.where(
        candv.loc[has_cand, "candidate_source"] == "pair_offset",
        pd.to_numeric(candv.loc[has_cand, "candidate_sigma_extra_pF"]), 0.0)

    unresolved = base[is_c][["task_id", "list_name", "master_id", "handwritten_no", "run_A1", "n_runs_total",
                             "n_runs_valid", "a2_hw_epoch", "a2_state_candidate", "a2_state_method",
                             "V3_missing_reason", "V0-seg", "orig_delta_c_pF", "n_candidates", "candidate_source",
                             "candidate_run_id", "candidate_V3", "candidate_R3", "candidate_sigma_extra_pF",
                             "candidate_borrow_state", "candidate_borrow_dt_min", "candidate_list", "Z3"]].copy()
    unresolved = unresolved.rename(columns={"V3_missing_reason": "unresolved_reason"})
    meta = {"sigma_ref_pF": sigma_ref, "sigma_ref_rel": sigma_ref_rel, "sigma_repeat_V0seg_pF": rs_v,
            "sigma_repeat_R3_rel": rs_r, "sigma_repeat_Z3": rs_z}
    return strict, candv, unresolved, meta, cand
