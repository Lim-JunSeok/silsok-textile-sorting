"""S7 — 교란 진단과 음성 대조. 여기서부터 소재 라벨을 쓴다(스와치 1,678개). 의류는 fold에 넣지 않는다."""
import itertools
import json
import os
import pickle
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import parse_args  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy import stats as st  # noqa: E402
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score  # noqa: E402

from silsok_fdc import io, labels, modeling as M, splits as S  # noqa: E402

STAGE = "s07_confound_controls"


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """편향 보정 Cramér's V."""
    t = pd.crosstab(a, b).to_numpy()
    n = t.sum()
    chi2 = st.chi2_contingency(t, correction=False)[0]
    r, k = t.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(min(kc - 1, rc - 1), 1e-12)))


def explained_entropy(y: pd.Series, s: pd.Series) -> float:
    """1 − H(소재 | 변수) / H(소재): 변수를 알면 사라지는 소재 불확실성의 비율."""
    def H(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())
    hy = H(y.value_counts(normalize=True).to_numpy())
    hc = sum(len(g) / len(y) * H(g.value_counts(normalize=True).to_numpy()) for _, g in y.groupby(s))
    return 1 - hc / hy


def confound_metrics(d: pd.DataFrame, name: str, col: str) -> dict:
    ct = pd.crosstab(d[col], d.label)
    single = (ct > 0).sum(axis=1) == 1
    return {"variable": name, "column": col, "n_levels": int(ct.shape[0]),
            "cramers_v": cramers_v(d[col], d.label), "nmi": float(normalized_mutual_info_score(d.label, d[col])),
            "entropy_explained": explained_entropy(d.label, d[col]),
            "majority_rule_accuracy_in_sample": float(ct.max(axis=1).sum() / ct.to_numpy().sum()),
            "levels_with_single_class": int(single.sum()), "share_samples_in_single_class_levels": float(ct[single].to_numpy().sum() / ct.to_numpy().sum())}


def logo_scores(X: np.ndarray, y: np.ndarray, g: np.ndarray) -> np.ndarray:
    """MASTER_ID 하나를 빼고 로지스틱 회귀를 맞춰 그 원단 시료의 점수를 낸다. 반환: 시료별 P(클래스 1)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.full(len(y), np.nan)
    for m in np.unique(g):
        te = g == m
        if len(np.unique(y[~te])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        clf.fit(X[~te], y[~te])
        s[te] = clf.predict_proba(X[te])[:, 1]
    return s


def master_auc(s, y, g):
    ms = pd.DataFrame({"s": s, "y": y, "g": g}).groupby("g").agg(s=("s", "mean"), y=("y", "first"))
    if ms.s.isna().any() or ms.y.nunique() < 2:
        return np.nan, ms
    return float(roc_auc_score(ms.y, ms.s)), ms


def subset_job(X, y, g, n_perm, seed, n_boot):
    s = logo_scores(X, y, g)
    auc_m, ms = master_auc(s, y, g)
    auc_s = float(roc_auc_score(y, s)) if not np.isnan(s).any() else np.nan
    rng = np.random.default_rng(seed)
    masters = ms.index.to_numpy()
    ym = ms.y.to_numpy()
    null = []
    for _ in range(n_perm):
        yp = dict(zip(masters, rng.permutation(ym)))
        y2 = np.array([yp[m] for m in g])
        a, _ = master_auc(logo_scores(X, y2, g), y2, g)
        null.append(a)
    null = np.array(null, dtype=float)
    null = null[~np.isnan(null)]
    p = (1 + (null >= auc_m).sum()) / (1 + len(null)) if not np.isnan(auc_m) else np.nan
    # 부트스트랩(원단 단위, 소재 안에서): 고정된 점수로 구간만
    b = []
    i0, i1 = np.where(ym == 0)[0], np.where(ym == 1)[0]
    sc = ms.s.to_numpy()
    for _ in range(n_boot):
        a, c = rng.choice(i0, len(i0)), rng.choice(i1, len(i1))
        b.append(roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(c))], np.r_[sc[a], sc[c]]))
    return {"auc_master": auc_m, "auc_master_lo": float(np.percentile(b, 2.5)), "auc_master_hi": float(np.percentile(b, 97.5)),
            "auc_sample": auc_s, "perm_p": float(p), "null_mean": float(null.mean()) if len(null) else np.nan,
            "n_perm": int(len(null)), "n_distinct_labelings": comb(len(ym), int(ym.sum())),
            "min_attainable_p": 1.0 / comb(len(ym), int(ym.sum()))}


def main():
    args = parse_args(__doc__)
    cfg = io.load_config(args.config)
    cm = M.load_cfg_m()
    out = io.out_dir(STAGE)
    (out / "cache").mkdir(exist_ok=True)
    io.write_run_meta(STAGE, cfg, {"modeling_config_sha256": cm["_sha256"]})
    checks: list = []
    classes = cm["classes"]
    K = len(classes)
    nj = cm["n_jobs"]

    # ---------- 모델링 표
    fr = M.build_frames(cfg, cm)
    with open(M.frames_path(), "wb") as f:
        pickle.dump(fr, f, protocol=4)
    M.frames.cache_clear()
    d = fr["strict"]
    io.check(len(d) == 1678 and d.master_id.nunique() == 52, "스와치 1,678개 / MASTER_ID 52개", checks)
    io.check(set(d.label) == set(classes), "소분류 5종", checks)
    io.check(d.groupby("master_id").label.nunique().max() == 1, "MASTER_ID 하나에 소재 하나", checks)

    # ---------- 분할
    sc = cm["splits"]
    reuse, reuse_note = None, "새로 생성"
    rp = sc.get("reuse_spectral_outer")
    if rp and not os.path.exists(rp):
        # 파일이 없다고 새 분할을 만들면 분광과 fold가 어긋난다. 경로는 config/paths.local.yaml의 splits.reuse_spectral_outer로 지정한다.
        raise FileNotFoundError(f"분광 프로젝트의 fold 파일이 없다: {rp} (config/paths.local.yaml의 splits.reuse_spectral_outer로 경로를 지정)")
    if rp and os.path.exists(rp):
        sp = pd.read_csv(rp, dtype=str)
        j = d[["task_id", "color_id", "master_id"]].merge(sp[["sample_id", "group_id", "outer_fold"]], left_on="color_id", right_on="sample_id", how="left")
        ok = j.outer_fold.notna().all() and (j.group_id == j.master_id).all()
        if ok:
            tmp = d.assign(f=j.outer_fold.astype(int).to_numpy())
            v = S.validate(tmp, "f", sc["outer_folds"])
            ok = v["groups_in_multiple_folds"] == 0 and v["all_classes_in_every_test_fold"] and v["n_folds"] == sc["outer_folds"]
        if ok:
            reuse = j.outer_fold.astype(int)
            reuse_note = f"분광 프로젝트의 기존 바깥 fold를 그대로 사용({rp}, SHA-256 {io.sha256_file(rp)[:16]}…)"
        else:
            reuse_note = "분광 프로젝트의 기존 fold가 검증을 통과하지 못해 새로 생성"
    man, seeds = S.build_manifest(d[["task_id", "master_id", "y"]], cm, reuse)
    val = []
    for r in range(sc["repeats"]):
        t = d[["master_id", "y"]].join(man)
        val.append({"repeat": r, "level": "outer", "outer": -1, **S.validate(t, f"outer_r{r}", sc["outer_folds"])})
        for o in range(sc["outer_folds"]):
            v = S.validate(t, f"inner_r{r}_o{o}", sc["inner_folds"])
            leak = int((t.loc[t[f"outer_r{r}"] == o, f"inner_r{r}_o{o}"] >= 0).sum())
            val.append({"repeat": r, "level": "inner", "outer": o, **v, "outer_test_rows_in_inner": leak})
    val = pd.DataFrame(val)
    io.check((val.groups_in_multiple_folds == 0).all(), "모든 분할에서 같은 MASTER_ID가 두 fold에 나뉘지 않는다", checks)
    io.check(val.all_classes_in_every_test_fold.all(), "모든 fold에 다섯 소재가 모두 있다", checks)
    io.check((val.outer_test_rows_in_inner.fillna(0) == 0).all(), "안쪽 fold에 바깥 시험 시료가 없다", checks)
    cp = classes.index("면·폴리")
    t = d[["master_id", "y"]].join(man)
    cp_per_fold = [t[(t.y == cp)].groupby(f"outer_r{r}").master_id.nunique().tolist() for r in range(sc["repeats"])]
    io.check(all(x == [1] * 5 for x in cp_per_fold), "면·폴리(MASTER_ID 5개)는 바깥 fold마다 정확히 하나씩", checks)

    # 공통 manifest (1,748행: 스와치는 fold, 의류는 외부 검증용)
    sl = io.load_cached("sample_list")[["task_id", "list_name", "color_id", "master_id", "handwritten_no", "garment_id"]]
    mf = sl.merge(d[["task_id", "label"]].join(man.drop(columns="task_id")), on="task_id", how="left")
    mf.insert(1, "sample_id", mf.pop("color_id"))
    mf["role"] = np.where(mf.list_name == "SWATCH", "cv_swatch", "external_garment")
    fold_cols = [c for c in mf.columns if c.startswith(("outer_r", "inner_r"))]
    mf[fold_cols] = mf[fold_cols].fillna(-1).astype(int)
    mf = mf[["task_id", "sample_id", "master_id", "handwritten_no", "garment_id", "list_name", "role", "label"] + fold_cols].sort_values("task_id")
    io.check(len(mf) == 1748 and (mf.role == "cv_swatch").sum() == 1678 and (mf.role == "external_garment").sum() == 70, "split_manifest 1,748행(스와치 1,678 + 의류 70)", checks)
    io.check((mf.loc[mf.role == "external_garment", fold_cols] == -1).all().all(), "의류는 어떤 fold에도 들어가지 않는다", checks)
    io.write_csv(mf, out / "split_manifest.csv")
    io.write_csv(seeds, out / "split_seeds.csv")
    io.write_csv(val, out / "split_validation.csv")
    M.manifest.cache_clear()
    dist = []
    for r in range(sc["repeats"]):
        for o in range(sc["outer_folds"]):
            te = t[t[f"outer_r{r}"] == o]
            for ci, c in enumerate(classes):
                dist.append({"repeat": r, "outer_fold": o, "class": c, "n_test_samples": int((te.y == ci).sum()),
                             "n_test_masters": int(te[te.y == ci].master_id.nunique()), "share_in_fold": float((te.y == ci).mean()),
                             "share_overall": float((d.y == ci).mean())})
    dist = pd.DataFrame(dist)
    io.write_csv(dist, out / "fold_class_distribution.csv")
    fm = d[["master_id", "label"]].drop_duplicates().merge(t.groupby("master_id")[[f"outer_r{r}" for r in range(sc["repeats"])]].first().reset_index(), on="master_id")
    io.write_csv(fm.merge(d.groupby("master_id").size().rename("n_samples").reset_index(), on="master_id"), out / "split_manifest_master.csv")
    meta = {"rows": len(mf), "key": "sample_id = COLOR_ID (분광 color_id와 같음), 그룹 = master_id", "target": cm["target"], "classes": classes,
            "outer_folds": sc["outer_folds"], "inner_folds": sc["inner_folds"], "repeats": sc["repeats"], "repeat0_outer": reuse_note,
            "columns": {"outer_r{r}": "반복 r의 바깥 시험 fold(0–4). 의류는 -1", "inner_r{r}_o{o}": "반복 r·바깥 fold o의 훈련 시료 안 검증 fold(0–3). 그 바깥 fold의 시험 시료와 의류는 -1"},
            "usage": "모든 모달리티가 이 파일의 fold를 그대로 쓴다. 전처리·특징 선택·튜닝은 훈련 fold 안에서만 한다. 의류 70개는 fold에 넣지 않는다.",
            "sha256": io.sha256_file(out / "split_manifest.csv")}
    (out / "split_manifest_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[S7] 분할: 반복 {sc['repeats']} × 바깥 {sc['outer_folds']} × 안쪽 {sc['inner_folds']}. 반복 0 바깥 fold: {reuse_note}", flush=True)

    # ---------- fold 안 재추정 특징
    ids = [f"r{r}_o{o}" for r in range(sc["repeats"]) for o in range(sc["outer_folds"])]
    ids += [f"r{r}_o{o}_i{i}" for r in range(cm["nested"]["repeats"]) for o in range(sc["outer_folds"]) for i in range(sc["inner_folds"])]
    rows = Parallel(n_jobs=nj)(delayed(M.foldfeat_job)(s) for s in ids)
    cov = pd.DataFrame(rows)
    io.write_csv(cov, out / "fold_refit_coverage.csv")
    oc = cov[~cov.split_id.str.contains("_i")]
    print(f"[S7] fold 안 재추정 {len(ids)}개 분할. 바깥 시험 fold에서 Z3: 전체 적합 {oc['Z3__test_full_fit'].sum() / sc['repeats']:.0f}개 → fold 적합 {oc['Z3__test_fold_fit'].sum() / sc['repeats']:.0f}개 "
          f"(훈련 fold에 그 상태의 통계량이 없는 시료 {oc['Z3__test_state_not_in_train'].sum() / sc['repeats']:.0f}개, 반복 평균)", flush=True)

    # ---------- 8.1 교차표와 교란 정량화
    lab_all = labels.load_labels(cfg)[["task_id", cm["target"]]].rename(columns={cm["target"]: "label"})
    allv = pd.read_parquet(io.out_dir("s05_sample_table") / "sample_features_strict.parquet").merge(lab_all, on="task_id")
    for c in ("a2_hw_epoch", "a2_state_id", "a2_level_band", "a2_capdac_mode"):
        allv[c] = allv[c].fillna("NA").astype(str)
    allv["date"] = pd.to_datetime(allv.a2_started_at).dt.strftime("%m-%d").fillna("NA")
    allv["conf_bin"] = pd.cut(allv.conf_cont, [-0.01, 0.0, 0.1, 0.3, 0.5, 1.0], labels=["0", "0–0.1", "0.1–0.3", "0.3–0.5", "0.5–1"]).astype(str)
    tabs = {}
    for ln, nm in (("SWATCH", "스와치"), ("GARMENT", "의류")):
        a = allv[allv.list_name == ln]
        tabs[f"{nm}_소재x구간"] = pd.crosstab(a.a2_hw_epoch, a.label)
        st_tab = pd.crosstab([a.a2_hw_epoch, a.a2_state_id], a.label)
        st_tab["상태 레벨(pF)"] = a.groupby(["a2_hw_epoch", "a2_state_id"]).a2_state_level.median().round(2)
        st_tab["MASTER_ID 수" if ln == "SWATCH" else "의류 수"] = a.groupby(["a2_hw_epoch", "a2_state_id"])["master_id" if ln == "SWATCH" else "garment_id"].nunique()
        tabs[f"{nm}_소재x구간x상태"] = st_tab
        tabs[f"{nm}_소재x레벨대"] = pd.crosstab(a.a2_level_band, a.label)
        tabs[f"{nm}_소재x등급"] = pd.crosstab(a.grade, a.label)
        tabs[f"{nm}_소재xconf"] = pd.crosstab(a.conf_bin, a.label)
        tabs[f"{nm}_소재x날짜"] = pd.crosstab(a.date, a.label)
    sw = allv[allv.list_name == "SWATCH"]
    mm = sw.groupby("master_id").agg(label=("label", "first"), n=("task_id", "size"), n_epochs=("a2_hw_epoch", "nunique"), n_states=("a2_state_id", "nunique"),
                                     thickness_mm=("thickness_mm", "first"), level_median=("V0-seg", "median")).reset_index()
    tabs["스와치_MASTER_ID"] = mm.set_index("master_id")
    with pd.ExcelWriter(out / "confound_tables.xlsx") as xw:
        for k, v in tabs.items():
            v.to_excel(xw, sheet_name=k[:31])
    for k in ("스와치_소재x구간x상태", "스와치_소재x등급", "스와치_소재x레벨대", "의류_소재x구간x상태", "의류_소재x등급"):
        tabs[k].reset_index().to_csv(out / f"confound_{k}.csv", index=False, encoding="utf-8-sig")
    sw = sw.assign(stratum=np.where(sw.a2_state_id == "NA", "NA:" + sw.a2_hw_epoch, sw.a2_state_id))
    cmx = pd.DataFrame([confound_metrics(sw, n, c) for n, c in (("계측 구간", "a2_hw_epoch"), ("구간·상태", "stratum"), ("레벨대", "a2_level_band"),
                                                              ("측정 날짜", "date"), ("모드", "a2_capdac_mode"), ("커버리지 등급", "grade"), ("MASTER_ID", "master_id"))])
    io.write_csv(cmx, out / "confound_metrics.csv")
    kw = st.kruskal(*[g.thickness_mm.to_numpy() for _, g in mm.groupby("label")])
    eps2_th = float((kw.statistic - (K - 1)) / (len(mm) - K))
    kw2 = st.kruskal(*[g.level_median.to_numpy() for _, g in mm.groupby("label")])
    print("[S7] 교란: " + " | ".join(f"{r.variable} V={r.cramers_v:.2f} 다수결 {r.majority_rule_accuracy_in_sample:.2f}" for r in cmx.itertuples()), flush=True)

    # ---------- NC1–NC4 (S8과 같은 fold·같은 모델·같은 실행기)
    ncs = ["NC1", "NC2", "NC3", "NC4", "NC1+TH", "NC1-순서", "NC1-상태", "NC1-레벨"]
    R = cm["screen"]["repeats"]
    jobs = [(fs, "strict", m, r, o) for fs in ncs for m in cm["screen"]["models"] for r in range(R) for o in range(5)]
    jobs += [(fs, "strict", m, r, o) for fs in ncs for m in ("LR", "HGB") for r in range(R, sc["repeats"]) for o in range(5)]
    desc = lambda k: f"{k[0]} / {M.MODEL_KO[k[2]]} / 반복 {k[3]} fold {k[4] + 1}/5"
    res = M.run_jobs(jobs, M.screen_job, out / "cache" / "nc_screen.pkl", "S7 음성 대조 NC1–NC4", nj, describe=desc)
    y = d.y.to_numpy()
    rows = []
    for (fs, ver, m, r, o), v in res.items():
        _, te = M.split_masks(f"r{r}_o{o}")
        s = M.scores_from_conf(M.conf_matrix(y[te], v["p"].argmax(1), K))
        rows.append({"control": fs, "model": m, "repeat": r, "fold": o, "n_test": int(te.sum()), "accuracy": float(s["accuracy"]),
                     "macro_f1": float(s["macro_f1"]), "balanced_accuracy": float(s["balanced_accuracy"])})
    nc = pd.DataFrame(rows).sort_values(["control", "model", "repeat", "fold"])
    io.write_csv(nc, out / "negative_controls.csv")
    ncs_sum = nc[nc.repeat < R].groupby(["control", "model"])[["accuracy", "macro_f1", "balanced_accuracy"]].agg(["mean", "std"])
    ncs_sum.columns = [f"{a}_{b}" for a, b in ncs_sum.columns]
    ncs_sum = ncs_sum.reset_index()
    prior = np.bincount(y, minlength=K) / len(y)
    chance = {"majority_accuracy": float(prior.max()), "uniform_macro_f1": float(np.mean([2 * p * (1 / K) / (p + 1 / K) for p in prior])), "chance_balanced_accuracy": 1 / K}
    io.write_csv(ncs_sum, out / "negative_controls_summary.csv")
    print(ncs_sum.pivot(index="control", columns="model", values="macro_f1_mean").round(3).to_string(), flush=True)

    # ---------- NC5 (같은 묶음 안에서 MASTER_ID 라벨을 뒤섞음)
    ms = M.master_strata(d)
    grp = ms.groupby("stratum").agg(n_masters=("master_id", "size"), n_classes=("y", "nunique"))
    nc5_info = {"n_strata": int(len(grp)), "strata_with_2plus_masters": int((grp.n_masters > 1).sum()), "strata_with_2plus_classes": int((grp.n_classes > 1).sum()),
                "masters_in_mixed_strata": int(ms[ms.stratum.isin(grp.index[grp.n_classes > 1])].shape[0]), "n_masters": int(len(ms))}
    npm, per = cm["nc5"]["permutations"], 25
    jobs = [(fs, m, b, per) for fs in cm["nc5"]["feature_sets"] for m in cm["nc5"]["models"] for b in range(-1, npm // per)]
    r5 = M.run_jobs(jobs, M.nc5_job, out / "cache" / "nc5.pkl", "S7 NC5 순열", nj, describe=lambda k: f"{k[0]} / {M.MODEL_KO[k[1]]} / 순열 묶음 {k[2] + 1}/{npm // per}")
    rows, nulls = [], []
    for fs in cm["nc5"]["feature_sets"]:
        for m in cm["nc5"]["models"]:
            obs = r5[(fs, m, -1, per)][0]
            null = np.vstack([r5[(fs, m, b, per)] for b in range(npm // per)])
            for j, nmn in enumerate(("macro_f1", "balanced_accuracy", "accuracy")):
                rows.append({"feature_set": fs, "model": m, "metric": nmn, "observed": obs[j], "null_mean": null[:, j].mean(), "null_sd": null[:, j].std(ddof=1),
                             "null_p05": np.percentile(null[:, j], 5), "null_p95": np.percentile(null[:, j], 95),
                             "perm_p": (1 + (null[:, j] >= obs[j]).sum()) / (1 + len(null)), "n_perm": len(null)})
            nulls.append(pd.DataFrame({"feature_set": fs, "model": m, "perm": range(len(null)), "macro_f1": null[:, 0], "balanced_accuracy": null[:, 1]}))
    nc5 = pd.DataFrame(rows)
    io.write_csv(nc5, out / "nc5_permutation.csv")
    pd.concat(nulls).to_parquet(out / "nc5_null_distribution.parquet", index=False)
    print(nc5[nc5.metric == "macro_f1"][["feature_set", "model", "observed", "null_mean", "null_p95", "perm_p"]].round(3).to_string(index=False), flush=True)

    # ---------- 8.3 식별 가능한 부분집합
    sub_rows, jobs_s = [], []
    Xsets = {"V0-seg": ["V0-seg"], "V0-seg + mixed 7": ["V0-seg"] + M.MIXED}
    for sid, g in d.groupby("stratum"):
        cnt = g.groupby("y").master_id.nunique()
        ok = cnt[cnt >= 2].index.tolist()
        if len(ok) < 2:
            continue
        for a, b in itertools.combinations(ok, 2):
            gg = g[g.y.isin([a, b])]
            for xn, cols in Xsets.items():
                X = gg[cols].to_numpy(dtype=float)
                X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
                sub_rows.append({"stratum": sid, "hw_epoch": gg.a2_hw_epoch.iloc[0], "state_level_pF": float(gg.a2_state_level.median()),
                                 "class_a": classes[a], "class_b": classes[b], "n_a": int((gg.y == a).sum()), "n_b": int((gg.y == b).sum()),
                                 "masters_a": int(cnt[a]), "masters_b": int(cnt[b]), "features": xn})
                jobs_s.append(delayed(subset_job)(X, (gg.y == b).to_numpy().astype(int), gg.master_id.to_numpy(), 1000, M.seed_of("sub", sid, a, b, xn), cm["bootstrap"]))
    if jobs_s:
        rs = Parallel(n_jobs=nj)(jobs_s)
        ident = pd.concat([pd.DataFrame(sub_rows), pd.DataFrame(rs)], axis=1)
        ident["direction_free_auc"] = np.maximum(ident.auc_master, 1 - ident.auc_master)
        ident["passes_E1"] = (ident.perm_p < 0.05) & (ident.auc_master_lo > 0.5)
        o_ = np.argsort(ident.perm_p.to_numpy(), kind="stable")
        hp = np.minimum(1.0, np.maximum.accumulate(ident.perm_p.to_numpy()[o_] * (len(ident) - np.arange(len(ident)))))
        ident["holm_p"] = hp[np.argsort(o_, kind="stable")]
        ident["passes_E1_holm"] = ident.passes_E1 & (ident.holm_p < 0.05)
    else:
        ident = pd.DataFrame(columns=["stratum", "class_a", "class_b", "features", "auc_master", "perm_p", "passes_E1"])
    io.write_csv(ident, out / "identifiable_subsets.csv")
    n_ident_samples = int(d[d.stratum.isin(ident.stratum.unique())].shape[0]) if len(ident) else 0
    print(f"[S7] 식별 가능한 부분집합: 묶음 {ident.stratum.nunique() if len(ident) else 0}개, 소재 쌍 {len(ident) // max(len(Xsets), 1)}개, 시료 {n_ident_samples}개", flush=True)
    if len(ident):
        print(ident[["stratum", "class_a", "class_b", "masters_a", "masters_b", "features", "auc_master", "auc_master_lo", "auc_master_hi", "perm_p", "min_attainable_p", "passes_E1"]].round(3).to_string(index=False), flush=True)

    # ---------- 8.4 상태 이동 시험
    cases = []
    for ci, c in enumerate(classes):
        g = d[(d.y == ci) & ~d.stratum.str.startswith("NA:")]
        big = g.stratum.value_counts()
        big = big[big >= 10].index.tolist()
        if len(big) < 2:
            continue
        for sid in big:
            test = (d.y == ci) & (d.stratum == sid)
            held = set(d.master_id[test])
            train = ~d.master_id.isin(held)
            if (d.y[train] == ci).sum() < 10:
                continue
            cases.append({"case": len(cases), "class": c, "y": ci, "target_stratum": sid, "target_level_pF": float(d.a2_state_level[test].median()),
                          "n_test": int(test.sum()), "n_test_masters": len(held), "n_train_same_class": int((d.y[train] == ci).sum()),
                          "train_levels_same_class_pF": ", ".join(f"{v:.1f}" for v in sorted(d[train & (d.y == ci)].groupby("stratum").a2_state_level.median().dropna().unique())),
                          "_train": train.to_numpy(), "_test": test.to_numpy()})
    Parallel(n_jobs=nj)(delayed(M.foldfeat_job)(f"shift_{c['case']}", c["_train"]) for c in cases)
    M.fold_features.cache_clear()
    rows = []
    for c in cases:
        for fs in ("NC1", "V0-seg", "V1", "V3", "R3", "V3+R3", "D3", "Z3", "D4"):
            spec = M.FEATURE_SETS[fs]
            X = M.assemble("strict", f"shift_{c['case']}", spec["num"] + spec["cat"])
            for m in ("LR", "HGB"):
                p = M.fit_predict(m, M.default_params(m), M.seed_of("shift", c["case"], fs, m), spec, X[c["_train"]], y[c["_train"]], X[c["_test"]], K)
                pred = np.bincount(p.argmax(1), minlength=K)
                rows.append({k: v for k, v in c.items() if not k.startswith("_") and k != "y"} |
                            {"feature_set": fs, "model": m, "recall_true_class": float(pred[c["y"]] / pred.sum()),
                             "most_predicted_class": classes[int(pred.argmax())], "most_predicted_share": float(pred.max() / pred.sum()),
                             "n_test_feature_missing": int(X.loc[c["_test"], spec["main"]].isna().any(axis=1).sum())})
    shift = pd.DataFrame(rows)
    io.write_csv(shift, out / "state_shift_test.csv")
    if len(shift):
        print("[S7] 상태 이동 시험(해당 상태의 원단을 모두 빼고 학습 → 그 상태에서 같은 소재로 분류되는 비율), 사례 수", len(cases), flush=True)
        print(shift.groupby(["feature_set", "model"]).recall_true_class.agg(["mean", "median", "min", "max"]).round(3).to_string(), flush=True)

    # ---------- 증거 등급(잠정: E1만 판정. E3는 S8, E2는 S9)
    e1_raw = bool(len(ident) and ident.passes_E1.any())
    e1 = bool(len(ident) and ident.passes_E1_holm.any())
    e1_status = "확인" if e1 else ("단서 수준(다중비교 보정 뒤 미확인)" if e1_raw else "미확인")
    ev = {"E1_within_state_signal": e1, "E1_uncorrected_hint": e1_raw, "E1_status": e1_status,
          "E1_detail": "식별 가능한 부분집합에서 순열 p < 0.05이고 AUC 구간이 0.5를 벗어난 소재 쌍" + (f" {int(ident.passes_E1.sum())}건(전체 {len(ident)}건, Holm 보정 뒤 {int((ident.holm_p < 0.05).sum())}건)" if len(ident) else " 없음(해당 묶음 없음)"),
          "E2": "S9(융합)에서 판정. 아직 실행하지 않음", "E3": "S8에서 판정",
          "identifiable_strata": int(ident.stratum.nunique()) if len(ident) else 0, "identifiable_samples": n_ident_samples,
          "nc5_info": nc5_info, "chance": chance, "thickness_by_class_eps2_master": eps2_th, "thickness_kw_p": float(kw.pvalue),
          "level_by_class_kw_p_master": float(kw2.pvalue), "note": "구간 안 시간 흐름과의 교란은 식별 가능한 부분집합에서도 남는다"}
    (out / "evidence_grade.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, encoding="utf-8-sig")
    print(f"[S7] 검사 {len(checks)}개 통과. E1(상태 안 소재 신호): {e1_status}", flush=True)


if __name__ == "__main__":
    main()
