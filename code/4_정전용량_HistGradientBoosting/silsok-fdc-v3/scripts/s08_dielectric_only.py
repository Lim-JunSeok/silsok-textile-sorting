"""S8 — 유전율 단독 모델. 전처리 × 특징 집합 × 모델 비교(1단계), Nested Group CV 정밀 탐색(2단계), 중요도, OOF 확률, 융합용 데이터.

스와치 1,678개 전부를 평가한다(특징이 결측인 시료도 훈련 fold 중앙값 대치 또는 결측 그대로 넣어 예측한다).
의류 70개는 쓰지 않는다. 중간 결과는 outputs/s08_dielectric_only/cache/*.pkl 에 저장되고, 다시 실행하면 이어서 한다.
"""
import argparse
import functools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from silsok_fdc import io, modeling as M  # noqa: E402

STAGE = "s08_dielectric_only"
FS = M.FEATURE_SETS
DESC = lambda k: f"{k[0]} ({'엄격판' if k[1] == 'strict' else '후보 포함판'}) / {M.MODEL_KO[k[2]]} / 반복 {k[3]} fold {k[4] + 1}/5"


def combos(models, kinds=("diel", "thick", "ref")):
    return [(fs, ver, m) for fs, s in FS.items() if s["kind"] in kinds for ver in s["versions"] for m in models]


class Evaluator:
    def __init__(self, cm):
        self.cm = cm
        self.d = M.frames()["strict"]
        self.y = self.d.y.to_numpy()
        self.K = len(cm["classes"])
        self.mcode, self.masters = pd.factorize(self.d.master_id)
        self.W = M.boot_weights(len(self.masters), cm["bootstrap"], M.seed_of("boot"))
        self.man = M.manifest()

    def mconf(self, oof):
        pred = oof.argmax(-1)
        return np.stack([M.master_conf(self.y, pred[r], self.mcode, len(self.masters), self.K) for r in range(len(pred))])

    def summary(self, oof, mask=None):
        """oof: (반복, 시료, K). 반복별로 fold 밖 예측을 모아 지표를 내고 반복 평균·SD를 구한다."""
        pred = oof.argmax(-1)
        sel = np.ones(len(self.y), bool) if mask is None else mask
        C = np.stack([M.conf_matrix(self.y[sel], pred[r][sel], self.K) for r in range(len(pred))])
        s = M.scores_from_conf(C)
        return C, s

    def fold_rows(self, oof, base):
        pred = oof.argmax(-1)
        rows = []
        for r in range(len(pred)):
            f = self.man[f"outer_r{r}"].to_numpy()
            for o in range(5):
                te = f == o
                s = M.scores_from_conf(M.conf_matrix(self.y[te], pred[r][te], self.K))
                rows.append(base | {"repeat": r, "fold": o, "n_test": int(te.sum()), "accuracy": float(s["accuracy"]),
                                    "macro_f1": float(s["macro_f1"]), "balanced_accuracy": float(s["balanced_accuracy"])})
        return rows

    def coverage(self, fs, ver, repeats):
        spec = FS[fs]
        full = M.assemble(ver, None, spec["main"]).notna().all(axis=1).to_numpy()
        cov_fold = np.zeros(len(self.y), bool)
        acc = []
        for r in range(repeats):
            f = self.man[f"outer_r{r}"].to_numpy()
            c = np.zeros(len(self.y), bool)
            for o in range(5):
                te = f == o
                c[te] = M.assemble(ver, f"r{r}_o{o}", spec["main"]).notna().all(axis=1).to_numpy()[te]
            acc.append(c.mean())
            if r == 0:
                cov_fold = c
        return full, cov_fold, float(np.mean(acc))


def result_row(ev, oof, key, stage, nc_same=None, nc_best=None, extra=None):
    fs, ver, model = key
    R = oof.shape[0]
    C, s = ev.summary(oof)
    mc = ev.mconf(oof)
    lo, hi = M.boot_ci(mc, ev.W)
    full, cov0, cov_fold = ev.coverage(fs, ver, R)
    row = {"stage": stage, "feature_set": fs, "version": ver, "model": model, "kind": FS[fs]["kind"], "n_features": len(FS[fs]["num"]) + len(FS[fs]["cat"]),
           "repeats": R, "n_eval": int(len(ev.y)),
           "accuracy": float(s["accuracy"].mean()), "macro_f1": float(s["macro_f1"].mean()), "balanced_accuracy": float(s["balanced_accuracy"].mean()),
           "accuracy_sd_repeats": float(s["accuracy"].std(ddof=1)) if R > 1 else np.nan,
           "macro_f1_sd_repeats": float(s["macro_f1"].std(ddof=1)) if R > 1 else np.nan,
           "macro_f1_ci_lo": lo, "macro_f1_ci_hi": hi,
           "coverage_full_pct": 100 * float(full.mean()), "coverage_fold_test_pct": 100 * cov_fold}
    fr = pd.DataFrame(ev.fold_rows(oof, {}))
    row["macro_f1_sd_folds"] = float(fr.macro_f1.std(ddof=1))
    row["accuracy_sd_folds"] = float(fr.accuracy.std(ddof=1))
    row["macro_f1_fold_min"], row["macro_f1_fold_max"] = float(fr.macro_f1.min()), float(fr.macro_f1.max())
    if cov0.any() and (~cov0).any():
        pred0 = oof[0].argmax(-1)
        row["accuracy_covered"] = float((pred0[cov0] == ev.y[cov0]).mean())
        row["accuracy_uncovered"] = float((pred0[~cov0] == ev.y[~cov0]).mean())
        row["n_uncovered"] = int((~cov0).sum())
    else:
        row["accuracy_covered"], row["accuracy_uncovered"], row["n_uncovered"] = float(s["accuracy"][0]), np.nan, 0
    for nm, ref in (("NC1", nc_same and nc_same.get("NC1")), ("NC2", nc_same and nc_same.get("NC2")),
                    ("NC1_best", nc_best and nc_best.get("NC1")), ("NC2_best", nc_best and nc_best.get("NC2")), ("NC4_best", nc_best and nc_best.get("NC4"))):
        if ref is None:
            continue
        ref = ref[:R]
        rs = ev.summary(ref)[1]
        row[f"{nm}_macro_f1"] = float(rs["macro_f1"].mean())
        row[f"delta_macro_f1_vs_{nm}"] = row["macro_f1"] - row[f"{nm}_macro_f1"]
        dlo, dhi = M.boot_ci(mc, ev.W, mc_ref=ev.mconf(ref))
        row[f"delta_vs_{nm}_ci_lo"], row[f"delta_vs_{nm}_ci_hi"] = dlo, dhi
    if extra:
        row.update(extra)
    return row, C, s


def per_class_rows(cm, s, base):
    rows = []
    for i, c in enumerate(cm["classes"]):
        rows.append(base | {"class": c, "precision": float(s["precision"][:, i].mean()), "recall": float(np.nanmean(s["recall"][:, i])),
                            "f1": float(np.nanmean(s["f1"][:, i]))})
    return rows


def conf_rows(cm, C, base):
    Cm = C.mean(0)
    return [base | {"true": cm["classes"][i], "pred": cm["classes"][j], "count_mean": float(Cm[i, j]), "row_share": float(Cm[i, j] / Cm[i].sum())}
            for i in range(len(Cm)) for j in range(len(Cm))]


def oof_frame(ev, cm, oof):
    fr = []
    for r in range(oof.shape[0]):
        f = pd.DataFrame(oof[r], columns=[f"p_{c}" for c in cm["classes"]])
        f.insert(0, "task_id", ev.d.task_id.to_numpy())
        f.insert(1, "sample_id", ev.d.color_id.to_numpy())
        f.insert(2, "master_id", ev.d.master_id.to_numpy())
        f.insert(3, "repeat", r)
        f.insert(4, "outer_fold", ev.man[f"outer_r{r}"].to_numpy())
        f.insert(5, "y_true", ev.d.label.to_numpy())
        f["pred"] = np.array(cm["classes"])[oof[r].argmax(1)]
        fr.append(f)
    return pd.concat(fr, ignore_index=True)


def safe(name):
    return name.replace("+", "p").replace("-", "").replace(" ", "")


# ------------------------------------------------------------------ 1단계
def stage_screen(cm, out, ev):
    R = cm["screen"]["repeats"]
    models = cm["screen"]["models"]
    cb = combos(models)
    jobs = [(fs, ver, m, r, o) for (fs, ver, m) in cb for r in range(R) for o in range(5)]
    res = M.run_jobs(jobs, M.screen_job, out / "cache" / "screen.pkl", "S8 1단계 기본 비교", cm["n_jobs"], describe=DESC)
    ncs = ["NC1", "NC2", "NC3", "NC4", "NC1+TH", "NC1-순서", "NC1-상태", "NC1-레벨"]
    njobs = [(fs, "strict", m, r, o) for fs in ncs for m in models for r in range(R) for o in range(5)]
    nres = M.run_jobs(njobs, M.screen_job, io.out_dir("s07_confound_controls") / "cache" / "nc_screen.pkl", "S8 음성 대조(S7 결과 재사용)", cm["n_jobs"], describe=DESC)
    nc_oof = {(fs, m): M.oof_from(nres, fs, "strict", m, R) for fs in ncs for m in models}
    nc_f1 = {k: float(ev.summary(v)[1]["macro_f1"].mean()) for k, v in nc_oof.items()}
    nc_best = {fs: nc_oof[(fs, max(models, key=lambda m: nc_f1[(fs, m)]))] for fs in ncs}
    nc_best_model = {fs: max(models, key=lambda m: nc_f1[(fs, m)]) for fs in ncs}

    def one(key):
        fs, ver, m = key
        oof = M.oof_from(res if FS[fs]["kind"] != "nc" else nres, fs, ver, m, R)
        same = {"NC1": nc_oof[("NC1", m)], "NC2": nc_oof[("NC2", m)]}
        row, C, s = result_row(ev, oof, key, "screen", same, nc_best)
        base = {"stage": "screen", "feature_set": fs, "version": ver, "model": m}
        return row, per_class_rows(cm, s, base), conf_rows(cm, C, base), ev.fold_rows(oof, base), float(np.mean([res_[k]["sec"] for res_ in (res if FS[fs]["kind"] != "nc" else nres,) for k in [(fs, ver, m, r, o) for r in range(R) for o in range(5)]]))

    keys = cb + [(fs, "strict", m) for fs in ncs for m in models]
    outs = [one(k) for k in keys]
    rows = pd.DataFrame([o[0] | {"fit_sec_mean": o[4]} for o in outs])
    pc = pd.DataFrame([x for o in outs for x in o[1]])
    cf = pd.DataFrame([x for o in outs for x in o[2]])
    fd = pd.DataFrame([x for o in outs for x in o[3]])
    rows["rank_macro_f1"] = rows.macro_f1.rank(ascending=False, method="min").astype(int)
    io.write_csv(rows, out / "screen_results.csv")
    io.write_csv(pc, out / "screen_per_class.csv")
    io.write_csv(cf, out / "screen_confusion.csv")
    io.write_csv(fd, out / "screen_fold_scores.csv")
    (out / "cache" / "nc_best_model.json").write_text(json.dumps(nc_best_model, ensure_ascii=False))
    piv = rows.pivot_table(index=["feature_set", "version"], columns="model", values="macro_f1")[models]
    piv["best"] = piv.max(axis=1)
    print(piv.sort_values("best", ascending=False).round(3).to_string(), flush=True)
    print("[S8] 1단계 끝. 대조 최고 모델:", {k: (v, round(nc_f1[(k, v)], 3)) for k, v in nc_best_model.items()}, flush=True)
    return rows, res, nres


# ------------------------------------------------------------------ 2단계
def nested_candidates(cm, rows):
    pre = [tuple(x) for x in cm["nested"]["prespecified"]]
    r = rows[rows.kind.isin(["diel", "thick"])].sort_values("macro_f1", ascending=False)
    top, seen = [], set()
    for x in r.itertuples():
        if (x.feature_set, x.version) in seen:
            continue
        seen.add((x.feature_set, x.version))
        top.append((x.feature_set, x.version, x.model))
        if len(top) >= cm["nested"]["top_k"]:
            break
    cands = pre + [t for t in top if t not in pre]
    src = {c: ("사전 지정" if c in pre else "1단계 상위") for c in cands}
    return cands, src


def stage_nested(cm, out, ev, rows):
    cands, src = nested_candidates(cm, rows)
    R = cm["nested"]["repeats"]
    jobs = [(fs, ver, m, r, o) for (fs, ver, m) in cands for r in range(R) for o in range(5)]
    fn = functools.partial(M.nested_job, n_iter=cm["nested"]["n_iter"], n_inner=cm["splits"]["inner_folds"])
    res = M.run_jobs(jobs, fn, out / "cache" / "nested.pkl", "S8 2단계 Nested CV", cm["n_jobs"], save_every=30, describe=DESC)
    oofs = {c: M.oof_from(res, *c, R) for c in cands}
    inner = {c: np.array([[res[(*c, r, o)]["inner_best"] for o in range(5)] for r in range(R)]) for c in cands}

    def auto(pool):
        """바깥 fold마다 안쪽 fold 점수가 가장 높은 조합의 예측을 쓴다(선택 과정까지 포함한 추정)."""
        o_ = np.zeros_like(next(iter(oofs.values())))
        picks = []
        for r in range(R):
            f = ev.man[f"outer_r{r}"].to_numpy()
            for o in range(5):
                best = max(pool, key=lambda c: inner[c][r, o])
                o_[r, f == o] = oofs[best][r, f == o]
                picks.append({"repeat": r, "fold": o, "feature_set": best[0], "version": best[1], "model": best[2], "inner_macro_f1": float(inner[best][r, o])})
        return o_, pd.DataFrame(picks)

    nc1_pool = [c for c in cands if c[0] == "NC1"]
    nc2_pool = [c for c in cands if c[0] == "NC2"]
    nc4_pool = [c for c in cands if c[0] == "NC4"]
    nc1_oof, _ = auto(nc1_pool)
    ref = {"NC1": nc1_oof, "NC2": auto(nc2_pool)[0], "NC4": auto(nc4_pool)[0]}
    out_rows, pc, cf, fd, prm = [], [], [], [], []
    for c in cands:
        fs, ver, m = c
        base = {"stage": "nested", "feature_set": fs, "version": ver, "model": m}
        row, C, s = result_row(ev, oofs[c], c, "nested", None, ref,
                               {"candidate_source": src[c], "inner_macro_f1_mean": float(inner[c].mean()),
                                "inner_default_macro_f1_mean": float(np.mean([res[(*c, r, o)]["inner_default"] for r in range(R) for o in range(5)]))})
        out_rows.append(row)
        pc += per_class_rows(cm, s, base)
        cf += conf_rows(cm, C, base)
        fd += ev.fold_rows(oofs[c], base)
        for r in range(R):
            for o in range(5):
                v = res[(*c, r, o)]
                prm.append(base | {"repeat": r, "fold": o, "inner_macro_f1": v["inner_best"], "inner_default_macro_f1": v["inner_default"],
                                   "n_candidates": v["n_candidates"], "best_params": json.dumps(v["best_params"], ensure_ascii=False, default=str)})
    pools = {"AUTO-유전율": [c for c in cands if FS[c[0]]["kind"] == "diel"],
             "AUTO-유전율+두께": [c for c in cands if FS[c[0]]["kind"] in ("diel", "thick")],
             "AUTO-주경로(V3·R3 엄격)": [c for c in cands if c[0] in ("V3", "R3", "V3+R3") and c[1] == "strict"]}
    picks_all = []
    auto_oof = {}
    for name, pool in pools.items():
        if not pool:
            continue
        o_, picks = auto(pool)
        auto_oof[name] = o_
        picks_all.append(picks.assign(pool=name))
        C, s = ev.summary(o_)
        mc = ev.mconf(o_)
        lo, hi = M.boot_ci(mc, ev.W)
        row = {"stage": "nested_auto", "feature_set": name, "version": "선택", "model": "안쪽 fold 선택", "kind": "auto", "repeats": R, "n_eval": int(len(ev.y)),
               "accuracy": float(s["accuracy"].mean()), "macro_f1": float(s["macro_f1"].mean()), "balanced_accuracy": float(s["balanced_accuracy"].mean()),
               "macro_f1_sd_repeats": float(s["macro_f1"].std(ddof=1)), "macro_f1_ci_lo": lo, "macro_f1_ci_hi": hi, "candidate_source": f"후보 {len(pool)}개 중 선택"}
        fr_ = pd.DataFrame(ev.fold_rows(o_, {}))
        row["macro_f1_sd_folds"] = float(fr_.macro_f1.std(ddof=1))
        for nm, rf in ref.items():
            rs = ev.summary(rf)[1]
            row[f"{nm}_best_macro_f1"] = float(rs["macro_f1"].mean())
            row[f"delta_macro_f1_vs_{nm}_best"] = row["macro_f1"] - row[f"{nm}_best_macro_f1"]
            dlo, dhi = M.boot_ci(mc, ev.W, mc_ref=ev.mconf(rf))
            row[f"delta_vs_{nm}_best_ci_lo"], row[f"delta_vs_{nm}_best_ci_hi"] = dlo, dhi
        out_rows.append(row)
        base = {"stage": "nested_auto", "feature_set": name, "version": "선택", "model": "안쪽 fold 선택"}
        pc += per_class_rows(cm, s, base)
        cf += conf_rows(cm, C, base)
        fd += ev.fold_rows(o_, base)
    nr = pd.DataFrame(out_rows)
    io.write_csv(nr, out / "nested_results.csv")
    io.write_csv(pd.DataFrame(pc), out / "nested_per_class.csv")
    io.write_csv(pd.DataFrame(cf), out / "nested_confusion.csv")
    io.write_csv(pd.DataFrame(fd), out / "nested_fold_scores.csv")
    io.write_csv(pd.DataFrame(prm), out / "nested_best_params.csv")
    io.write_csv(pd.concat(picks_all), out / "nested_auto_selection.csv")
    print(nr[["stage", "feature_set", "version", "model", "macro_f1", "macro_f1_ci_lo", "macro_f1_ci_hi", "accuracy", "balanced_accuracy",
              "NC1_best_macro_f1", "delta_macro_f1_vs_NC1_best", "delta_vs_NC1_best_ci_lo", "delta_vs_NC1_best_ci_hi"]].round(3).to_string(index=False), flush=True)
    return nr, cands, oofs, auto_oof, ref


# ------------------------------------------------------------------ 중요도
def importance_job(fs, model, o):
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import f1_score, make_scorer
    spec = FS[fs]
    cols = spec["num"] + spec["cat"]
    sid = f"r0_o{o}"
    tr, te = M.split_masks(sid)
    X = M.assemble("strict", sid, cols)
    y = M.frames()["strict"].y.to_numpy()
    K = int(y.max()) + 1
    _, pipe = M.fit_predict(model, M.default_params(model), M.seed_of("imp", fs, model, o), spec, X[tr], y[tr], X[te], K, return_model=True)
    sc = make_scorer(f1_score, average="macro", labels=list(range(K)), zero_division=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pi = permutation_importance(pipe, X[te], y[te], scoring=sc, n_repeats=20, random_state=M.seed_of("pi", fs, model, o), n_jobs=1)
    clf = pipe.named_steps["clf"]
    native = np.full(len(cols), np.nan)
    if model == "LR":
        native[:len(spec["num"])] = np.abs(clf.coef_).mean(0)[:len(spec["num"])]
    elif model == "RF":
        native[:len(spec["num"])] = clf.feature_importances_[:len(spec["num"])]
    return pd.DataFrame({"feature_set": fs, "model": model, "fold": o, "feature": cols, "perm_importance": pi.importances_mean, "native_importance": native})


def stage_importance(cm, out):
    ic = cm["importance"]
    dfs = Parallel(n_jobs=cm["n_jobs"])(delayed(importance_job)(fs, m, o) for fs in ic["feature_sets"] for m in ic["models"] for o in range(5))
    raw = pd.concat(dfs, ignore_index=True)
    g = raw.groupby(["feature_set", "model", "feature"], sort=False).agg(perm_importance_mean=("perm_importance", "mean"), perm_importance_sd_folds=("perm_importance", "std"),
                                                                        native_importance_mean=("native_importance", "mean")).reset_index()
    role = {**{c: "계측 기인(instrument)" for c in M.INSTRUMENT}, **{c: "혼합(mixed)" for c in M.MIXED},
            "thickness_mm": "두께", "V3_per_th": "두께 정규화", "R3_per_th": "두께 정규화"}
    g["role"] = g.feature.map(role).fillna("레벨 변형")
    g["native_kind"] = g.model.map({"LR": "표준화 계수 절댓값 평균", "RF": "불순도 감소"}).fillna("")
    io.write_csv(g, out / "feature_importance.csv")
    io.write_csv(raw, out / "feature_importance_folds.csv")
    print(g[g.model == "HGB"].sort_values(["feature_set", "perm_importance_mean"], ascending=[True, False]).groupby("feature_set").head(6)
          [["feature_set", "feature", "role", "perm_importance_mean", "perm_importance_sd_folds"]].round(3).to_string(index=False), flush=True)
    return g


# ------------------------------------------------------------------ 마무리
def calib(y, p, K):
    eps = 1e-6
    p = np.clip(p, eps, 1)
    p = p / p.sum(1, keepdims=True)
    ll = float(-np.log(p[np.arange(len(y)), y]).mean())
    brier = float(((p - np.eye(K)[y]) ** 2).sum(1).mean())
    conf, hit = p.max(1), (p.argmax(1) == y).astype(float)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = float(sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
    return ll, brier, ece


def stage_finalize(cm, out, ev, rows, res_s, nres, nr, cands, oofs, auto_oof, ref):
    K, y, d = ev.K, ev.y, ev.d
    classes = cm["classes"]
    Rs = cm["screen"]["repeats"]
    # 통합 결과표
    allr = pd.concat([rows, nr], ignore_index=True)
    io.write_csv(allr, out / "dielectric_only_results.csv")
    io.write_csv(pd.concat([pd.read_csv(out / "screen_per_class.csv"), pd.read_csv(out / "nested_per_class.csv")]), out / "per_class_metrics.csv")
    io.write_csv(pd.concat([pd.read_csv(out / "screen_confusion.csv"), pd.read_csv(out / "nested_confusion.csv")]), out / "confusion_matrices.csv")
    io.write_csv(pd.concat([pd.read_csv(out / "screen_fold_scores.csv"), pd.read_csv(out / "nested_fold_scores.csv")]), out / "fold_scores.csv")

    # 전처리별 요약(1단계): 특징 집합·판마다 최고 모델과 우선 모델 평균
    best = rows.sort_values("macro_f1", ascending=False).groupby(["feature_set", "version"], sort=False).head(1)
    pm = rows[rows.model.isin(cm["screen"]["priority_models"])].groupby(["feature_set", "version"]).macro_f1.mean().rename("macro_f1_mean_priority_models")
    am = rows.groupby(["feature_set", "version"]).agg(macro_f1_mean_all_models=("macro_f1", "mean"), macro_f1_min_model=("macro_f1", "min")).reset_index()
    bs = best.merge(pm.reset_index(), on=["feature_set", "version"]).merge(am, on=["feature_set", "version"])
    bs["note"] = bs.feature_set.map(lambda f: FS[f]["note"])
    io.write_csv(bs, out / "preprocessing_summary.csv")

    # 활용률
    util = []
    for fs, s in FS.items():
        for ver in s["versions"]:
            full, cov0, covf = ev.coverage(fs, ver, Rs)
            b = bs[(bs.feature_set == fs) & (bs.version == ver)].iloc[0]
            util.append({"feature_set": fs, "version": ver, "kind": s["kind"], "n_features": len(s["num"]) + len(s["cat"]), "n_evaluated": len(y),
                         "n_with_feature_full_fit": int(full.sum()), "pct_with_feature_full_fit": 100 * float(full.mean()),
                         "pct_with_feature_fold_fit_test": 100 * covf, "n_without_feature_r0": int((~cov0).sum()),
                         "best_model": b.model, "accuracy_all": b.accuracy, "accuracy_with_feature": b.accuracy_covered, "accuracy_without_feature": b.accuracy_uncovered})
    util = pd.DataFrame(util)
    io.write_csv(util, out / "utilization.csv")

    # 엄격판 대 후보 포함판(같은 모델, 같은 fold)
    sv = rows[rows.version == "strict"].merge(rows[rows.version == "candidate"], on=["feature_set", "model"], suffixes=("_strict", "_candidate"))
    cmp_rows = []
    for x in sv.itertuples():
        a = M.oof_from(res_s, x.feature_set, "strict", x.model, Rs)
        b = M.oof_from(res_s, x.feature_set, "candidate", x.model, Rs)
        lo, hi = M.boot_ci(ev.mconf(b), ev.W, mc_ref=ev.mconf(a))
        gC = (d.grade == "C").to_numpy()
        cmp_rows.append({"feature_set": x.feature_set, "model": x.model, "macro_f1_strict": x.macro_f1_strict, "macro_f1_candidate": x.macro_f1_candidate,
                         "delta_candidate_minus_strict": x.macro_f1_candidate - x.macro_f1_strict, "delta_ci_lo": lo, "delta_ci_hi": hi,
                         "accuracy_gradeC_strict": float((a.argmax(-1)[:, gC] == y[gC]).mean()), "accuracy_gradeC_candidate": float((b.argmax(-1)[:, gC] == y[gC]).mean()),
                         "accuracy_gradeAB_strict": float((a.argmax(-1)[:, ~gC] == y[~gC]).mean()), "accuracy_gradeAB_candidate": float((b.argmax(-1)[:, ~gC] == y[~gC]).mean()),
                         "n_gradeC": int(gC.sum())})
    svc = pd.DataFrame(cmp_rows)
    io.write_csv(svc, out / "strict_vs_candidate.csv")

    # 두께 분리 비교(같은 모델)
    th = []
    pairs = [("V0-seg", "V0-seg+TH"), ("V3", "V3+TH"), ("R3", "R3+TH"), ("Z3", "Z3+TH"), ("D3", "D5"), ("D3x", "D3x+TH")]
    nc_s = pd.read_csv(io.out_dir("s07_confound_controls") / "negative_controls_summary.csv")
    for a, b in pairs:
        for ver in FS[b]["versions"]:
            va = ver if ver in FS[a]["versions"] else "strict"
            for m in cm["screen"]["models"]:
                ra = rows[(rows.feature_set == a) & (rows.version == va) & (rows.model == m)].iloc[0]
                rb = rows[(rows.feature_set == b) & (rows.version == ver) & (rows.model == m)].iloc[0]
                n4 = nc_s[(nc_s.control == "NC4") & (nc_s.model == m)].macro_f1_mean.iloc[0]
                oa, ob = M.oof_from(res_s, a, va, m, Rs), M.oof_from(res_s, b, ver, m, Rs)
                o4 = M.oof_from(nres, "NC4", "strict", m, Rs)
                lo, hi = M.boot_ci(ev.mconf(ob), ev.W, mc_ref=ev.mconf(o4))
                th.append({"base": a, "with_thickness": b, "version": ver, "model": m, "macro_f1_base": ra.macro_f1, "macro_f1_with_thickness": rb.macro_f1,
                           "macro_f1_thickness_only_NC4": n4, "gain_from_thickness": rb.macro_f1 - ra.macro_f1, "gain_over_thickness_only": rb.macro_f1 - n4,
                           "gain_over_thickness_only_ci_lo": lo, "gain_over_thickness_only_ci_hi": hi})
    th = pd.DataFrame(th)
    io.write_csv(th, out / "thickness_ablation.csv")

    # OOF 확률 저장
    od = out / "oof"
    od.mkdir(exist_ok=True)
    index = []
    for c in cands:
        f = od / f"oof_nested_{safe(c[0])}_{c[1]}_{c[2]}.parquet"
        oof_frame(ev, cm, oofs[c]).to_parquet(f, index=False)
        index.append({"file": f.name, "stage": "nested", "feature_set": c[0], "version": c[1], "model": c[2], "repeats": oofs[c].shape[0]})
    for name, o_ in auto_oof.items():
        f = od / f"oof_nested_auto_{safe(name)}.parquet"
        oof_frame(ev, cm, o_).to_parquet(f, index=False)
        index.append({"file": f.name, "stage": "nested_auto", "feature_set": name, "version": "선택", "model": "안쪽 fold 선택", "repeats": o_.shape[0]})
    for nm, o_ in ref.items():
        f = od / f"oof_nested_auto_{nm}.parquet"
        oof_frame(ev, cm, o_).to_parquet(f, index=False)
        index.append({"file": f.name, "stage": "nested_auto", "feature_set": nm, "version": "strict", "model": "안쪽 fold 선택(대조)", "repeats": o_.shape[0]})
    for x in best.itertuples():
        src = nres if FS[x.feature_set]["kind"] == "nc" else res_s
        f = od / f"oof_screen_{safe(x.feature_set)}_{x.version}_{x.model}.parquet"
        oof_frame(ev, cm, M.oof_from(src, x.feature_set, x.version, x.model, Rs)).to_parquet(f, index=False)
        index.append({"file": f.name, "stage": "screen(특징 집합별 최고 모델)", "feature_set": x.feature_set, "version": x.version, "model": x.model, "repeats": Rs})
    io.write_csv(pd.DataFrame(index), od / "oof_index.csv")

    # 융합 준비도: 확률의 질(로그 손실·Brier·ECE), 등급·conf별 정확도
    prior = np.bincount(y, minlength=K) / len(y)
    ll0 = float(-np.log(prior[y]).mean())
    fr_rows = []
    named = {f"{c[0]}|{c[1]}|{c[2]}": oofs[c] for c in cands} | auto_oof | {f"{k}(대조)": v for k, v in ref.items()}
    cs = pd.read_parquet(io.out_dir("s05_sample_table") / "sample_features_candidate.parquet").set_index("task_id").reindex(d.task_id)
    for nm, o_ in named.items():
        l, b, e = zip(*[calib(y, o_[r], K) for r in range(o_.shape[0])])
        pred = o_.argmax(-1)
        hit = (pred == y)
        row = {"candidate": nm, "log_loss": float(np.mean(l)), "log_loss_prior_only": ll0, "log_loss_gain_vs_prior": ll0 - float(np.mean(l)),
               "brier": float(np.mean(b)), "ece": float(np.mean(e)), "accuracy": float(hit.mean())}
        for g in "ABC":
            row[f"accuracy_grade_{g}"] = float(hit[:, (d.grade == g).to_numpy()].mean())
        cc = cs.conf_cont.to_numpy()
        for lab_, m_ in (("conf_0", cc <= 0), ("conf_0-0.3", (cc > 0) & (cc <= 0.3)), ("conf_0.3-0.6", (cc > 0.3) & (cc <= 0.6)), ("conf_0.6-1", cc > 0.6)):
            row[f"accuracy_{lab_}"] = float(hit[:, m_].mean()) if m_.any() else np.nan
            row[f"n_{lab_}"] = int(m_.sum())
        from scipy.stats import spearmanr
        row["spearman_conf_vs_correct"] = float(spearmanr(cc, hit.mean(0)).statistic)
        fr_rows.append(row)
    fready = pd.DataFrame(fr_rows)
    io.write_csv(fready, out / "fusion_readiness.csv")

    # 융합용 특징 데이터셋(스와치 1,678 / 의류 70). 라벨은 넣지 않는다(split_manifest에 있음). 의류 예측은 만들지 않는다(S10).
    fd_ = io.out_dir(STAGE) / "fusion_inputs"
    fd_.mkdir(exist_ok=True)
    s5 = io.out_dir("s05_sample_table")
    st_, ca_ = pd.read_parquet(s5 / "sample_features_strict.parquet"), pd.read_parquet(s5 / "sample_features_candidate.parquet")
    keep = ["task_id", "list_name", "color_id", "master_id", "garment_id", "piece_id", "thickness_mm", "grade", "a2_hw_epoch", "a2_state_id", "a2_state_level",
            "a2_capdac_mode", "V0-seg", "V1", "V3", "R3", "M3", "MR3", "Z3", "V5-pair", "R5-pair"] + M.MIXED
    f_ = st_[keep].rename(columns={"color_id": "sample_id", "V3": "V3_strict", "R3": "R3_strict"})
    f_["V3_candidate"], f_["R3_candidate"] = ca_.V3.to_numpy(), ca_.R3.to_numpy()
    f_["value_source"], f_["conf_step"], f_["conf_cont"] = ca_.value_source.to_numpy(), ca_.conf_step.to_numpy(), ca_.conf_cont.to_numpy()
    f_["sigma_total_pF"] = ca_.sigma_total_pF.to_numpy()
    sc_ = pd.read_csv(io.out_dir("s06_validity") / "sample_scope_flags.csv", dtype={"task_id": str})
    f_ = f_.merge(sc_[[c for c in sc_.columns if c == "task_id" or "scope" in c]], on="task_id", how="left")
    for nm, sub in (("swatch", f_[f_.list_name == "SWATCH"]), ("garment", f_[f_.list_name == "GARMENT"])):
        sub.to_parquet(fd_ / f"diel_features_{nm}.parquet", index=False)
        io.write_csv(sub, fd_ / f"diel_features_{nm}.csv")
    io.check(len(f_) == 1748, "융합용 특징표 1,748행(스와치 1,678 + 의류 70)")

    # E3 판정과 추천
    def nrow(fs, ver, m):
        r = nr[(nr.feature_set == fs) & (nr.version == ver) & (nr.model == m)]
        return r.iloc[0] if len(r) else None
    prim = [nrow("V3", "strict", "LR"), nrow("V3", "strict", "HGB"), nrow("R3", "strict", "LR"), nrow("R3", "strict", "HGB")]
    auto_p = nr[nr.feature_set == "AUTO-주경로(V3·R3 엄격)"].iloc[0]
    auto_d = nr[nr.feature_set == "AUTO-유전율"].iloc[0]
    auto_t = nr[nr.feature_set == "AUTO-유전율+두께"].iloc[0]
    raw_s = rows[(rows.feature_set.isin(["V0-seg", "V1"]))].sort_values("macro_f1", ascending=False).groupby("feature_set").head(1)
    e3_primary = bool(auto_p["delta_vs_NC1_best_ci_lo"] <= 0)
    e3_raw = bool((raw_s["delta_vs_NC1_best_ci_lo"] <= 0).all())
    ev7 = json.loads((io.out_dir("s07_confound_controls") / "evidence_grade.json").read_text(encoding="utf-8"))
    rec = {
        "evidence": {"E1": ev7["E1_within_state_signal"], "E1_status": ev7.get("E1_status"), "E1_detail": ev7["E1_detail"], "E2": "미판정(S9 미실행)",
                     "E3_primary_not_above_NC1": e3_primary, "E3_raw_or_dC_not_above_NC1": e3_raw,
                     "primary_auto_macro_f1": float(auto_p.macro_f1), "NC1_macro_f1": float(auto_p["NC1_best_macro_f1"]),
                     "primary_minus_NC1": float(auto_p["delta_macro_f1_vs_NC1_best"]),
                     "primary_minus_NC1_ci": [float(auto_p["delta_vs_NC1_best_ci_lo"]), float(auto_p["delta_vs_NC1_best_ci_hi"])]},
        "auto_selected": {k: {"macro_f1": float(v.macro_f1), "ci": [float(v.macro_f1_ci_lo), float(v.macro_f1_ci_hi)], "minus_NC1": float(v["delta_macro_f1_vs_NC1_best"]),
                              "minus_NC1_ci": [float(v["delta_vs_NC1_best_ci_lo"]), float(v["delta_vs_NC1_best_ci_hi"])],
                              "minus_NC4": float(v["delta_macro_f1_vs_NC4_best"]), "minus_NC4_ci": [float(v["delta_vs_NC4_best_ci_lo"]), float(v["delta_vs_NC4_best_ci_hi"])]}
                          for k, v in (("주경로", auto_p), ("유전율", auto_d), ("유전율+두께", auto_t))},
        "chance": ev7["chance"],
        "fusion_inputs": {"features": ["V3_strict", "R3_strict", "V3_candidate", "R3_candidate", "V0-seg", "Z3", "M3"] + M.MIXED,
                          "refit_in_train_fold": M.SAMPLE_FIT + ["conf_cont", "결측 대치", "표준화"], "excluded_instrument_features": M.INSTRUMENT,
                          "reliability_weight": "conf_step(등급 기반) 또는 conf_cont", "controls_to_carry": ["NC1", "NC2", "NC4"],
                          "weight_grid": [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]},
    }
    (out / "recommendation.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("[S8] 추천·증거:", json.dumps(rec["evidence"], ensure_ascii=False, default=float), flush=True)
    print(svc.groupby("feature_set")[["macro_f1_strict", "macro_f1_candidate", "delta_candidate_minus_strict", "accuracy_gradeC_strict", "accuracy_gradeC_candidate"]].mean().round(3).to_string(), flush=True)
    print(fready[["candidate", "log_loss", "log_loss_prior_only", "ece", "accuracy_grade_A", "accuracy_grade_C", "spearman_conf_vs_correct"]].round(3).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(io.ROOT / "config" / "config.yaml"))
    ap.add_argument("--stop-after", choices=["screen", "nested", "importance", "all"], default="all")
    args = ap.parse_args()
    cfg = io.load_config(args.config)
    cm = M.load_cfg_m()
    out = io.out_dir(STAGE)
    (out / "cache").mkdir(exist_ok=True)
    io.write_run_meta(STAGE, cfg, {"modeling_config_sha256": cm["_sha256"]})
    t0 = time.time()
    ev = Evaluator(cm)
    rows, res_s, nres = stage_screen(cm, out, ev)
    print(f"[S8] 1단계 누적 {M._fmt(time.time() - t0)}", flush=True)
    if args.stop_after == "screen":
        return
    nr, cands, oofs, auto_oof, ref = stage_nested(cm, out, ev, rows)
    print(f"[S8] 2단계 누적 {M._fmt(time.time() - t0)}", flush=True)
    if args.stop_after == "nested":
        return
    stage_importance(cm, out)
    if args.stop_after == "importance":
        return
    stage_finalize(cm, out, ev, rows, res_s, nres, nr, cands, oofs, auto_oof, ref)
    print(f"[S8] 끝. 총 {M._fmt(time.time() - t0)}", flush=True)


if __name__ == "__main__":
    main()
