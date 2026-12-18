"""S7–S8 공통: 모델링 표, fold 안 재추정 특징, 특징 집합, 모델, 실행기(진행률·재개), 지표.

이 모듈은 라벨을 쓴다. S0–S6 코드는 이 모듈을 import 하지 않는다.
시료에서 추정하는 통계량(M3·MR3·Z3의 상태별 중앙값·MAD, V5·R5의 쌍 오프셋)은 fold_features()가
훈련 fold 시료만으로 다시 계산한다. 결측 대치·표준화는 파이프라인 안에서 훈련 fold로만 맞춘다.
"""
from __future__ import annotations

import functools
import os
import pickle
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import foldsafe, io, labels

SAMPLE_FIT = ["M3", "MR3", "Z3", "V5-pair", "R5-pair"]
INSTRUMENT = ["f_sd_raw", "f_mad_raw", "f_iqr_raw", "f_q95_q05", "f_range_raw", "f_main_mad",
              "f_n_valid", "f_capdac", "f_capdac_fixed", "f_capdac_match"]
MIXED = ["f_n_levels", "f_main_frac", "f_max_abs_jump", "f_n_transient", "f_main_slope_per100",
         "f_first_last10_diff", "f_acf1_main"]
NC1_NUM, NC1_CAT = ["a2_state_level", "order_global", "order_in_epoch"], ["a2_hw_epoch", "a2_capdac_mode"]
BASELINE_LEVEL = ["a2_B3", "a2_B4", "orig_baseline_mean_pF"]


def _fs(num, cat=(), kind="diel", versions=("strict",), main=None, note=""):
    return {"num": list(num), "cat": list(cat), "kind": kind, "versions": list(versions),
            "main": list(main if main is not None else num), "note": note}


BOTH = ("strict", "candidate")
FEATURE_SETS = {
    # 음성 대조(계측 상태·품질·두께만)
    "NC1": _fs(NC1_NUM, NC1_CAT, "nc", note="구간 ID, 상태 레벨, 측정 순서, 모드"),
    "NC2": _fs(NC1_NUM + INSTRUMENT + BASELINE_LEVEL, NC1_CAT, "nc", note="NC1 + 계측 기인 특징 + Baseline 레벨"),
    "NC3": _fs(["conf_step", "conf_cont", "miss_V3", "miss_Z3", "miss_V2", "n_runs_total", "n_states_observed"], ["grade"], "nc",
               note="등급, 결측 여부, conf"),
    "NC4": _fs(["thickness_mm"], kind="nc", note="원단 대표 두께만"),
    "NC1-순서": _fs(["order_global"], kind="nc", note="대조 분해: 측정 순서만"),
    "NC1-상태": _fs(["a2_state_level"], NC1_CAT, "nc", note="대조 분해: 구간 ID·상태 레벨·모드(측정 순서 제외)"),
    "NC1-레벨": _fs(["a2_state_level"], kind="nc", note="대조 분해: 상태 레벨만"),
    # D1: 변형 하나
    "V0-mean": _fs(["V0-mean"], note="원시 평균"),
    "V0-seg": _fs(["V0-seg"], note="원시 주 레벨"),
    "V1": _fs(["V1"], note="기록된 ΔC"),
    "V2": _fs(["V2"], note="연결 Baseline 재요약"),
    "V3": _fs(["V3"], versions=BOTH, note="구간·상태 중앙값 차감(주 경로, 가산)"),
    "V3-loc": _fs(["V3-loc"], note="시간 국소 차감"),
    "R1": _fs(["R1"], note="기록 Baseline 기준 상대 변화율"),
    "R3": _fs(["R3"], versions=BOTH, note="상대 변화율(주 경로, 상대)"),
    "R3-loc": _fs(["R3-loc"], note="시간 국소 기준 상대 변화율"),
    "M3": _fs(["M3"], note="상태별 시료 중앙값 제거(fold 안 재추정)"),
    "MR3": _fs(["MR3"], note="상태별 시료 중앙값 비(fold 안 재추정)"),
    "Z3": _fs(["Z3"], note="상태 안 로버스트 z(fold 안 재추정)"),
    "V5-pair": _fs(["V5-pair"], note="쌍 오프셋 가산(fold 안 재추정)"),
    "R5-pair": _fs(["R5-pair"], note="쌍 오프셋 상대(fold 안 재추정)"),
    # 복합
    "V3+R3": _fs(["V3", "R3"], versions=BOTH, note="가산 + 상대"),
    "V5+R5": _fs(["V5-pair", "R5-pair"], note="쌍 오프셋 가산 + 상대"),
    "D3": _fs(["V3", "R3", "V0-seg"], versions=BOTH, main=["V3", "R3"], note="V3 + R3 + 원시 주 레벨"),
    "D3x": _fs(["V3", "R3", "V0-seg", "M3", "Z3"] + MIXED, versions=BOTH, main=["V3", "R3"],
               note="계측 기인 특징을 제외한 복합(레벨 변형 + mixed 특징 7개)"),
    "D3x+inst": _fs(["V3", "R3", "V0-seg", "M3", "Z3"] + MIXED + INSTRUMENT, kind="ref", main=["V3", "R3"],
                    note="참고: D3x에 계측 기인 특징을 더함(소재 모델 입력으로 쓰지 않는다)"),
    "NC1+V3R3": _fs(NC1_NUM + ["V3", "R3"], NC1_CAT, "ref", main=["V3", "R3"],
                    note="참고(증분 검증): 계측 상태 대조 NC1에 V3·R3를 더함. NC1보다 늘어나는 만큼만 상태 밖 정보"),
    "NC1+D3x": _fs(NC1_NUM + ["V3", "R3", "V0-seg", "M3", "Z3"] + MIXED, NC1_CAT, "ref", main=["V3", "R3"],
                   note="참고(증분 검증): NC1에 D3x를 더함"),
    "D3+miss": _fs(["V3", "R3", "V0-seg", "miss_V3"], kind="ref", main=["V3", "R3"], note="참고: D3 + 결측 표시"),
    "D4": _fs(["Z3", "M3", "MR3"], main=["Z3"], note="상태 제거판(fold 안 재추정)"),
    "Z3-full": _fs(["Z3_full"], kind="ref", note="참고: 전체 시료로 맞춘 Z3(시험 시료의 특징값을 통계량에 포함)"),
    "D4-full": _fs(["Z3_full", "M3_full", "MR3_full"], kind="ref", main=["Z3_full"], note="참고: 전체 적합 상태 제거판"),
    # 두께 결합
    "V0-seg+TH": _fs(["V0-seg", "thickness_mm", "V0seg_per_th"], kind="thick", main=["V0-seg"], note="원시 주 레벨 + 두께"),
    "V3+TH": _fs(["V3", "thickness_mm", "V3_per_th"], kind="thick", versions=BOTH, main=["V3"], note="V3 + 두께"),
    "R3+TH": _fs(["R3", "thickness_mm", "R3_per_th"], kind="thick", versions=BOTH, main=["R3"], note="R3 + 두께"),
    "Z3+TH": _fs(["Z3", "thickness_mm"], kind="thick", main=["Z3"], note="Z3 + 두께"),
    "D5": _fs(["V3", "R3", "V0-seg", "thickness_mm", "V3_per_th", "R3_per_th"], kind="thick", versions=BOTH, main=["V3", "R3"],
              note="D3 + 두께 + 두께 정규화"),
    "D3x+TH": _fs(["V3", "R3", "V0-seg", "M3", "Z3"] + MIXED + ["thickness_mm", "V3_per_th", "R3_per_th"], kind="thick",
                  versions=BOTH, main=["V3", "R3"], note="계측 기인 제외 복합 + 두께"),
    "NC1+TH": _fs(NC1_NUM + ["thickness_mm"], NC1_CAT, "nc", note="대조: 계측 상태 + 두께"),
}

MODEL_KO = {"LR": "로지스틱 회귀", "KNN": "k-최근접", "SVM": "SVM(RBF)", "RF": "랜덤 포레스트", "HGB": "히스토그램 GB",
            "XGB": "XGBoost", "LGBM": "LightGBM", "CAT": "CatBoost", "MLP": "소규모 MLP", "HGB_fast": "히스토그램 GB(60회)"}
NAN_NATIVE = {"HGB", "HGB_fast", "XGB", "LGBM", "CAT"}
NEEDS_SCALE = {"LR", "KNN", "SVM", "MLP"}

PARAM_SPACE = {
    "LR": {"C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]},
    "KNN": {"n_neighbors": [3, 5, 9, 15, 25, 41, 61], "weights": ["uniform", "distance"]},
    "SVM": {"C": [0.1, 0.3, 1, 3, 10, 30, 100], "gamma": ["scale", 0.01, 0.03, 0.1, 0.3, 1, 3]},
    "RF": {"n_estimators": [300], "max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5, 10, 20], "max_features": ["sqrt", 1.0]},
    "HGB": {"max_iter": [100, 200, 400], "learning_rate": [0.03, 0.06, 0.1, 0.2], "max_leaf_nodes": [7, 15, 31],
            "min_samples_leaf": [5, 10, 20, 40], "l2_regularization": [0.0, 0.1, 1.0]},
    "XGB": {"n_estimators": [150, 300, 600], "max_depth": [2, 3, 4, 6], "learning_rate": [0.03, 0.06, 0.1, 0.2],
            "subsample": [0.7, 0.85, 1.0], "min_child_weight": [1, 3, 10], "reg_lambda": [1.0, 5.0]},
    "LGBM": {"n_estimators": [150, 300, 600], "num_leaves": [7, 15, 31], "learning_rate": [0.03, 0.06, 0.1],
             "min_child_samples": [5, 10, 20, 40], "subsample": [0.7, 0.85, 1.0], "reg_lambda": [0.0, 1.0, 5.0]},
    "CAT": {"iterations": [200, 400], "depth": [3, 4, 6], "learning_rate": [0.03, 0.06, 0.1, 0.2], "l2_leaf_reg": [1, 3, 10]},
    "MLP": {"hidden_layer_sizes": [(16,), (32,), (32, 16), (64, 32)], "alpha": [1e-4, 1e-3, 1e-2, 1e-1], "learning_rate_init": [1e-3, 3e-3]},
}


# ---------------------------------------------------------------- 설정·자료
def load_cfg_m(path: str | os.PathLike | None = None) -> dict:
    p = Path(path) if path else io.ROOT / "config" / "modeling.yaml"
    c = yaml.safe_load(p.read_text(encoding="utf-8"))
    c["_path"], c["_sha256"] = str(p), io.sha256_file(p)
    io.apply_local_paths(c, "splits")   # reuse_spectral_outer 경로만 워크스테이션별로 바꿀 수 있다
    return c


def seed_of(*key) -> int:
    return zlib.crc32("|".join(map(str, key)).encode()) % (2 ** 31 - 1)


def run_table() -> pd.DataFrame:
    rf = pd.read_parquet(io.out_dir("s01_run_features") / "run_features.parquet")
    es = pd.read_parquet(io.out_dir("s02_epochs_states") / "epoch_state.parquet")
    add = [c for c in rf.columns if c not in es.columns]
    return es.merge(rf[["run_id"] + add], on="run_id", how="left")


def build_frames(cfg: dict, cfg_m: dict) -> dict:
    """스와치 1,678행의 엄격판·후보 포함판 모델링 표(같은 행 순서, task_id 정렬). 라벨 y(0–4) 포함."""
    lab = labels.load_labels(cfg)[["task_id", cfg_m["target"]]].rename(columns={cfg_m["target"]: "label"})
    s5 = io.out_dir("s05_sample_table")
    out = {}
    all_s = pd.read_parquet(s5 / "sample_features_strict.parquet")
    t = pd.to_datetime(all_s.a2_started_at)
    order_global = t.rank(method="first") / len(all_s)
    order_in_epoch = t.groupby(all_s.a2_hw_epoch).rank(method="first", pct=True)
    for ver in ("strict", "candidate"):
        d = pd.read_parquet(s5 / f"sample_features_{ver}.parquet")
        assert (d.task_id == all_s.task_id).all()
        d["order_global"], d["order_in_epoch"] = order_global.to_numpy(), order_in_epoch.to_numpy()
        d = d[d.list_name == "SWATCH"].merge(lab, on="task_id", how="left").sort_values("task_id").reset_index(drop=True)
        d["y"] = d.label.map({c: i for i, c in enumerate(cfg_m["classes"])}).astype(int)
        for c in ("V3", "Z3", "V2"):
            d[f"miss_{c}"] = d[c].isna().astype(float)
        for c in ("Z3", "M3", "MR3"):
            d[f"{c}_full"] = d[c]
        for c in ("a2_hw_epoch", "a2_capdac_mode", "grade", "a2_state_id"):
            d[c] = d[c].fillna("NA").astype(str)
        d["stratum"] = np.where(d.a2_state_id == "NA", "NA:" + d.a2_hw_epoch, d.a2_state_id)
        out[ver] = d
    assert (out["strict"].task_id == out["candidate"].task_id).all()
    return out


def frames_path() -> Path:
    return io.out_dir("s07_confound_controls") / "cache" / "frames.pkl"


@functools.lru_cache(maxsize=1)
def frames() -> dict:
    with open(frames_path(), "rb") as f:
        return pickle.load(f)


@functools.lru_cache(maxsize=1)
def manifest() -> pd.DataFrame:
    m = pd.read_csv(io.out_dir("s07_confound_controls") / "split_manifest.csv", dtype={"task_id": str, "sample_id": str, "master_id": str})
    m = m[m.role == "cv_swatch"].sort_values("task_id").reset_index(drop=True)
    assert (m.task_id == frames()["strict"].task_id).all()
    return m


def split_masks(split_id: str):
    """'r0_o1' 또는 'r0_o1_i2' → (train 마스크, test 마스크) (스와치 행 순서)."""
    m = manifest()
    p = split_id.split("_")
    r, o = int(p[0][1:]), int(p[1][1:])
    outer = m[f"outer_r{r}"].to_numpy()
    if len(p) == 2:
        return outer != o, outer == o
    inner = m[f"inner_r{r}_o{o}"].to_numpy()
    i = int(p[2][1:])
    return (inner >= 0) & (inner != i), inner == i


# ---------------------------------------------------------------- fold 안 재추정
def refit_inputs() -> dict:
    rt = run_table()
    s3 = io.out_dir("s03_baselines")
    return {"rt": rt, "main": rt[rt.run_kind == "MAIN"].copy(),
            "rb": pd.read_parquet(s3 / "run_baselines.parquet"), "pairs": pd.read_parquet(s3 / "pair_table.parquet"),
            "within": pd.read_parquet(s3 / "within_run_pairs.parquet"), "ref": pd.read_csv(s3 / "baseline_reference.csv"),
            "rep": set(io.load_cached("analysis_summary").representative_run_id)}


def compute_fold_features(inp: dict, cfg: dict, train_tasks: set, run_a2: pd.Series) -> pd.DataFrame:
    """훈련 fold 시료만으로 통계량·오프셋을 추정해, 모든 스와치의 정책 A2 run에 적용한 값(SAMPLE_FIT 열)."""
    v = foldsafe.refit_variants(inp["main"], inp["rb"], inp["pairs"], inp["within"], inp["rt"], inp["ref"], inp["rep"], cfg, train_tasks)
    v = v.set_index("run_id")[SAMPLE_FIT].reindex(run_a2.to_numpy())
    v.index = run_a2.index
    return v.reset_index(names="task_id")


def foldfeat_path(split_id: str) -> Path:
    d = io.out_dir("s07_confound_controls") / "cache" / "foldfeat"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{split_id}.parquet"


@functools.lru_cache(maxsize=256)
def fold_features(split_id: str) -> pd.DataFrame:
    return pd.read_parquet(foldfeat_path(split_id))


def assemble(ver: str, split_id: str | None, cols: list) -> pd.DataFrame:
    """특징 행렬(스와치 행 순서). split_id가 있으면 SAMPLE_FIT 열을 그 분할의 훈련 시료로 맞춘 값으로 바꾼다."""
    d = frames()[ver]
    need = set(cols)
    X = pd.DataFrame(index=d.index)
    ff = fold_features(split_id) if split_id is not None else None
    base = {}
    for c in ("V3", "R3", "V0-seg", "thickness_mm"):
        base[c] = d[c].to_numpy(dtype=float).copy()
    if ff is not None and ver == "candidate":
        # 후보값 중 쌍 오프셋에서 온 것(시료에서 추정)은 fold 안에서 다시 맞춘 값으로 바꾼다
        m = (d.value_source == "cand_pair_offset").to_numpy()
        base["V3"][m] = ff["V5-pair"].to_numpy()[m]
        base["R3"][m] = ff["R5-pair"].to_numpy()[m]
    for c in cols:
        if c in SAMPLE_FIT:
            X[c] = ff[c].to_numpy() if ff is not None else d[c].to_numpy()
        elif c in base:
            X[c] = base[c]
        elif c == "V3_per_th":
            X[c] = base["V3"] / base["thickness_mm"]
        elif c == "R3_per_th":
            X[c] = base["R3"] / base["thickness_mm"]
        elif c == "V0seg_per_th":
            X[c] = base["V0-seg"] / base["thickness_mm"]
        else:
            X[c] = d[c].to_numpy()
    return X


# ---------------------------------------------------------------- 모델
def default_params(name: str) -> dict:
    return {
        "LR": {"C": 1.0}, "KNN": {"n_neighbors": 15, "weights": "distance"}, "SVM": {"C": 1.0, "gamma": "scale"},
        "RF": {"n_estimators": 300, "min_samples_leaf": 3, "max_features": "sqrt"},
        "HGB": {"max_iter": 200, "learning_rate": 0.1}, "HGB_fast": {"max_iter": 60, "learning_rate": 0.1},
        "XGB": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.1, "subsample": 0.85},
        "LGBM": {"n_estimators": 300, "num_leaves": 15, "learning_rate": 0.06, "min_child_samples": 10, "subsample": 0.85},
        "CAT": {"iterations": 300, "depth": 4, "learning_rate": 0.1},
        "MLP": {"hidden_layer_sizes": (32, 16), "alpha": 1e-3, "learning_rate_init": 1e-3},
    }[name]


def make_estimator(name: str, params: dict, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    if name == "LR":
        return LogisticRegression(max_iter=3000, class_weight="balanced", **params)
    if name == "KNN":
        return KNeighborsClassifier(**params)
    if name == "SVM":
        return SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed, **params)
    if name == "RF":
        return RandomForestClassifier(class_weight="balanced_subsample", n_jobs=1, random_state=seed, **params)
    if name in ("HGB", "HGB_fast"):
        return HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=seed, **params)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", n_jobs=1, random_state=seed, verbosity=0, **params)
    if name == "LGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(class_weight="balanced", n_jobs=1, random_state=seed, verbose=-1, subsample_freq=1, **params)
    if name == "CAT":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(auto_class_weights="Balanced", thread_count=1, random_seed=seed, verbose=0,
                                  allow_writing_files=False, **params)
    if name == "MLP":
        return MLPClassifier(max_iter=600, random_state=seed, **params)
    raise KeyError(name)


def make_pipeline(name: str, params: dict, seed: int, num: list, cat: list):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    steps = []
    if name not in NAN_NATIVE:
        steps.append(("imp", SimpleImputer(strategy="median", keep_empty_features=True)))
    if name in NEEDS_SCALE:
        steps.append(("sc", StandardScaler()))
    numt = Pipeline(steps) if steps else "passthrough"
    tr = [("num", numt, num)]
    if cat:
        tr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return Pipeline([("pre", ColumnTransformer(tr)), ("clf", make_estimator(name, params, seed))])


def fit_predict(name: str, params: dict, seed: int, spec: dict, Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame,
                n_classes: int, return_model: bool = False):
    """훈련 fold로만 맞추고 시험 fold 확률(n, n_classes)을 돌려준다. 대치·표준화·인코딩도 훈련 fold로만 맞춘다."""
    pipe = make_pipeline(name, params, seed, spec["num"], spec["cat"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "XGB":
            from sklearn.utils.class_weight import compute_sample_weight
            pipe.fit(Xtr, ytr, clf__sample_weight=compute_sample_weight("balanced", ytr))
        else:
            pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)
    full = np.zeros((len(Xte), n_classes), dtype=np.float32)
    full[:, np.asarray(pipe.named_steps["clf"].classes_, dtype=int).ravel()] = p
    return (full, pipe) if return_model else full


# ---------------------------------------------------------------- 지표
def conf_matrix(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def scores_from_conf(C: np.ndarray) -> dict:
    """C[..., 실제, 예측] → accuracy, macro_f1, balanced_accuracy (앞 차원에 대해 벡터화)."""
    C = np.asarray(C, dtype=float)
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    sup, pp = C.sum(-1), C.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = np.where(sup > 0, tp / sup, np.nan)
        prec = np.where(pp > 0, tp / pp, 0.0)
        f1 = np.where((2 * tp + (sup - tp) + (pp - tp)) > 0, 2 * tp / (sup + pp), 0.0)
    f1 = np.where(sup > 0, f1, np.nan)
    return {"accuracy": tp.sum(-1) / C.sum((-1, -2)), "macro_f1": np.nanmean(f1, -1), "balanced_accuracy": np.nanmean(rec, -1),
            "precision": prec, "recall": rec, "f1": f1}


def master_conf(y, pred, master_codes, n_masters, k) -> np.ndarray:
    idx = master_codes * k * k + y * k + pred
    return np.bincount(idx, minlength=n_masters * k * k).reshape(n_masters, k, k)


def boot_weights(n_masters: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_masters, np.full(n_masters, 1.0 / n_masters), size=n_boot).astype(float)


def boot_ci(mc: np.ndarray, W: np.ndarray, metric: str = "macro_f1", mc_ref: np.ndarray | None = None):
    """MASTER_ID 단위 부트스트랩 95% 구간. mc: (반복, 마스터, k, k). mc_ref가 있으면 차이의 구간."""
    def stat(m):
        C = np.einsum("bm,rmij->brij", W, m)
        return scores_from_conf(C)[metric].mean(-1)
    s = stat(mc) - (stat(mc_ref) if mc_ref is not None else 0.0)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


# ---------------------------------------------------------------- 실행기(진행률·재개)
def _fmt(sec: float) -> str:
    sec = int(max(sec, 0))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def run_jobs(jobs: list, fn, ckpt: Path, label: str, n_jobs: int = 8, save_every: float = 60.0, describe=str) -> dict:
    """jobs의 각 key에 fn(key)를 병렬 실행한다. 결과를 ckpt에 주기적으로 저장하고, 다시 실행하면 끝난 작업은 건너뛴다.

    진행률·경과 시간·예상 잔여 시간·방금 끝난 작업(모델·fold)을 출력한다.
    """
    from joblib import Parallel, delayed
    done = {}
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            done = pickle.load(f)
    todo = [k for k in jobs if k not in done]
    print(f"[{label}] 작업 {len(jobs)}개 중 {len(jobs) - len(todo)}개는 저장된 결과를 사용, {len(todo)}개 실행 (병렬 {n_jobs})", flush=True)
    if not todo:
        return {k: done[k] for k in jobs}

    def save():
        tmp = ckpt.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(done, f, protocol=4)
        os.replace(tmp, ckpt)

    t0 = last_save = last_print = time.time()
    n = 0
    gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered", batch_size=1)(delayed(_call)(fn, k) for k in todo)
    for k, res in gen:
        done[k] = res
        n += 1
        now = time.time()
        if now - last_print >= 5 or n == len(todo):
            el = now - t0
            eta = el / n * (len(todo) - n)
            print(f"[{label}] {n:>6}/{len(todo)} {100 * n / len(todo):5.1f}% | 경과 {_fmt(el)} | 잔여 {_fmt(eta)} | 방금 끝난 작업: {describe(k)}", flush=True)
            last_print = now
        if now - last_save >= save_every:
            save()
            last_save = now
    save()
    return {k: done[k] for k in jobs}


def _call(fn, k):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return k, fn(k)


# ---------------------------------------------------------------- 작업 함수
def screen_job(key):
    """key = (특징 집합, 판, 모델, 반복, 바깥 fold). 기본 하이퍼파라미터."""
    fs, ver, model, r, o = key
    spec = FEATURE_SETS[fs]
    sid = f"r{r}_o{o}"
    tr, te = split_masks(sid)
    X = assemble(ver, sid, spec["num"] + spec["cat"])
    y = frames()[ver].y.to_numpy()
    t = time.time()
    p = fit_predict(model, default_params(model), seed_of(key), spec, X[tr], y[tr], X[te], n_classes=int(y.max()) + 1)
    return {"p": p, "sec": time.time() - t}


def nested_job(key, n_iter: int, n_inner: int):
    """key = (특징 집합, 판, 모델, 반복, 바깥 fold). 안쪽 fold 무작위 탐색 → 바깥 훈련 전체로 다시 맞춤."""
    from sklearn.model_selection import ParameterSampler
    fs, ver, model, r, o = key
    spec = FEATURE_SETS[fs]
    cols = spec["num"] + spec["cat"]
    y = frames()[ver].y.to_numpy()
    k = int(y.max()) + 1
    space = PARAM_SPACE[model]
    n_all = int(np.prod([len(v) for v in space.values()]))
    cands = [default_params(model)] + list(ParameterSampler(space, n_iter=min(n_iter, n_all), random_state=seed_of("space", model)))
    inner = []
    for i in range(n_inner):
        sid = f"r{r}_o{o}_i{i}"
        tr, va = split_masks(sid)
        X = assemble(ver, sid, cols)
        inner.append((X[tr], y[tr], X[va], y[va]))
    scores = []
    for ci, prm in enumerate(cands):
        f = []
        for (Xtr, ytr, Xva, yva) in inner:
            p = fit_predict(model, prm, seed_of(key, ci), spec, Xtr, ytr, Xva, k)
            f.append(float(scores_from_conf(conf_matrix(yva, p.argmax(1), k))["macro_f1"]))
        scores.append(float(np.mean(f)))
    best = int(np.argmax(scores))
    sid = f"r{r}_o{o}"
    tr, te = split_masks(sid)
    X = assemble(ver, sid, cols)
    p = fit_predict(model, cands[best], seed_of(key, "final"), spec, X[tr], y[tr], X[te], k)
    return {"p": p, "best_params": cands[best], "inner_best": scores[best], "inner_default": scores[0], "n_candidates": len(cands)}


def oof_from(results: dict, fs: str, ver: str, model: str, repeats: int, n_outer: int = 5) -> np.ndarray:
    """작업 결과 → (반복, 시료, 클래스) fold 밖 확률."""
    y = frames()[ver].y.to_numpy()
    out = np.full((repeats, len(y), int(y.max()) + 1), np.nan, dtype=np.float32)
    for r in range(repeats):
        for o in range(n_outer):
            _, te = split_masks(f"r{r}_o{o}")
            out[r, te] = results[(fs, ver, model, r, o)]["p"]
    return out


# ---------------------------------------------------------------- fold 특징 작업·순열 대조
@functools.lru_cache(maxsize=1)
def _refit_ctx():
    return refit_inputs(), io.load_config(str(io.ROOT / "config" / "config.yaml"))


def foldfeat_job(split_id: str, train_mask: np.ndarray | None = None) -> dict:
    """분할 하나의 SAMPLE_FIT 열을 훈련 시료만으로 계산해 저장한다. 이미 있으면 건너뛴다."""
    p = foldfeat_path(split_id)
    d = frames()["strict"]
    if train_mask is None:
        train_mask, _ = split_masks(split_id)
    if not p.exists():
        inp, cfg = _refit_ctx()
        ff = compute_fold_features(inp, cfg, set(d.task_id[train_mask]), d.set_index("task_id").run_A2)
        assert (ff.task_id.to_numpy() == d.task_id.to_numpy()).all()
        tmp = p.with_suffix(".tmp")
        ff.to_parquet(tmp, index=False)
        os.replace(tmp, p)
    ff = pd.read_parquet(p)
    te = ~train_mask
    row = {"split_id": split_id, "n_train": int(train_mask.sum()), "n_test": int(te.sum())}
    for c in SAMPLE_FIT:
        full, fold = d[c].notna().to_numpy(), ff[c].notna().to_numpy()
        row[f"{c}__test_full_fit"] = int((full & te).sum())
        row[f"{c}__test_fold_fit"] = int((fold & te).sum())
        row[f"{c}__test_state_not_in_train"] = int((full & ~fold & te).sum())
    return row


def master_strata(d: pd.DataFrame) -> pd.DataFrame:
    """MASTER_ID별 최빈 (구간·상태) 묶음과 라벨."""
    g = d.groupby("master_id")
    return pd.DataFrame({"stratum": g.stratum.agg(lambda s: s.value_counts().index[0]), "y": g.y.first(), "n": g.size()}).reset_index()


def permute_master_labels(ms: pd.DataFrame, rng: np.random.Generator) -> dict:
    """같은 (구간·상태) 묶음 안에서 MASTER_ID의 소재 라벨을 서로 바꾼다. 묶음 안 MASTER_ID가 하나면 그대로."""
    out = {}
    for _, g in ms.groupby("stratum", sort=True):
        out.update(dict(zip(g.master_id, rng.permutation(g.y.to_numpy()))))
    return out


def nc5_job(key):
    """key = (특징 집합, 모델, 묶음 번호). 묶음마다 순열 n개(반복 0의 fold, 기본 하이퍼파라미터)."""
    fs, model, batch, n_per = key
    spec = FEATURE_SETS[fs]
    d = frames()["strict"]
    y0 = d.y.to_numpy()
    k = int(y0.max()) + 1
    ms = master_strata(d)
    rng = np.random.default_rng(seed_of("nc5", batch))      # 특징 집합·모델과 무관하게 같은 순열을 쓴다
    Xs = []
    for o in range(5):
        sid = f"r0_o{o}"
        tr, te = split_masks(sid)
        X = assemble("strict", sid, spec["num"] + spec["cat"])
        Xs.append((tr, te, X[tr], X[te]))
    res = []
    for j in range(n_per):
        if batch < 0:
            y = y0                                           # 관측값(순열 없음)
        else:
            y = d.master_id.map(permute_master_labels(ms, rng)).to_numpy().astype(int)
        pred = np.zeros(len(y), dtype=int)
        for (tr, te, Xtr, Xte) in Xs:
            pred[te] = fit_predict(model, default_params(model), seed_of(fs, model), spec, Xtr, y[tr], Xte, k).argmax(1)
        s = scores_from_conf(conf_matrix(y, pred, k))
        res.append((float(s["macro_f1"]), float(s["balanced_accuracy"]), float(s["accuracy"])))
        if batch < 0:
            break
    return np.array(res)
