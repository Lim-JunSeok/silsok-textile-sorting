"""Phase 2 공용 도구: 설정, 모델, 표본 가중, Outer 평가(정상·섭동·재측정·의류), 체크포인트.

모델 입력은 분광 특징뿐이다. 배치 번호는 그 행의 White 기준값을 찾는 데만 쓴다.
의류 14벌과 재측정 10건은 예측만 하고 어떤 선택에도 쓰지 않는다(P0-2 (c)의 추가 학습용 6벌 기준만 예외. 그 6벌은 E-022에서 이미 선택에 쓰였다).
"""
from __future__ import annotations

import json
import os
import tempfile
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import augment as aug
from . import config, external
from . import features as ft
from .experiment import Data, git_commit, white_minus_dark
from .models import MODELS
from .splits import inner_splits, outer_splits

CONFIG_FILE = config.CONFIG_DIR / 'phase2_p0.toml'
OUT = config.REPORTS_DIR / 'phase2'
PROTOCOL_V3 = config.CONFIG_DIR / 'garment_adaptation_protocol_v3.toml'
MODEL_NAME = {'logreg': 'Logistic Regression', 'extratrees': 'Extra Trees', 'lightgbm': 'LightGBM', 'tabicl': 'TabICL', 'lda': 'LDA'}
SCHEMES = ('none', 'class', 'master', 'class_master')


def load_config() -> dict:
    with CONFIG_FILE.open('rb') as f:
        return tomllib.load(f)


def garment_split() -> dict:
    with PROTOCOL_V3.open('rb') as f:
        s = tomllib.load(f)['primary_split']
    return {'adapt': tuple(s['adapt']), 'test': tuple(s['test'])}


# ----------------------------------------------------------------------------- 모델

def make_model(key: str, device: str = 'cpu', params: dict | None = None):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if key == 'logreg':
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    if key == 'lda':
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))
    if key in ('lightgbm', 'extratrees'):
        return MODELS[key].build(dict(MODELS[key].defaults if params is None else params), 0, 'cpu')
    if key == 'tabicl':
        return MODELS['tabicl'].build({}, 0, device)
    raise KeyError(f'알 수 없는 모델: {key}')


def fit_model(key: str, X, y, device: str = 'cpu', sample_weight=None, params: dict | None = None, resample_seed: int = 0):
    """sample_weight가 있으면 가중 학습. TabICL·LDA처럼 가중치를 받지 않는 모델은 가중 복원 추출(같은 행 수)로 바꾼다."""
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
    model = make_model(key, device, params)
    kw = {}
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=float)
        if key == 'logreg':
            kw = {'logisticregression__sample_weight': w}
        elif key in ('lightgbm', 'extratrees'):
            kw = {'sample_weight': w}
        else:
            rows = np.random.default_rng(resample_seed).choice(len(y), size=len(y), replace=True, p=w / w.sum())
            X, y = X[rows], y[rows]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(X, y, **kw)
    return model


def proba(model, X, n_classes: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        p = np.asarray(model.predict_proba(np.asarray(X, dtype=np.float32)), dtype=float)
    out = np.zeros((len(X), n_classes))
    out[:, np.asarray(model.classes_).astype(int)] = p
    return out


def sample_weights(y, groups, scheme: str) -> np.ndarray | None:
    """평균이 1이 되도록 맞춘 표본 가중치. none이면 None."""
    if scheme == 'none':
        return None
    y, groups = np.asarray(y), np.asarray(groups)
    n = len(y)
    n_class = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy()
    n_group = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    if scheme == 'class':
        w = 1.0 / n_class
    elif scheme == 'master':
        w = 1.0 / n_group
    elif scheme == 'class_master':
        groups_in_class = pd.DataFrame({'y': y, 'g': groups}).groupby('y')['g'].transform('nunique').to_numpy()
        w = 1.0 / (groups_in_class * n_group)
    else:
        raise KeyError(f'알 수 없는 가중 방식: {scheme}')
    return w * n / w.sum()


# ----------------------------------------------------------------------------- 입력 묶음

def repeat_rel_sd(sample_ids) -> np.ndarray:
    """각 시료의 반복 측정(같은 위치 연속 3회) Raw 값의 채널별 상대 표준편차 (n, 18). 파생 데이터 v1 repeats에서 계산한다."""
    rep = pd.read_parquet(config.DERIVED_DIR / 'v1' / 'repeats.parquet')
    cols = config.feature_columns('raw')
    g = rep.groupby('sample_id')[cols]
    rel = (g.std(ddof=1) / g.mean()).reindex(list(sample_ids))
    if rel.isna().any().any():
        raise ValueError('반복 측정 상대 표준편차를 구할 수 없는 시료가 있다')
    return rel.to_numpy(dtype=float)


class Context:
    def __init__(self, target: str):
        self.cfg = load_config()
        self.target = target
        self.data = Data(target)
        self.src = ft.source_from_data(self.data)
        self.y, self.classes, self.n_cls = self.data.y, self.data.classes, len(self.data.classes)
        wmd = white_minus_dark('v1')
        self.wmd_all = {int(b): wmd.loc[b].to_numpy(dtype=float) for b in (1, 2, 3, 4)}
        self.rel_sd = repeat_rel_sd(self.data.sample_id)
        self.rep = external.load_reproducibility_checked()
        self.rep_src = ft.source_from_frame(self.rep)
        row_of = {s: i for i, s in enumerate(self.data.sample_id)}
        self.rep_row = np.array([row_of[s] for s in self.rep['sample_id']])
        self.gar = external.load_garments().reset_index(drop=True)
        self.gar_src = ft.source_from_frame(self.gar)
        self.outer = {k: (tr, te) for k, tr, te in outer_splits(self.data.groups, self.data.folds)}

    def inner(self, k: int):
        return list(inner_splits(self.data.groups, self.data.folds, k))

    def wmd_of_rows(self, rows) -> dict:
        """그 행들에 실제로 있는 배치의 White만 돌려준다(증강용)."""
        return {int(b): self.wmd_all[int(b)] for b in np.unique(self.data.batch[rows])}

    def augmented_fit(self, model_key: str, feature: str, rows, cfg: aug.AugConfig, seed, device: str,
                      sample_weight=None, params: dict | None = None):
        """rows(학습 행)만으로 증강·특징·모델을 적합한다. 돌려주는 것: (FeatureBuilder, model)."""
        rows = np.asarray(rows)
        src = self.src.take(rows)
        rng = np.random.default_rng(seed)
        src_aug, origin = aug.augment(src, cfg, rng, rel_sd=self.rel_sd[rows], batch=self.data.batch[rows],
                                      wmd_by_batch=self.wmd_of_rows(rows))
        fb = ft.FeatureBuilder(feature).fit(src)
        w = None if sample_weight is None else np.asarray(sample_weight)[origin]
        model = fit_model(model_key, fb.transform(src_aug), self.y[rows][origin], device, sample_weight=w, params=params)
        return fb, model

    def stress(self, rows, which: str, seed) -> list[tuple[str, ft.Source]]:
        rng = np.random.default_rng(seed)
        return aug.stress_suite(self.src.take(rows), self.data.batch[rows], self.wmd_all, self.cfg['stress'][which], rng)

    def inner_scores(self, fb, model, val, seed) -> dict:
        """Inner 검증 행의 정상·섭동 Macro F1."""
        from sklearn.metrics import f1_score
        parts = self.stress(val, 'inner', seed)
        P = proba(model, fb.transform(ft.concat_sources(self.src.take(val), *[s for _, s in parts])), self.n_cls)
        n, labels = len(val), list(range(self.n_cls))
        f1 = lambda p: float(f1_score(self.y[val], p.argmax(axis=1), labels=labels, average='macro', zero_division=0))  # noqa: E731
        clean = f1(P[:n])
        pert = {name: f1(P[(i + 1) * n:(i + 2) * n]) for i, (name, _) in enumerate(parts)}
        base = P[:n].argmax(axis=1)
        flips = {name: float((P[(i + 1) * n:(i + 2) * n].argmax(axis=1) != base).mean()) for i, (name, _) in enumerate(parts)}
        correct = {name: float((P[(i + 1) * n:(i + 2) * n].argmax(axis=1) == self.y[val]).mean()) for i, (name, _) in enumerate(parts)}
        return {'clean': clean, 'perturbed': float(np.mean(list(pert.values()))), 'by_stress': pert, 'flip': flips,
                'accuracy_clean': float((base == self.y[val]).mean()), 'accuracy_stress': correct}

    def outer_eval(self, fb, model, k: int) -> dict:
        """Outer 평가 행(정상 + 섭동), 그 Fold에서 MASTER가 빠진 재측정 행, 의류 70조각을 한 번에 예측한다."""
        _, test = self.outer[k]
        parts = self.stress(test, 'outer', [1000 + k])            # Fold마다 고정된 섭동. 모든 비교 대상이 같은 섭동을 받는다
        rep_here = np.flatnonzero(self.data.outer_fold[self.rep_row] == k)
        srcs = [self.src.take(test)] + [s for _, s in parts]
        if len(rep_here):
            train = self.outer[k][0]
            assert not set(self.rep['split_group_id'].to_numpy()[rep_here]) & set(self.data.groups[train])
            srcs.append(self.rep_src.take(rep_here))
        srcs.append(self.gar_src)
        P = proba(model, fb.transform(ft.concat_sources(*srcs)), self.n_cls)
        n, m = len(test), len(parts)
        out = {'P_clean': P[:n].astype(np.float32),
               'pred_stress': np.stack([P[(i + 1) * n:(i + 2) * n].argmax(axis=1) for i in range(m)]).astype(np.int8),
               'P_rep': P[(m + 1) * n:(m + 1) * n + len(rep_here)].astype(np.float32),
               'P_gar': P[(m + 1) * n + len(rep_here):].astype(np.float32)}
        assert len(out['P_gar']) == len(self.gar)
        out['stress_names'] = np.array([name for name, _ in parts])
        out['rep_index'] = rep_here.astype(np.int16)
        out['test_rows'] = test.astype(np.int32)
        return out

    def provenance(self) -> dict:
        from .source_verify import sha256_file
        return {**self.data.provenance, 'git_commit': git_commit(), 'phase2_config_sha256': sha256_file(CONFIG_FILE),
                'garment_label_version': external.DEFAULT_GARMENT_LABEL_VERSION}


# ----------------------------------------------------------------------------- 체크포인트

def safe(name: str) -> str:
    return name.replace('|', '__').replace('@', '--').replace('+', 'p')


def atomic_write(path: Path, writer) -> None:
    """임시 파일에 쓴 뒤 이름을 바꾼다. 중단돼도 반쯤 쓰인 결과가 남지 않는다. 이미 있는 결과는 덮어쓰지 않는다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'이미 있는 결과를 덮어쓰지 않는다: {path}')
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.tmp_', suffix=path.suffix)
    os.close(fd)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def save_unit(stem: Path, meta: dict, arrays: dict) -> None:
    """한 실행 단위의 결과: <stem>.npz(배열)을 먼저, <stem>.json(기록)을 나중에 쓴다. json이 있으면 완료다."""
    if stem.with_suffix('.npz').exists() and not is_done(stem):
        stem.with_suffix('.npz').unlink()        # json 없이 남은 npz는 중단된 단위의 반쪽 결과다. 다시 만든다
    atomic_write(stem.with_suffix('.npz'), lambda t: np.savez_compressed(open(t, 'wb'), **arrays))
    atomic_write(stem.with_suffix('.json'), lambda t: Path(t).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8'))


def is_done(stem: Path) -> bool:
    return stem.with_suffix('.json').exists()
