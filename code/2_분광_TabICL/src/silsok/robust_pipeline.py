"""E-022 "견고한 후보 파이프라인"을 그대로 적합·적용하는 도구. 후보는 configs/robust_pipeline_candidates.toml 에 고정돼 있다.

    from silsok import features as ft, robust_pipeline as rp
    cand = rp.load_candidates()[0]                              # dict: name, feature, model, ...
    src_fabric = ft.source_from_data(Data(target))              # white='per_batch', region='all18'로 만든 Data
    src_new    = ft.source_from_frame(frame)                    # v2의 의류·재측정 행(raw_/refl_/calibration_batch_no 컬럼)
    pipe = rp.RobustPipeline(cand).fit(src_fabric, y)           # y: 0..K-1 정수. 학습 행을 더하려면 ft.concat_sources(src_fabric, src_adapt)
    proba = pipe.predict_proba(src_new, n_classes)              # (n, K). 학습에 없던 클래스의 확률은 0

모델은 E-020과 같은 고정 설정이다(탐색 없음, 시드 0).
  logreg   StandardScaler → LogisticRegression(C=1, max_iter=3000)
  lda      StandardScaler → LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
  lightgbm silsok.models 의 LightGBM 기본값(n_estimators=300, learning_rate=0.1, num_leaves=31)
  tabicl   silsok.models 의 TabICL 기본값(공개 가중치, BSD-3)
스케일러와 MSC 기준 스펙트럼은 fit에 넘긴 행으로만 적합한다.
"""
from __future__ import annotations

import tomllib
import warnings

import numpy as np

from . import config
from . import features as ft

CANDIDATES_FILE = config.CONFIG_DIR / 'robust_pipeline_candidates.toml'
MODEL_KEYS = ('logreg', 'lda', 'lightgbm', 'tabicl')


def make_model(key: str, device: str = 'cpu'):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .models import MODELS
    if key == 'logreg':
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    if key == 'lda':
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))
    if key == 'lightgbm':
        return MODELS['lightgbm'].build(dict(MODELS['lightgbm'].defaults), 0, 'cpu')
    if key == 'tabicl':
        return MODELS['tabicl'].build({}, 0, device)
    raise KeyError(f'알 수 없는 모델: {key} (허용: {MODEL_KEYS})')


def fit_model(key: str, X, y, device: str = 'cpu'):
    model = make_model(key, device)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(np.asarray(X, dtype=np.float32), y)
    return model


def proba(model, X, n_classes: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        p = np.asarray(model.predict_proba(np.asarray(X, dtype=np.float32)), dtype=float)
    out = np.zeros((len(X), n_classes))
    out[:, np.asarray(model.classes_).astype(int)] = p
    return out


def load_candidates(path=None) -> list[dict]:
    with (path or CANDIDATES_FILE).open('rb') as f:
        return tomllib.load(f)['candidates']


class RobustPipeline:
    def __init__(self, candidate: dict, device: str = 'cpu'):
        self.candidate, self.device = candidate, device
        ft.parse_name(candidate['feature'])
        if candidate['model'] not in MODEL_KEYS:
            raise KeyError(candidate['model'])

    def fit(self, src: ft.Source, y) -> 'RobustPipeline':
        self.builder_ = ft.FeatureBuilder(self.candidate['feature']).fit(src)
        self.model_ = fit_model(self.candidate['model'], self.builder_.transform(src), np.asarray(y), self.device)
        return self

    def predict_proba(self, src: ft.Source, n_classes: int) -> np.ndarray:
        return proba(self.model_, self.builder_.transform(src), n_classes)
