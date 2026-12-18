"""분광 전처리 7종과 (신호 기준, 전처리) 조합.

상태를 갖는 전처리(standard, minmax, msc)는 fit에서만 통계를 계산한다. 실행기는 학습 행으로만 fit을 부른다.
snv, l2, absorbance는 시료별 연산이라 상태가 없다.
absorbance(log10(1/R))는 상대 반사율에만 적용한다(D-024). Raw/Calibrated 카운트에는 흡광도의 물리적 의미가 없다.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, Normalizer, StandardScaler

PREPROCESSORS = ('original', 'standard', 'snv', 'l2', 'msc', 'minmax', 'absorbance')
BASES = ('raw', 'cal', 'refl')


class SNV(BaseEstimator, TransformerMixin):
    """Standard Normal Variate: 시료(행)마다 평균 0, 표준편차 1."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        sd = X.std(axis=1, ddof=1, keepdims=True)
        return (X - X.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


class MSC(BaseEstimator, TransformerMixin):
    """Multiplicative Scatter Correction. 기준 스펙트럼은 fit에 들어온 행(학습 행)의 평균이다."""

    def fit(self, X, y=None):
        self.reference_ = np.asarray(X, dtype=float).mean(axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        ref = self.reference_
        rc = ref - ref.mean()
        slope = ((X - X.mean(axis=1, keepdims=True)) @ rc) / (rc @ rc)
        intercept = X.mean(axis=1) - slope * ref.mean()
        slope = np.where(np.abs(slope) > 1e-12, slope, 1.0)
        return (X - intercept[:, None]) / slope[:, None]


class PseudoAbsorbance(BaseEstimator, TransformerMixin):
    """A = log10(1/R), R = 상대 반사율(%)/100. R이 0 이하가 되지 않게 아주 작은 값으로 자른다."""

    def __init__(self, floor_percent: float = 0.01):
        self.floor_percent = floor_percent

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return -np.log10(np.clip(np.asarray(X, dtype=float), self.floor_percent, None) / 100.0)


def make_preprocessor(name: str):
    if name == 'original':
        return FunctionTransformer(validate=False)
    if name == 'standard':
        return StandardScaler()
    if name == 'minmax':
        return MinMaxScaler()
    if name == 'snv':
        return SNV()
    if name == 'l2':
        return Normalizer(norm='l2')
    if name == 'msc':
        return MSC()
    if name == 'absorbance':
        return PseudoAbsorbance()
    raise KeyError(f'알 수 없는 전처리: {name}')


def is_valid_signal(basis: str, prep: str) -> bool:
    return basis in BASES and prep in PREPROCESSORS and (prep != 'absorbance' or basis == 'refl')


# 전체 유효 조합 19개
ALL_SIGNALS = tuple((b, p) for p in PREPROCESSORS for b in BASES if is_valid_signal(b, p))

# cal은 raw의 채널별 상수배다. 채널별 스케일에 무관한 조합에서는 결과가 같으므로 탐색에서 하나만 쓴다.
# (1) 채널별 표준화·정규화 뒤에는 raw와 cal이 같다.
SIGNALS_SCALED = tuple(s for s in ALL_SIGNALS if not (s[0] == 'cal' and s[1] in ('standard', 'minmax')))
# (2) 트리 모델·내부 표준화 모델은 채널별 단조 변환에 무관하다: original=standard=minmax(=absorbance), raw=cal.
SIGNALS_INVARIANT = tuple([('raw', 'original'), ('refl', 'original')]
                          + [(b, p) for p in ('snv', 'l2', 'msc') for b in BASES])
# (3) 내부에서 표준화하지만 단조 변환에는 민감한 신경망 계열: absorbance를 추가로 본다.
SIGNALS_INTERNAL_SCALING = SIGNALS_INVARIANT + (('refl', 'absorbance'),)
# (4) 학습 비용이 큰 모델용으로 미리 정한 축소 집합(데이터를 보기 전에 고정).
SIGNALS_REDUCED = (('raw', 'original'), ('refl', 'original'), ('raw', 'snv'), ('refl', 'snv'),
                   ('raw', 'l2'), ('refl', 'l2'), ('refl', 'msc'), ('refl', 'absorbance'))
# (5) 학습 시간이 가장 긴 모델(RealMLP)용 최소 집합(데이터를 보기 전에 고정).
SIGNALS_MINIMAL = (('raw', 'original'), ('refl', 'original'), ('raw', 'snv'), ('refl', 'snv'))


def signal_name(signal) -> str:
    return f'{signal[0]}|{signal[1]}'


def parse_signal(name: str):
    basis, prep = name.split('|')
    if not is_valid_signal(basis, prep):
        raise KeyError(f'유효하지 않은 조합: {name}')
    return basis, prep
