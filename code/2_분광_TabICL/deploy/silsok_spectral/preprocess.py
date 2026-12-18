"""입력 → 반사율 → 모델 특징. 모든 연산은 시료(행)별이고 학습 통계를 쓰지 않는다(공통 White 기준값만 고정 상수다).

  배치별 White 반사율  refl_batch  = (Raw − Dark) / (White − Dark) × 100
  공통 White 반사율    refl_common = refl_batch × (White − Dark) / common_wmd      (= (Raw − Dark) / common_wmd × 100)
  common_wmd = 학습 데이터 1~4차 Calibration의 (White − Dark) 평균. reference/common_white_reference.csv

특징(Feature Schema)
  refl_batch|identity         배치별 White 반사율 18열 그대로
  refl_common|identity        공통 White 반사율 18열 그대로
  refl_common|chip_norm_log   공통 White 반사율의 ln 값에서 칩별(6채널) 평균 ln 값을 뺀 18열. 칩 단위 배율에 무관
  refl_batch|diff             배치별 White 반사율의 이웃 채널 차 17열(파장 오름차순에서 x[i+1] − x[i])
"""
from __future__ import annotations

import numpy as np

from .constants import CHIP_ORDER, CHIPS, FLOOR, WAVELENGTHS

BASES = ('refl_batch', 'refl_common')
TRANSFORMS = ('identity', 'chip_norm_log', 'diff')
_CHIP_COLS = [np.array([i for i, w in enumerate(WAVELENGTHS) if w in CHIPS[c]]) for c in CHIP_ORDER]


def reflectance_batch_from_raw(raw: np.ndarray, dark: np.ndarray, white: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw 카운트 → (배치별 White 반사율 %, White − Dark). dark·white는 (18,) 또는 (n, 18)."""
    wmd = np.broadcast_to(white - dark, raw.shape).astype(float)
    return (raw - dark) / wmd * 100.0, wmd


def to_common(refl_batch: np.ndarray, wmd: np.ndarray, common_wmd: np.ndarray) -> np.ndarray:
    return refl_batch * wmd / common_wmd


def to_batch(refl_common: np.ndarray, wmd: np.ndarray, common_wmd: np.ndarray) -> np.ndarray:
    return refl_common * common_wmd / wmd


def transform(X: np.ndarray, name: str) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if name == 'identity':
        return X
    if name == 'diff':
        return np.diff(X, axis=1)
    if name == 'chip_norm_log':
        L = np.log(np.clip(X, FLOOR, None))
        out = np.empty_like(L)
        for ix in _CHIP_COLS:
            out[:, ix] = L[:, ix] - L[:, ix].mean(axis=1, keepdims=True)
        return out
    raise KeyError(f'알 수 없는 변환: {name}')


def feature_names(base: str, name: str) -> list[str]:
    if name == 'diff':
        return [f'{base}|diff_{a}_{b}' for a, b in zip(WAVELENGTHS[:-1], WAVELENGTHS[1:])]
    return [f'{base}|{name}_{w}' for w in WAVELENGTHS]


def parse_feature(feature: str) -> tuple[str, str]:
    base, _, name = feature.partition('|')
    if base not in BASES or name not in TRANSFORMS:
        raise KeyError(f'배포 패키지가 지원하지 않는 특징: {feature}')
    return base, name
