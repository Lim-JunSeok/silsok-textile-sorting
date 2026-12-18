"""Phase 2 물리 기반 분광 증강(E-028)과 평가용 섭동.

모든 증강은 한 측정 행의 (Raw, 반사율)에 채널별 양의 배율을 거는 것으로 표현한다. White 기준값(wmd)은 바꾸지 않는다.
즉 "센서·조명·놓임새의 응답이 그 배율만큼 달라졌는데 White는 다시 재지 않았다"는 상황의 모사다.

합성 행은 원본 행의 라벨과 MASTER(그룹)를 그대로 물려받는다. 새 MASTER_ID를 만들지 않으며 독립 시료 수에 넣지 않는다.
증강에 쓰는 통계는 호출한 쪽이 넘긴 학습 행의 것뿐이다(반복 측정 상대 표준편차, 학습 행에 있는 배치의 White).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .features import CHIPS, Source, W

KINDS = ('none', 'brightness', 'chip_gain', 'channel_gain', 'repeat_noise', 'white_diff', 'composite')
LETTER = dict(zip(KINDS, 'ABCDEFG'))
_CHIP_COLS = [np.array([W.index(w) for w in config.SENSOR_DEVICE[c]]) for c in CHIPS]
GAIN_MIN = 0.5


@dataclass(frozen=True)
class AugConfig:
    kind: str = 'none'
    strength: float = 0.0     # B·C·D·G: 로그 배율 표준편차. E: 반복 상대 표준편차에 곱하는 배수. F: 쓰지 않음(0)
    ratio: int = 0            # 원본 대비 합성 행 배수

    def __post_init__(self):
        if self.kind not in KINDS:
            raise KeyError(f'알 수 없는 증강: {self.kind}')
        if (self.kind == 'none') != (self.ratio == 0):
            raise ValueError('증강 없음은 ratio=0, 그 밖은 ratio>=1 이어야 한다')

    @property
    def name(self) -> str:
        return 'none' if self.kind == 'none' else f'{self.kind}_s{self.strength:g}_x{self.ratio}'


def grid(p0_1: dict) -> list[AugConfig]:
    """설정 파일의 [p0_1]에서 증강 격자를 만든다. 순서 = 동점일 때의 우선순위(증강 없음, 작은 배수, 작은 강도)."""
    out = [AugConfig()]
    for kind in p0_1['kinds']:
        if kind == 'none':
            continue
        strengths = {'repeat_noise': p0_1['repeat_scales'], 'white_diff': [0.0]}.get(kind, p0_1['strengths'])
        out += [AugConfig(kind, float(s), int(r)) for r in p0_1['ratios'] for s in strengths]
    return out


# ----------------------------------------------------------------------------- 배율 생성기 (n, 18)

def gain_brightness(n: int, sd: float, rng) -> np.ndarray:
    return np.repeat(np.exp(rng.normal(0.0, sd, size=(n, 1))), len(W), axis=1)


def gain_chip(n: int, sd: float, rng) -> np.ndarray:
    g = np.ones((n, len(W)))
    for cols in _CHIP_COLS:
        g[:, cols] = np.exp(rng.normal(0.0, sd, size=(n, 1)))
    return g


def gain_channel(n: int, sd: float, rng) -> np.ndarray:
    return np.exp(rng.normal(0.0, sd, size=(n, len(W))))


def gain_repeat(rel_sd: np.ndarray, scale: float, rng) -> np.ndarray:
    """rel_sd: 각 행 자신의 반복 측정 상대 표준편차 (n, 18)."""
    return np.clip(1.0 + rng.normal(size=rel_sd.shape) * rel_sd * scale, GAIN_MIN, None)


def gain_white(batch: np.ndarray, wmd_by_batch: dict, rng, max_u: float = 1.0) -> np.ndarray:
    """각 행에 (W_b' / W_b)^u 를 건다. b = 그 행의 배치, b' = wmd_by_batch에 있는 다른 배치, u ~ U(0, max_u).
    wmd_by_batch에는 학습 행에 실제로 있는 배치만 넣는다. 다른 배치가 없으면 배율 1."""
    batch = np.asarray(batch)
    g = np.ones((len(batch), len(W)))
    keys = sorted(wmd_by_batch)
    for i, b in enumerate(batch):
        others = [k for k in keys if k != b]
        if not others or b not in wmd_by_batch:
            continue
        o = others[rng.integers(len(others))]
        g[i] = (np.asarray(wmd_by_batch[o], dtype=float) / np.asarray(wmd_by_batch[b], dtype=float)) ** rng.uniform(0.0, max_u)
    return g


def apply_gain(src: Source, gain: np.ndarray) -> Source:
    return Source(src.raw * gain, src.refl * gain, src.wmd.copy(), None if src.cal is None else src.cal * gain)


def draw_gain(cfg: AugConfig, n: int, rng, rel_sd=None, batch=None, wmd_by_batch=None) -> np.ndarray:
    k, s = cfg.kind, cfg.strength
    if k == 'brightness':
        return gain_brightness(n, s, rng)
    if k == 'chip_gain':
        return gain_chip(n, s, rng)
    if k == 'channel_gain':
        return gain_channel(n, s, rng)
    if k == 'repeat_noise':
        return gain_repeat(rel_sd, s, rng)
    if k == 'white_diff':
        return gain_white(batch, wmd_by_batch, rng)
    if k == 'composite':
        g = gain_brightness(n, s, rng) * gain_chip(n, s, rng) * gain_channel(n, s / 2, rng) * gain_repeat(rel_sd, 1.0, rng)
        gw = gain_white(batch, wmd_by_batch, rng)
        use = rng.random(n) < 0.5
        g[use] *= gw[use]
        return g
    raise KeyError(k)


def augment(src: Source, cfg: AugConfig, rng, rel_sd=None, batch=None, wmd_by_batch=None) -> tuple[Source, np.ndarray]:
    """(원본 + 합성) Source와, 각 행이 가리키는 원본 행 번호(origin)를 돌려준다. 앞의 len(src)행이 원본이다.
    라벨·그룹·가중치는 호출한 쪽이 y[origin] 처럼 물려준다."""
    n = len(src)
    origin = np.arange(n)
    if cfg.kind == 'none':
        return src, origin
    parts, origins = [src], [origin]
    for _ in range(cfg.ratio):
        parts.append(apply_gain(src, draw_gain(cfg, n, rng, rel_sd, batch, wmd_by_batch)))
        origins.append(origin)
    cal = None if src.cal is None else np.vstack([p.cal for p in parts])
    return Source(np.vstack([p.raw for p in parts]), np.vstack([p.refl for p in parts]), np.vstack([p.wmd for p in parts]), cal), \
        np.concatenate(origins)


# ----------------------------------------------------------------------------- 평가용 섭동

def white_other(src: Source, batch: np.ndarray, wmd_all: dict, rng) -> Source:
    """평가 행을 자기 배치가 아닌 임의 배치의 White로 나눈 것처럼 바꾼다(Raw − Dark는 그대로, 반사율과 wmd가 바뀐다)."""
    keys = sorted(wmd_all)
    new = src.wmd.copy()
    for i, b in enumerate(np.asarray(batch)):
        others = [k for k in keys if k != b]
        new[i] = wmd_all[others[rng.integers(len(others))]]
    return Source(src.raw, src.refl * src.wmd / new, new, src.cal)


def stress_suite(src: Source, batch: np.ndarray, wmd_all: dict, suite: dict, rng) -> list[tuple[str, Source]]:
    """설정의 [stress.*]에 따라 (이름, 섭동된 Source) 목록을 만든다."""
    out, n = [], len(src)
    for name, spec in suite.items():
        for d in range(int(spec.get('draws', 1))):
            if name == 'white_other':
                s = white_other(src, batch, wmd_all, rng)
            elif name == 'chip_gain':
                s = apply_gain(src, gain_chip(n, spec['sd'], rng))
            elif name == 'channel_gain':
                s = apply_gain(src, gain_channel(n, spec['sd'], rng))
            elif name == 'brightness':
                s = apply_gain(src, gain_brightness(n, spec['sd'], rng))
            else:
                raise KeyError(f'알 수 없는 섭동: {name}')
            out.append((f'{name}#{d}', s))
    return out
