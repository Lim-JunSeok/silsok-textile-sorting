"""분광 표현(특징) 생성기: 기준 신호 5종 × 변환 × 채널 부분집합. E-020~E-022에서 쓴다.

이름 문법: ``"<기준 신호>|<변환>[@<채널 부분집합>]"``  예) ``refl_common|chip_norm_log``, ``refl_batch|l2@nir6``

AS7265x는 18개의 **이산 채널**이고 파장 간격이 고르지 않다(25~50 nm). 채널마다 대역폭(FWHM 약 20 nm)이 있고 세 칩이
서로 다른 창으로 시료를 본다. 그래서 연속 고해상도 분광기용 전처리(Savitzky-Golay 평활·미분, 보간 뒤 미분 등)는 넣지 않았다.
여기의 차분·기울기는 "이웃한 두 실측 채널의 차이"일 뿐이고 연속 스펙트럼의 도함수가 아니다. 보간은 쓰지 않는다.

기준 신호 (모두 18채널, 양수)
  raw          계측 Raw 카운트. 광원·센서·시료 높이의 변동이 그대로 들어 있다.
  raw_dark     Dark 보정 Raw = Raw − Dark. 저장된 반사율에서 되돌려 계산한다: refl × (White − Dark)_자기 배치 / 100.
  refl_batch   배치별 White 반사율 = (Raw − Dark) / (White − Dark)_자기 배치 × 100. 배치마다 다른 White 측정값이 들어간다.
  refl_common  공통 White 반사율 = (Raw − Dark) / 평균(White − Dark)_1~4차 × 100 (D-035, D-039).
  cal          계측기의 Sensor Calibrated 값(Raw의 채널별 상수배). 비교용으로만 둔다.

  * refl_common은 raw_dark의 **채널별 상수배**다(상수 = 100 / 평균 White). 따라서 채널별 스케일에 무관한 조합
    (트리 모델, 채널별 표준화 뒤의 모델, 로그 영역의 차이·비율 특징 + 이동 불변 모델)에서는 두 신호의 결과가 같다.
    채널 사이를 섞는 선형 영역 연산(SNV, L1/L2, MSC, 선형 칩 정규화)에서만 달라진다.
  * 공통 White 기준값은 1~4차 Calibration의 White−Dark 평균이다. 시료의 분광 값·정답·Fold와 무관한 계측 상수 4벌의 평균이라
    학습/검증 Fold에 따라 달라지지 않는다. 5차(의류·재측정) White는 평균에 들어가지 않는다(시험 대상 배치의 정보를 쓰지 않는다).
    다만 "어느 배치가 존재하는가"에는 의존한다. 배치가 늘면 기준을 고정해 두어야 한다(새 배치마다 평균을 다시 내면 입력 정의가 바뀐다).

0·음수·포화 처리
  * 이 데이터(원단 1,678 + 의류 70 + 재측정 10)의 Raw·반사율은 모두 양수다(Raw 최소 18, 반사율 최소 1.07%). 포화율은 전 채널 0%다.
  * 그래도 로그·비율 계열은 입력을 `FLOOR`(절대값 1e-3) 아래로 내려가지 않게 자른 뒤 계산한다.
    잘린 값이 있으면 그 채널의 로그 비율은 물리적 의미가 없으므로 `n_clipped_`에 건수를 남긴다. 0으로 채우거나 지우지 않는다.
  * 포화 프레임은 이 모듈에서 걸러 내지 않는다(데이터셋 구축 단계의 QC가 맡는다). 포화된 채널이 있으면 비율 특징이 왜곡된다.

상태를 갖는 변환은 MSC(기준 스펙트럼 = 학습 행 평균) 하나뿐이다. 나머지는 시료별 연산이라 학습/평가 구분이 필요 없다.
표준화가 필요한 모델(로지스틱 회귀, LDA)은 이 모듈 밖에서 학습 행으로 StandardScaler를 적합한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from . import preprocessing as pp

W = tuple(config.WAVELENGTHS)
CHIP_OF = {w: chip for chip, ws in config.SENSOR_DEVICE.items() for w in ws}
CHIPS = tuple(config.SENSOR_DEVICE)                      # AS72651, AS72652, AS72653
VIS_NIR_BOUNDARY = (705, 730)                            # VIS 마지막 채널 705 nm | NIR 첫 채널 730 nm
FLOOR = 1e-3

BASES = ('raw', 'raw_dark', 'refl_batch', 'refl_common', 'cal')

# 채널 부분집합(E-021). 칩 이름은 config.SENSOR_DEVICE(제조사 자료 기준의 일반 지식, D-042).
SUBSETS: dict[str, tuple[int, ...]] = {
    'all18': W,
    'vis12': tuple(config.VIS_WAVELENGTHS),              # 410~705 nm
    'nir6': tuple(config.NIR_WAVELENGTHS),               # 730~940 nm
    **{f'chip_{c}': tuple(sorted(ws)) for c, ws in config.SENSOR_DEVICE.items()},
    **{f'chips_{a}+{b}': tuple(sorted(config.SENSOR_DEVICE[a] + config.SENSOR_DEVICE[b]))
       for i, a in enumerate(CHIPS) for b in CHIPS[i + 1:]},
}


def subset_name(wavelengths) -> str:
    """임의의 파장 목록을 이름으로 만든다(예: w860+900+940). SUBSETS에 없는 조합(Fold 안에서 고른 파장)에 쓴다."""
    return 'w' + '+'.join(str(int(w)) for w in sorted(wavelengths))


def subset_wavelengths(name: str) -> tuple[int, ...]:
    if name in SUBSETS:
        return SUBSETS[name]
    if name.startswith('w'):
        ws = tuple(int(v) for v in name[1:].split('+'))
        if set(ws) <= set(W) and len(set(ws)) == len(ws):
            return tuple(sorted(ws))
    raise KeyError(f'알 수 없는 채널 부분집합: {name}')


# ----------------------------------------------------------------------------- 입력 묶음

@dataclass
class Source:
    """한 묶음의 측정 행. raw·refl·cal은 (n, 18), wmd는 각 행이 속한 배치의 White − Dark (n, 18)."""
    raw: np.ndarray
    refl: np.ndarray          # 배치별 White 반사율(%)
    wmd: np.ndarray
    cal: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.raw)

    def take(self, rows) -> 'Source':
        return Source(self.raw[rows], self.refl[rows], self.wmd[rows], None if self.cal is None else self.cal[rows])


def common_wmd() -> np.ndarray:
    """공통 White 기준값: 1~4차 배치 White − Dark의 평균(18,). 5차는 넣지 않는다."""
    from .experiment import white_minus_dark
    return white_minus_dark('v1').loc[[1, 2, 3, 4]].to_numpy().mean(axis=0)


def source_from_data(data) -> Source:
    """기존 원단 학습 풀(`experiment.Data`, white='per_batch', region='all18')에서 만든다."""
    from .experiment import white_minus_dark
    if data.white != 'per_batch' or data.region != 'all18':
        raise ValueError("Source는 Data(white='per_batch', region='all18')에서만 만든다(반사율을 두 번 고치지 않기 위해)")
    wmd = white_minus_dark(data.version)
    return Source(data.X['raw'], data.X['refl'], wmd.loc[data.batch].to_numpy(), data.X['cal'])


def source_from_frame(frame) -> Source:
    """새 배치(v2: 의류, 재측정)의 행에서 만든다. 배치 번호로 그 배치의 White − Dark를 붙인다."""
    from .external import white_minus_dark_v2
    wmd = white_minus_dark_v2()
    cols = lambda b: frame[config.feature_columns(b)].to_numpy(dtype=float)  # noqa: E731
    return Source(cols('raw'), cols('refl'), wmd.loc[frame['calibration_batch_no'].to_numpy().astype(int)].to_numpy(), cols('cal'))


def concat_sources(*sources: Source) -> Source:
    cal = None if any(s.cal is None for s in sources) else np.vstack([s.cal for s in sources])
    return Source(np.vstack([s.raw for s in sources]), np.vstack([s.refl for s in sources]), np.vstack([s.wmd for s in sources]), cal)


def base_signal(src: Source, base: str) -> np.ndarray:
    if base == 'raw':
        return np.asarray(src.raw, dtype=float)
    if base == 'cal':
        if src.cal is None:
            raise ValueError('이 Source에는 cal 값이 없다')
        return np.asarray(src.cal, dtype=float)
    if base == 'refl_batch':
        return np.asarray(src.refl, dtype=float)
    if base == 'raw_dark':
        return src.refl * src.wmd / 100.0
    if base == 'refl_common':
        return src.refl * src.wmd / common_wmd()
    raise KeyError(f'알 수 없는 기준 신호: {base} (허용: {BASES})')


# ----------------------------------------------------------------------------- 변환

def _log(X: np.ndarray) -> np.ndarray:
    return np.log(np.clip(X, FLOOR, None))


def _chip_index(wavelengths) -> list[np.ndarray]:
    """부분집합 안에서 칩별 열 번호. 채널이 하나도 없는 칩은 빠진다."""
    return [np.array([i for i, w in enumerate(wavelengths) if CHIP_OF[w] == c]) for c in CHIPS
            if any(CHIP_OF[w] == c for w in wavelengths)]


def _region_index(wavelengths) -> dict[str, np.ndarray]:
    """기울기 계산용 세 구간: 짧은 가시광(410~535, 칩 AS72653과 같다), 긴 가시광(560~705), 근적외(730~940)."""
    ws = np.asarray(wavelengths)
    return {'vis_short': np.flatnonzero(ws <= 535), 'vis_long': np.flatnonzero((ws >= 560) & (ws <= 705)), 'nir': np.flatnonzero(ws >= 730)}


TRANSFORM_INFO: dict[str, dict] = {
    'identity': {'n': 'k', 'meaning': '기준 신호 그대로. 밝기(전체 배율)와 형태가 함께 들어 있다.',
                 'assumes': '채널 값의 절대 크기가 측정 간에 비교 가능하다(높이·놓임새·광원이 같다).', 'invariant_to': '없음'},
    'log': {'n': 'k', 'meaning': 'ln(x). 곱셈 변동(배율, 채널별 이득)을 덧셈으로 바꾼다.',
            'assumes': '변동이 곱셈형이다. 값이 양수다.', 'invariant_to': '없음(채널별 이득은 채널별 상수 이동이 된다)'},
    'absorbance': {'n': 'k', 'meaning': '겉보기 흡광도 −log10(R/100). 확산 반사에서는 Beer-Lambert가 그대로 성립하지 않는다(겉보기 값).',
                   'assumes': 'R이 반사율이다(Raw에는 쓰지 않는다, D-024).', 'invariant_to': 'log와 부호·상수만 다르다'},
    'snv': {'n': 'k', 'meaning': '시료별 평균 0·표준편차 1. 덧셈 오프셋과 전체 배율을 지운다.',
            'assumes': '산란 효과가 파장에 무관한 오프셋+배율이다. 18채널에서는 색 자체가 평균·표준편차를 바꾼다.', 'invariant_to': '전체 배율, 공통 오프셋'},
    'msc': {'n': 'k', 'meaning': '학습 행 평균 스펙트럼에 대한 회귀로 오프셋·배율을 지운다(상태 있음).',
            'assumes': '모든 시료가 평균 스펙트럼의 선형 변형이다. 색이 다양한 원단에서는 잘 맞지 않는다.', 'invariant_to': '전체 배율, 공통 오프셋'},
    'l1': {'n': 'k', 'meaning': '채널 합으로 나눔(= 채널 평균으로 나눔과 상수배 차이). 밝기 제거.',
           'assumes': '밝기(높이·알베도)가 모든 채널에 같은 배율로 작용한다.', 'invariant_to': '전체 배율'},
    'l2': {'n': 'k', 'meaning': '벡터 길이로 나눔(Vector Normalization). 밝기 제거. Spectral Angle과 같은 기하.',
           'assumes': 'l1과 같다. 값이 큰 채널이 길이를 지배한다(Raw에서는 610 nm).', 'invariant_to': '전체 배율'},
    'clr': {'n': 'k', 'meaning': 'ln(x) − 평균 ln(x). 로그 영역의 밝기 제거(중심 로그비).',
            'assumes': '밝기가 전체 배율이다.', 'invariant_to': '전체 배율'},
    'diff': {'n': 'k−1', 'meaning': '이웃 채널 차 x[i+1] − x[i]. 공통 오프셋 제거. 간격이 고르지 않아 도함수가 아니다.',
             'assumes': '이웃 채널이 같은 조건으로 측정됐다(다른 칩이면 성립하지 않을 수 있다).', 'invariant_to': '공통 오프셋'},
    'slope_norm': {'n': 'k−1', 'meaning': '평균으로 나눈 뒤 이웃 채널 차를 파장 간격으로 나눈 값(1/nm). 밝기에 무관한 국소 기울기.',
                   'assumes': 'diff와 같다 + 밝기가 전체 배율이다.', 'invariant_to': '전체 배율'},
    'adj_logratio': {'n': 'k−1', 'meaning': 'ln(x[i+1]/x[i]). 이웃 채널 비율. 밝기에 무관.',
                     'assumes': '두 채널에 같은 배율이 걸린다. 칩 경계를 넘는 비율은 칩 이득 차이를 그대로 담는다.', 'invariant_to': '전체 배율'},
    'pair_logratio': {'n': 'k(k−1)/2', 'meaning': '모든 채널 쌍의 ln 비율(18채널이면 153개). 정보는 clr과 같고(차원 17) 표현만 늘린 것이다.',
                      'assumes': 'adj_logratio와 같다. 새 독립 정보는 없다.', 'invariant_to': '전체 배율'},
    'region_slope': {'n': '5', 'meaning': '세 구간(410~535, 560~705, 730~940)의 ln(x) 대 파장 최소제곱 기울기 3개 + 구간 평균 로그 수준의 차 2개.',
                     'assumes': '구간 안에서 스펙트럼이 매끄럽다. 매우 거친 요약.', 'invariant_to': '전체 배율'},
    'chip_norm': {'n': 'k', 'meaning': '칩마다 6채널을 그 칩의 평균으로 나눔. 칩 단위 이득(놓임새·높이에 따라 칩별로 달라지는 배율, E-009)을 지운다.',
                  'assumes': '놓임새의 효과가 칩 안에서는 같은 배율이다. 칩 사이의 수준 차(가시광 대 근적외 수준 등)도 함께 버린다.', 'invariant_to': '칩별 배율(전체 배율 포함)'},
    'chip_norm_log': {'n': 'k', 'meaning': '칩마다 ln(x) − 그 칩의 평균 ln(x). chip_norm의 로그 영역판.',
                      'assumes': 'chip_norm과 같다.', 'invariant_to': '칩별 배율(전체 배율 포함)'},
    'chip_ratio': {'n': '칩 쌍 수(3)', 'meaning': '칩 평균 로그 수준의 차(칩 간 상대 특징). 칩 정규화가 버린 정보다.',
                   'assumes': '칩 사이 수준 차가 소재 정보다. 놓임새가 바뀌면 이 값이 가장 먼저 흔들린다.', 'invariant_to': '전체 배율'},
    'chip_norm_log+chip_ratio': {'n': 'k+3', 'meaning': '칩 안 형태 + 칩 간 수준 차. 합치면 clr과 같은 정보(차원 17)이고 두 성분을 나눠 담은 것이다.',
                                 'assumes': '두 성분을 모델이 따로 가중할 수 있다.', 'invariant_to': '전체 배율'},
    'brightness': {'n': '1~2', 'meaning': '구간 평균만(가시광 평균, 근적외 평균). 색·형태 정보를 버린 밝기 기준선.',
                   'assumes': '-', 'invariant_to': '-'},
}
TRANSFORMS = tuple(TRANSFORM_INFO)
# 밝기(전체 배율)에 무관한 변환
BRIGHTNESS_FREE = ('snv', 'msc', 'l1', 'l2', 'clr', 'slope_norm', 'adj_logratio', 'pair_logratio', 'region_slope',
                   'chip_norm', 'chip_norm_log', 'chip_ratio', 'chip_norm_log+chip_ratio')
CHIP_GAIN_FREE = ('chip_norm', 'chip_norm_log')


class SpectralTransform:
    """선택된 채널(wavelengths, 오름차순)에 대한 변환. fit은 MSC에서만 학습 행 통계를 쓴다."""

    def __init__(self, name: str, wavelengths=W):
        if name not in TRANSFORMS:
            raise KeyError(f'알 수 없는 변환: {name} (허용: {TRANSFORMS})')
        self.name, self.wavelengths = name, tuple(int(w) for w in wavelengths)
        if list(self.wavelengths) != sorted(self.wavelengths):
            raise ValueError('wavelengths는 오름차순이어야 한다')
        self.n_clipped_ = 0
        self._msc = pp.MSC() if name == 'msc' else None

    stateful = property(lambda self: self.name == 'msc')

    def fit(self, X, y=None):
        if self._msc is not None:
            self._msc.fit(np.asarray(X, dtype=float))
        return self

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.shape[1] != len(self.wavelengths):
            raise ValueError(f'열 수 {X.shape[1]} != 채널 수 {len(self.wavelengths)}')
        name, ws = self.name, np.asarray(self.wavelengths, dtype=float)
        self.n_clipped_ += int((X < FLOOR).sum())
        if name == 'identity':
            return X
        if name == 'log':
            return _log(X)
        if name == 'absorbance':
            return -np.log10(np.clip(X, FLOOR, None) / 100.0)
        if name == 'snv':
            return pp.SNV().transform(X)
        if name == 'msc':
            return self._msc.transform(X)
        if name == 'l1':
            return X / np.abs(X).sum(axis=1, keepdims=True)
        if name == 'l2':
            return X / np.sqrt((X ** 2).sum(axis=1, keepdims=True))
        if name == 'clr':
            L = _log(X)
            return L - L.mean(axis=1, keepdims=True)
        if name == 'diff':
            return np.diff(X, axis=1)
        if name == 'slope_norm':
            return np.diff(X / X.mean(axis=1, keepdims=True), axis=1) / np.diff(ws)[None, :]
        if name == 'adj_logratio':
            return np.diff(_log(X), axis=1)
        if name == 'pair_logratio':
            L = _log(X)
            i, j = np.triu_indices(X.shape[1], k=1)
            return L[:, j] - L[:, i]
        if name == 'region_slope':
            L, regions = _log(X), _region_index(self.wavelengths)
            if any(len(ix) < 2 for ix in regions.values()):
                raise ValueError('region_slope는 세 구간에 채널이 2개 이상씩 있어야 한다(all18 전용)')
            slopes, levels = [], []
            for ix in regions.values():
                lam = (ws[ix] - ws[ix].mean()) / 100.0                      # 100 nm당 기울기
                slopes.append((L[:, ix] - L[:, ix].mean(axis=1, keepdims=True)) @ lam / (lam @ lam))
                levels.append(L[:, ix].mean(axis=1))
            return np.column_stack(slopes + [levels[1] - levels[0], levels[2] - levels[1]])
        if name in ('chip_norm', 'chip_norm_log', 'chip_ratio', 'chip_norm_log+chip_ratio'):
            chips = _chip_index(self.wavelengths)
            L = _log(X)
            if name == 'chip_norm':
                out = np.empty_like(X)
                for ix in chips:
                    out[:, ix] = X[:, ix] / X[:, ix].mean(axis=1, keepdims=True)
                return out
            within = np.empty_like(L)
            for ix in chips:
                within[:, ix] = L[:, ix] - L[:, ix].mean(axis=1, keepdims=True)
            if name == 'chip_norm_log':
                return within
            means = [L[:, ix].mean(axis=1) for ix in chips]
            if len(means) < 2:
                raise ValueError('chip_ratio는 칩이 2개 이상 들어 있는 부분집합에서만 정의된다')
            ratio = np.column_stack([means[b] - means[a] for a in range(len(means)) for b in range(a + 1, len(means))])
            return ratio if name == 'chip_ratio' else np.hstack([within, ratio])
        if name == 'brightness':
            vis, nir = ws <= VIS_NIR_BOUNDARY[0], ws >= VIS_NIR_BOUNDARY[1]
            return np.column_stack([X[:, m].mean(axis=1) for m in (vis, nir) if m.any()])
        raise AssertionError(name)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def feature_names(self) -> list[str]:
        ws, name = self.wavelengths, self.name
        if name in ('diff', 'slope_norm', 'adj_logratio'):
            return [f'{name}_{a}_{b}' for a, b in zip(ws[:-1], ws[1:])]
        if name == 'pair_logratio':
            i, j = np.triu_indices(len(ws), k=1)
            return [f'lr_{ws[b]}/{ws[a]}' for a, b in zip(i, j)]
        if name == 'region_slope':
            return ['slope_vis_short', 'slope_vis_long', 'slope_nir', 'level_vis_long-vis_short', 'level_nir-vis_long']
        chips = [c for c in CHIPS if any(CHIP_OF[w] == c for w in ws)]
        ratio = [f'chiplevel_{chips[b]}-{chips[a]}' for a in range(len(chips)) for b in range(a + 1, len(chips))]
        if name == 'chip_ratio':
            return ratio
        if name == 'chip_norm_log+chip_ratio':
            return [f'chip_norm_log_{w}' for w in ws] + ratio
        if name == 'brightness':
            return [n for n, m in (('mean_vis', min(ws) <= 705), ('mean_nir', max(ws) >= 730)) if m]
        return [f'{name}_{w}' for w in ws]


# ----------------------------------------------------------------------------- 이름 → 특징

@dataclass(frozen=True)
class FeatureSpec:
    base: str
    transform: str
    subset: str = 'all18'

    @property
    def name(self) -> str:
        return f'{self.base}|{self.transform}' + ('' if self.subset == 'all18' else f'@{self.subset}')


def parse_name(name: str) -> FeatureSpec:
    body, _, subset = name.partition('@')
    base, _, transform = body.partition('|')
    spec = FeatureSpec(base, transform or 'identity', subset or 'all18')
    if spec.base not in BASES or spec.transform not in TRANSFORMS:
        raise KeyError(f'유효하지 않은 특징 이름: {name}')
    if spec.transform == 'absorbance' and not spec.base.startswith('refl'):
        raise KeyError('absorbance는 반사율에만 쓴다(D-024)')
    subset_wavelengths(spec.subset)
    return spec


class FeatureBuilder:
    """이름으로 지정한 표현을 만든다.

        fb = FeatureBuilder('refl_common|chip_norm_log').fit(src_train)   # src_train: 학습 행만 담은 Source
        X_train, X_new = fb.transform(src_train), fb.transform(src_new)

    fit에 넘긴 행의 통계만 쓴다(MSC). 채널 부분집합은 기준 신호 단계에서 고른 뒤 변환한다(예: nir6의 L2는 NIR 6채널만으로 정규화).
    """

    def __init__(self, name: str):
        self.spec = parse_name(name)
        self.wavelengths = subset_wavelengths(self.spec.subset)
        self._cols = [W.index(w) for w in self.wavelengths]
        self.transformer = SpectralTransform(self.spec.transform, self.wavelengths)

    def _base(self, src: Source) -> np.ndarray:
        return base_signal(src, self.spec.base)[:, self._cols]

    def fit(self, src: Source) -> 'FeatureBuilder':
        self.transformer.fit(self._base(src))
        self.n_fit_rows_ = len(src)
        return self

    def transform(self, src: Source) -> np.ndarray:
        return self.transformer.transform(self._base(src))

    def feature_names(self) -> list[str]:
        return self.transformer.feature_names()


def build_features(name: str, src_train: Source, src_new: Source | None = None):
    """편의 함수. (X_train, X_new)를 돌려준다. src_new가 없으면 X_train만."""
    fb = FeatureBuilder(name).fit(src_train)
    return fb.transform(src_train) if src_new is None else (fb.transform(src_train), fb.transform(src_new))


# ----------------------------------------------------------------------------- 견고성 점검용 섭동(평가 행에만 적용)

def perturb_chip_gain(src: Source, sd: float, rng: np.random.Generator) -> Source:
    """놓임새 변화의 모사: 시료마다 칩별로 exp(N(0, sd))의 배율을 건다. Raw·반사율 모두에 같은 배율이 걸리고 White는 그대로다."""
    gain = np.ones((len(src), len(W)))
    for c in CHIPS:
        g = np.exp(rng.normal(0.0, sd, size=len(src)))
        for w in config.SENSOR_DEVICE[c]:
            gain[:, W.index(w)] = g
    return Source(src.raw * gain, src.refl * gain, src.wmd, None if src.cal is None else src.cal * gain)


def swap_white(src: Source, wmd_other: np.ndarray) -> Source:
    """평가 시료를 다른 배치의 White로 나눈 것처럼 바꾼다(E-006 D2). Raw − Dark는 그대로다."""
    wmd_other = np.broadcast_to(np.asarray(wmd_other, dtype=float), src.wmd.shape)
    return Source(src.raw, src.refl * src.wmd / wmd_other, wmd_other.copy(), src.cal)
