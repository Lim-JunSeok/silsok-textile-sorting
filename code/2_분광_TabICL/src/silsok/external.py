"""새 Calibration 배치(v2의 5차)에서 잰 스펙트럼을 기존 원단 모델에 넣기 위한 공통 도구.

- 재현성 원단 10개와 실제 의류 70개는 학습 행이 아니다. 여기 함수는 평가 입력만 만든다.
- 의류 라벨은 `label_confirmed`가 참인 것만 확정 평가에 쓴다. 가정값 라벨(G1~G10)로 낸 수치는 반드시 잠정으로 표시한다.
- 공통 White 신호는 학습 때와 같은 기준(1~4차 White의 평균)으로 만든다. 5차 White는 평균에 넣지 않는다.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import preprocessing as pp
from .dataset import load_samples
from .dataset_v2 import load_calibration_references, load_reproducibility
from .experiment import Data, white_minus_dark

NESTED_DIRS = {'per_batch': 'nested_v1', 'common': 'nested_v1_commonwhite'}
SCOPE_DEFINITIVE, SCOPE_PROVISIONAL = 'definitive', 'provisional_assumed_labels'


class UnconfirmedLabelError(RuntimeError):
    """확정되지 않은 의류 라벨로 확정 평가를 하려 했을 때."""


def white_minus_dark_v2() -> pd.DataFrame:
    """배치 1~5의 White − Dark. 1~4차 값이 v1 산출물과 같은지 확인하고 돌려준다."""
    refs = load_calibration_references('v2')
    refs = refs[refs['role'] == 'measurement_batch']
    wmd = refs.pivot(index='batch_no', columns='wavelength', values='white_minus_dark')[list(config.WAVELENGTHS)]
    wmd.index = wmd.index.astype(int)
    if not np.allclose(wmd.loc[[1, 2, 3, 4]].to_numpy(), white_minus_dark('v1').loc[[1, 2, 3, 4]].to_numpy(), rtol=0, atol=1e-9):
        raise ValueError('v2의 1~4차 White 기준값이 v1과 다르다')
    return wmd


def new_batch_inputs(frame: pd.DataFrame, white: str, region: str = 'all18') -> dict[str, np.ndarray]:
    """새 배치에서 잰 행(raw_/cal_/refl_ 컬럼)을 모델 입력 dict로 바꾼다. white='common'이면 반사율을 공통 White 기준으로 고친다."""
    X = {b: frame[config.feature_columns(b, region)].to_numpy(dtype=float) for b in pp.BASES}
    if white == 'common':
        wmd = white_minus_dark_v2()[list(config.REGIONS[region])]
        batch = frame['calibration_batch_no'].to_numpy().astype(int)
        X['refl'] = X['refl'] * wmd.loc[batch].to_numpy() / wmd.loc[[1, 2, 3, 4]].to_numpy().mean(axis=0)
    elif white != 'per_batch':
        raise KeyError(f'알 수 없는 white 설정: {white}')
    return X


# 의류 라벨 버전. L1 = 의류 Excel에 적힌 그대로(G1~G10은 가정값). L2 = 2026-12-10 사용자 확인 반영.
# 라벨 덧씌우기는 원본 Excel·v2 파생 데이터를 고치지 않고 configs/garment_labels_<버전>.csv 로만 한다(D-044).
GARMENT_LABEL_VERSIONS = ('L1', 'L2')
DEFAULT_GARMENT_LABEL_VERSION = 'L2'
CONFIRMED_STATUSES = frozenset({'user_provided', 'user_confirmed'})
_PCT_COLUMNS = ('meta_cotton_pct', 'meta_polyester_pct', 'meta_nylon_pct')


def load_garments(label_version: str = DEFAULT_GARMENT_LABEL_VERSION) -> pd.DataFrame:
    """의류 70행. label_version='L1'이면 Excel 그대로, 'L2'이면 사용자 확인 라벨(configs/garment_labels_L2.csv)을 덧씌운다.

    L2에서 G1~G10은 소재만 사용자 확인이고 혼용률은 확인되지 않았다. Excel의 100/0 가정값은 `excel_assumed_*`로 옮기고
    `meta_*_pct`는 결측으로 둔다(임의로 100%라고 기록하지 않는다)."""
    if label_version not in GARMENT_LABEL_VERSIONS:
        raise KeyError(f'알 수 없는 의류 라벨 버전: {label_version}')
    g = load_samples('v2')
    if set(g['data_role']) - {config.ROLE_GARMENT_EXTERNAL}:
        raise ValueError(f"의류 행의 역할이 예상과 다르다: {set(g['data_role'])}")
    g = g.sort_values(['group_id', 'sample_id']).reset_index(drop=True)
    g['label_version'] = label_version
    g['label_source'] = 'garment Excel (as shipped)'
    g['composition_pct_status'] = np.where(g['label_status'] == 'user_provided', 'user_provided', 'assumed')
    if label_version == 'L1':
        return g
    lab = pd.read_csv(config.CONFIG_DIR / f'garment_labels_{label_version}.csv', dtype=str).set_index('group_id')
    if set(lab.index) != set(g['group_id']) or not lab.index.is_unique:
        raise ValueError('의류 라벨 파일의 의류 ID가 데이터와 다르다')
    if not (lab['label_minor5'].map(config.MAJOR3_FROM_MINOR5) == lab['label_major3']).all():
        raise ValueError('의류 라벨 파일의 대분류가 합의된 대응표와 다르다')
    kept = lab['label_status'] == 'user_provided'               # 기존 확정 라벨은 Excel과 같아야 한다
    excel = g.groupby('group_id')[['label_minor5', 'label_status']].first()
    if not (excel.loc[lab.index[kept], 'label_minor5'] == lab.loc[kept, 'label_minor5']).all() \
            or not (excel.loc[lab.index[kept], 'label_status'] == 'user_provided').all():
        raise ValueError('기존 확정 라벨(user_provided)이 Excel과 다르다')
    row = lab.loc[g['group_id']].reset_index(drop=True)
    g['excel_label_minor5'], g['excel_label_status'] = g['label_minor5'], g['label_status']
    for c in ('label_minor5', 'label_major3', 'label_status', 'label_source', 'composition_pct_status'):
        g[c] = row[c].to_numpy()
    g['label_minor5_ko'] = g['label_minor5'].map({v: k for k, v in config.MINOR5_FROM_EXCEL.items()})
    g['label_confirmed'] = g['label_status'].isin(CONFIRMED_STATUSES)
    unknown = (g['composition_pct_status'] != 'user_provided').to_numpy()
    for c in _PCT_COLUMNS:
        g['excel_assumed_' + c[5:]] = g[c]
        g[c] = g[c].astype(float).where(~unknown)
    return g


def evaluation_scope(garments: pd.DataFrame) -> np.ndarray:
    """행마다 확정 평가에 쓸 수 있는지 표시한다."""
    return np.where(garments['label_confirmed'].to_numpy(dtype=bool), SCOPE_DEFINITIVE, SCOPE_PROVISIONAL)


def require_confirmed(garments: pd.DataFrame, what: str) -> None:
    """확정 평가 직전에 부른다. 미확정 라벨이 한 행이라도 있으면 멈춘다."""
    bad = garments.loc[~garments['label_confirmed'].to_numpy(dtype=bool), 'group_id'].unique().tolist()
    if bad:
        raise UnconfirmedLabelError(f'{what}: 소재 라벨이 확정되지 않은 의류가 있다 {sorted(bad)}. '
                                    '확정 전에는 잠정(provisional) 모드로만 돌린다.')


GARMENT_CLASS_ORDER = ('cotton', 'polyester', 'cotton_polyester')


def draw_split(garment_class: dict[str, str], seed: int, per_class: int) -> tuple[list[str], list[str]]:
    """의류 단위 층화 추출. garment_class: {의류 ID: 기록된 소분류}."""
    key = lambda s: (len(s), s)  # noqa: E731
    rng = np.random.default_rng(seed)
    adapt = []
    for c in GARMENT_CLASS_ORDER:
        ids = sorted((g for g, v in garment_class.items() if v == c), key=key)
        adapt += rng.choice(ids, per_class, replace=False).tolist()
    return sorted(adapt, key=key), sorted(set(garment_class) - set(adapt), key=key)


def assign_roles(garments: pd.DataFrame, adapt: list[str], test: list[str]) -> np.ndarray:
    """의류 행에 garment_adapt / garment_test 역할을 준다. 한 벌이 양쪽에 걸치거나 빠지면 멈춘다."""
    gid = garments['group_id'].to_numpy()
    if set(adapt) & set(test) or set(adapt) | set(test) != set(gid):
        raise ValueError('의류 분할이 겹치거나 빠진 의류가 있다')
    role = np.where(np.isin(gid, adapt), config.ROLE_GARMENT_ADAPT, config.ROLE_GARMENT_TEST)
    for g in set(gid):
        assert len(set(role[gid == g])) == 1
    return role


def load_reproducibility_checked() -> pd.DataFrame:
    r = load_reproducibility('v2')
    if set(r['data_role']) != {config.ROLE_REPRODUCIBILITY}:
        raise ValueError('재현성 행의 역할이 예상과 다르다')
    return r


def fold_configs(model_key: str, target: str, white: str, region: str = 'all18') -> dict | None:
    path = config.REPORTS_DIR / NESTED_DIRS[white] / f'{model_key}__{target}__{region}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def stored_predictions(model_key: str, target: str, white: str, region: str = 'all18') -> pd.DataFrame:
    path = config.REPORTS_DIR / NESTED_DIRS[white] / f'{model_key}__{target}__{region}__predictions.csv'
    return pd.read_csv(path, dtype={'sample_id': str, 'group_id': str})


def predict_proba(pre, model, X: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """(예측, 확률, 확률을 모델이 냈는가). 확률을 내지 않는 모델은 예측을 one-hot으로 바꿔 돌려준다."""
    Xt = np.asarray(pre.transform(X), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pred = np.asarray(model.predict(Xt)).astype(int).ravel()
        proba = None
        if hasattr(model, 'predict_proba'):
            try:
                proba = np.asarray(model.predict_proba(Xt), dtype=float)
            except Exception:
                proba = None
    if proba is None or proba.shape != (len(X), n_classes):
        return pred, np.eye(n_classes)[pred], False
    return pred, proba, True


def fabric_data(target: str, white: str) -> Data:
    """기존 원단 학습 풀(v1). 재현성·의류 행은 들어 있지 않다."""
    data = Data(target, white=white)
    if data.version != 'v1' or len(data.y) != 1678:
        raise ValueError('기존 원단 학습 풀이 예상과 다르다')
    return data


def garment_level(pred_proba: np.ndarray, group_ids: np.ndarray) -> tuple[list[str], np.ndarray]:
    """같은 의류에서 잘라 낸 조각들의 확률을 평균해 의류 단위 확률로 만든다."""
    order = sorted(set(group_ids), key=lambda g: (len(g), g))
    return order, np.vstack([pred_proba[group_ids == g].mean(axis=0) for g in order])


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
