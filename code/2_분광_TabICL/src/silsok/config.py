"""경로, 데이터 버전 등록부, 고정 상수. 표준 라이브러리만 사용한다."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / 'configs'
DERIVED_DIR = PROJECT_ROOT / 'data' / 'derived'
SPLITS_DIR = PROJECT_ROOT / 'splits'
REPORTS_DIR = PROJECT_ROOT / 'reports'

# AS7265x 18채널. 계측 JSON 배열의 순서와 같다(HANDOFF 6절).
WAVELENGTHS = (410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940)
VIS_WAVELENGTHS = WAVELENGTHS[:12]   # 410~705 nm
NIR_WAVELENGTHS = WAVELENGTHS[12:]   # 730~940 nm
REGIONS = {'all18': WAVELENGTHS, 'vis12': VIS_WAVELENGTHS, 'nir6': NIR_WAVELENGTHS}

# 비교 대상 3종의 컬럼 접두사(docs/DATA_DICTIONARY.md)
BASES = {'raw': 'raw', 'cal': 'cal', 'refl': 'refl'}

# 정답 정의. 소분류는 원본 Excel '소분류 (5종)' 값을 그대로 키로 쓴다. ID 접두사로 추정하지 않는다.
MINOR5_FROM_EXCEL = {
    '면 100%': 'cotton',
    '폴리 100%': 'polyester',
    '나일론 100%': 'nylon',
    '면·나일론': 'cotton_nylon',
    '면·폴리': 'cotton_polyester',
}
MAJOR3_FROM_MINOR5 = {
    'cotton': 'natural',
    'polyester': 'synthetic',
    'nylon': 'synthetic',
    'cotton_nylon': 'blend',
    'cotton_polyester': 'blend',
}
# 원본 Excel '학습 라벨 (대분류 3종)' 값과의 대조용
MAJOR3_FROM_EXCEL = {'면': 'natural', '단일 합성': 'synthetic', '혼방': 'blend'}
MINOR5_CLASSES = tuple(MINOR5_FROM_EXCEL.values())
MAJOR3_CLASSES = ('natural', 'synthetic', 'blend')
TARGETS = {'major3': MAJOR3_CLASSES, 'minor5': MINOR5_CLASSES}

# 데이터 역할. 학습에 쓸 수 있는 역할만 TRAINABLE_ROLES에 둔다.
ROLE_FABRIC_TRAIN_POOL = 'fabric_train_pool'
ROLE_REPRODUCIBILITY = 'reproducibility_check'   # 학습 금지
ROLE_GARMENT_EXTERNAL = 'garment_external'       # 역할 확정 전 학습 금지
ROLE_GARMENT_ADAPT = 'garment_adapt'             # 추가 학습용으로 확정된 의류
ROLE_GARMENT_TEST = 'garment_test'               # 독립 테스트(모델·전처리 선정에 사용 금지)
TRAINABLE_ROLES = frozenset({ROLE_FABRIC_TRAIN_POOL, ROLE_GARMENT_ADAPT})

N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
FOLD_SEED = 20261210


# AS7265x는 센서 칩 3개가 6채널씩 맡는다(제조사 데이터시트 기준의 일반 지식. 인수 패키지 문서에는 없다).
# 칩마다 창과 위치가 달라 시료를 놓는 자세·높이가 바뀌면 칩 단위로 값이 함께 움직일 수 있다. 원인 분석에만 쓴다.
SENSOR_DEVICE = {'AS72651': (610, 680, 730, 760, 810, 860), 'AS72652': (560, 585, 645, 705, 900, 940),
                 'AS72653': (410, 435, 460, 485, 510, 535)}


def load_sources() -> dict:
    with (CONFIG_DIR / 'data_sources.toml').open('rb') as f:
        return tomllib.load(f)


def source_config(version: str) -> dict:
    sources = load_sources()
    if version not in sources:
        raise KeyError(f'등록되지 않은 데이터 버전: {version}')
    return sources[version]


def source_root(version: str) -> Path:
    cfg = source_config(version)
    return Path(os.environ.get(cfg.get('env_override', ''), cfg['root']))


def source_file(version: str, key: str) -> Path:
    return source_root(version) / source_config(version)['files'][key]


def feature_columns(basis: str, region: str = 'all18') -> list[str]:
    """모델 입력으로 허용되는 분광 컬럼 이름만 돌려준다(ID·메타·배치·QC 컬럼 금지)."""
    if basis not in BASES:
        raise KeyError(f'알 수 없는 basis: {basis} (허용: {sorted(BASES)})')
    if region not in REGIONS:
        raise KeyError(f'알 수 없는 region: {region} (허용: {sorted(REGIONS)})')
    return [f'{BASES[basis]}_{w}' for w in REGIONS[region]]
