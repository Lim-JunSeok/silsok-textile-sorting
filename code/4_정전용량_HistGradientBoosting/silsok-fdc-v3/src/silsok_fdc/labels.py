"""소재 라벨 로더. S7 이후 모듈만 import 한다 (S0–S6 코드는 이 모듈을 쓰지 않는다: tests/test_label_isolation.py)."""
from __future__ import annotations

import pandas as pd

from . import io

LABEL_COLUMNS = io.LABEL_COLUMNS


def load_labels(cfg: dict) -> pd.DataFrame:
    """task_id와 라벨 열. S7 승인 뒤에만 호출한다."""
    zf = io.open_zip(cfg)
    df = io.read_zip_csv(zf, "sample_list.csv", drop_labels=False)
    return df[["task_id"] + [c for c in LABEL_COLUMNS if c in df.columns]]
