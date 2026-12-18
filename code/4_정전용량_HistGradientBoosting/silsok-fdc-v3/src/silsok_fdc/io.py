"""읽기 전용 로더, 해시, 설정, 실행 기록.

라벨 격리: 이 모듈의 로더는 소재 라벨 열을 제거해서 돌려준다.
라벨 열은 labels.py(S7 이후 전용)로만 읽을 수 있다.
"""
from __future__ import annotations

import os
import hashlib
import io as _io
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]

# 소재 라벨 열. 계획 v3 구현 지침 §1의 8개 + 같은 정보를 담는 열(stratum, weave, coating).
LABEL_COLUMNS = (
    "major_class", "minor_class", "minor_code", "cotton_pct", "poly_pct",
    "nylon_pct", "composition_status", "product_name",
    "stratum", "weave", "coating",
)

ZIP_TABLES = {
    "frames": "raw_measurements.csv",
    "sample_results": "sample_results.csv",
    "baseline": "baseline.csv",
    "pilot_results": "pilot_results.csv",
    "sample_list": "sample_list.csv",
    "analysis_summary": "analysis_summary.csv",
    "error_log": "error_log.csv",
    "order_swatches_id": "orders/order_swatches_id.csv",
    "order_swatches_balanced": "orders/order_swatches_balanced.csv",
    "order_garments_id": "orders/order_garments_id.csv",
    "order_garments_balanced": "orders/order_garments_balanced.csv",
}

STR_COLUMNS = (
    "raw_msb_hex", "raw_lsb_hex", "run_id", "attempt_id", "frame_id", "task_id",
    "session_id", "baseline_id", "master_id", "color_id", "garment_id", "piece_id",
    "handwritten_no", "device_boot_id", "config_version", "row_crc32",
    "prior_valid_run_id", "prev_baseline_id", "representative_run_id",
    "rep_baseline_id", "pilot_label", "reference_label", "error_code", "memo",
    "qc_reasons", "cv_note", "flag",
)


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path.resolve())
    cfg["_config_sha256"] = sha256_file(path)
    apply_local_paths(cfg, "input")
    return cfg


def local_paths() -> dict:
    """워크스테이션마다 다른 경로만 담는 선택 파일 config/paths.local.yaml (없으면 빈 dict).

    config.yaml·modeling.yaml은 고정 설정이라 바꾸지 않는다(해시가 실행 기록에 남는다). 다른 워크스테이션에서는
    이 파일에 `input:`(zip_path, spectral_path, microscope_path, master_xlsx, garment_xlsx)과
    `splits:`(reuse_spectral_outer)만 적는다. 상대경로는 프로젝트 루트 기준이다.
    환경변수 SILSOK_FDC_PATHS로 다른 파일을 지정할 수 있다.
    """
    p = Path(os.environ.get("SILSOK_FDC_PATHS", ROOT / "config" / "paths.local.yaml"))
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def apply_local_paths(cfg: dict, section: str) -> dict:
    """cfg[section]의 경로 값을 paths.local.yaml의 같은 키로 덮어쓰고, 덮어쓴 키를 cfg['_local_paths']에 남긴다."""
    over = (local_paths().get(section) or {})
    used = {}
    for k, v in over.items():
        if k in cfg.get(section, {}):
            if v is not None and not Path(str(v)).expanduser().is_absolute():
                v = str((ROOT / str(v)).resolve())
            elif v is not None:
                v = str(Path(str(v)).expanduser())
            cfg[section][k] = v
            used[f"{section}.{k}"] = v
    if used:
        cfg.setdefault("_local_paths", {}).update(used)
    return cfg


def load_wiring_events(path: str | Path | None = None) -> list[pd.Timestamp]:
    path = Path(path) if path else ROOT / "config" / "wiring_events.yaml"
    with open(path, encoding="utf-8") as f:
        ev = yaml.safe_load(f)["events"]
    return [pd.Timestamp(e["time"]) for e in ev]


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def zip_path(cfg: dict) -> Path:
    p = Path(cfg["input"]["zip_path"])
    return p if p.is_absolute() else ROOT / p


def open_zip(cfg: dict) -> zipfile.ZipFile:
    """원본 ZIP을 읽기 전용으로 연다."""
    return zipfile.ZipFile(zip_path(cfg), mode="r")


def read_zip_csv(zf: zipfile.ZipFile, name: str, drop_labels: bool = True) -> pd.DataFrame:
    """ZIP 안 CSV를 읽는다. ID·16진 열은 문자열로 보존하고 라벨 열은 제거한다."""
    raw = zf.read(name)
    head = pd.read_csv(_io.BytesIO(raw), encoding="utf-8-sig", nrows=0)
    dtype = {c: "string" for c in head.columns if c in STR_COLUMNS}
    usecols = [c for c in head.columns if not (drop_labels and c in LABEL_COLUMNS)]
    df = pd.read_csv(_io.BytesIO(raw), encoding="utf-8-sig", dtype=dtype,
                     usecols=usecols, low_memory=False)
    return df


def out_dir(stage: str) -> Path:
    d = ROOT / "outputs" / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir() -> Path:
    d = ROOT / "outputs" / "s00_freeze_inputs" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_cached(name: str) -> pd.DataFrame:
    """S0이 만든 parquet 캐시(라벨 열 없음)를 읽는다."""
    p = cache_dir() / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} 없음. s00_freeze_inputs.py를 먼저 실행한다.")
    return pd.read_parquet(p)


def package_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for m in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "pyarrow", "yaml", "joblib"):
        try:
            out[m] = __import__(m).__version__
        except Exception as e:  # pragma: no cover
            out[m] = f"missing: {e}"
    return out


def write_run_meta(stage: str, cfg: dict, extra: dict | None = None) -> Path:
    meta = {
        "stage": stage,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": " ".join(sys.argv),
        "config_path": cfg.get("_config_path"),
        "config_sha256": cfg.get("_config_sha256"),
        "seed": cfg.get("runtime", {}).get("seed"),
        "packages": package_versions(),
    }
    if extra:
        meta.update(extra)
    p = out_dir(stage) / "run_meta.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    return p


def write_csv(df: pd.DataFrame, path: Path, **kw) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g", **kw)


def check(cond: bool, msg: str, log: list | None = None) -> None:
    """단계 끝 검사. 실패하면 중단한다."""
    if log is not None:
        log.append({"check": msg, "passed": bool(cond)})
    if not cond:
        raise AssertionError(f"검사 실패: {msg}")


def robust_sd(x) -> float:
    """1.4826 × MAD."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))
