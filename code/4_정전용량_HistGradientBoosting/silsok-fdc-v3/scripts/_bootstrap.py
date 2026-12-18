"""스크립트 공통: src를 import 경로에 넣고 설정을 읽는다. (python -I 로 실행해도 동작)"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def parse_args(desc: str = ""):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    return ap.parse_args()
