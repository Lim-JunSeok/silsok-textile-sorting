#!/usr/bin/env bash
# 사용: bash env/install_linux.sh [cpu|gpu|lightgbm-only]      (패키지 루트에서 실행)
# 패키지 루트에 .venv 가상환경을 만들고 고정 버전을 설치한다. 시스템 Python·기존 conda 환경은 건드리지 않는다.
# 설치에는 인터넷(PyPI)이 필요하다. 설치 뒤의 추론은 오프라인으로 된다.
set -euo pipefail
MODE="${1:-cpu}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info[:2] >= (3, 10), "Python 3.10 이상이 필요하다(검증은 3.12)"'
"$PY" -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --upgrade pip
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/env/requirements-$MODE.txt"
echo "설치 완료. 점검: $ROOT/.venv/bin/python $ROOT/tests/selftest.py --device cpu"
