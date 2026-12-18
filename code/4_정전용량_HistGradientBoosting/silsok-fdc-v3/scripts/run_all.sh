#!/usr/bin/env bash
# S0–S6 전체 실행 (라벨 미사용 단계만). S7 이후는 사용자 승인 뒤에 추가한다.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/silsok-analysis/.env/bin/python}"
export MPLCONFIGDIR="$PWD/.cache/mpl" PYTHONDONTWRITEBYTECODE=1
mkdir -p logs "$MPLCONFIGDIR"
for s in s00_freeze_inputs s01_run_features s02_epochs_states s03_baselines s04_variants s05_sample_table s06_validity s06b_report_figures make_report; do
  echo "== $s"; "$PY" -I "scripts/$s.py" --config config/config.yaml 2>&1 | tee "logs/$s.log" | grep -E "^\[S|검사 실패|Error" || true
done
"$PY" -I scripts/hash_outputs.py
