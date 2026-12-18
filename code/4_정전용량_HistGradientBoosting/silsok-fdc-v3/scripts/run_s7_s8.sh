#!/usr/bin/env bash
# S7(교란 진단·분할·음성 대조) → S8(유전율 단독 모델링) → 그림 → 보고서.
# S0–S6 산출물은 읽기만 한다(run_all.sh·hash_outputs.py를 부르지 않는다).
# 중단해도 다시 실행하면 outputs/s0{7,8}_*/cache 의 저장 결과에서 이어서 진행한다.
# S9(융합)·S10(의류 외부 검증)은 포함하지 않는다.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/silsok-analysis/.env/bin/python}"
export MPLCONFIGDIR="$PWD/.cache/mpl" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
mkdir -p logs "$MPLCONFIGDIR"
for s in s07_confound_controls s08_dielectric_only s08b_report_figures make_report_s7_s8; do
  echo "== $s"; "$PY" -I "scripts/$s.py" 2>&1 | tee "logs/$s.log" | grep -E "^\[S[0-9]+\]|^\[S[0-9]+ .*(100\.0%|작업 [0-9]+개 중)|검사 실패|Error" || true
done
"$PY" -I scripts/hash_outputs_s7_s8.py
