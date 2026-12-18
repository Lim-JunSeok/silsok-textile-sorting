#!/usr/bin/env bash
# Phase 2 P1·추가 연구 전체를 순차 실행한다. 완료된 단위는 건너뛰므로 중단 뒤 다시 실행하면 이어서 한다.
#   nohup setsid bash scripts/phase2_p1_queue.sh > logs/phase2/p1_queue.log 2>&1 &
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
mkdir -p logs/phase2
LOCK="${SILSOK_GPU_LOCK_DIR:-/tmp/silsok-gpu-locks-$(id -u)}"; mkdir -p "$LOCK"
run() { local name="$1"; shift; python scripts/run_phase2_p1.py "$@" >> "logs/phase2/${name}.log" 2>&1; }
gpu() { local idx="$1" name="$2"; shift 2; flock "$LOCK/gpu${idx}.lock" python scripts/run_phase2_p1.py "$@" --device "cuda:${idx}" >> "logs/phase2/${name}.log" 2>&1; }

( gpu 0 p1_1_tabicl       --stage p1_1 --models tabicl
  gpu 0 p1_nn_major3      --stage p1_nn --targets major3 ) &
( gpu 1 p1_3_tabicl       --stage p1_3 --models tabicl
  gpu 1 p1_4_tabicl       --stage p1_4 --models tabicl
  gpu 1 p1_nn_minor5      --stage p1_nn --targets minor5 ) &
( run p1_1_cpu            --stage p1_1 --models logreg lightgbm
  run p1_3_cpu            --stage p1_3 --models lightgbm
  run p1_4_cpu            --stage p1_4 --models lightgbm
  run p1_2_logreg         --stage p1_2 --models logreg
  run p1_2_lightgbm_major3 --stage p1_2 --models lightgbm --targets major3 ) &
( run p1_2_lightgbm_minor5 --stage p1_2 --models lightgbm --targets minor5 ) &
wait
python scripts/summarize_phase2_p1.py >> logs/phase2/p1_summarize.log 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] phase2 p1 queue 종료"
