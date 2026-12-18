#!/usr/bin/env bash
# Phase 2 P0 전체를 Claude 개입 없이 순차 실행한다. 완료된 단위는 건너뛰므로 중단 뒤 다시 실행하면 이어서 한다.
#   nohup setsid bash scripts/phase2_queue.sh > logs/phase2/queue.log 2>&1 &
# GPU는 flock으로 한 번에 한 작업만 쓴다. CPU 모델은 프로세스당 1스레드(4코어 8스레드 워크스테이션).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
mkdir -p logs/phase2
LOCK="${SILSOK_GPU_LOCK_DIR:-/tmp/silsok-gpu-locks-$(id -u)}"; mkdir -p "$LOCK"
run() { local name="$1"; shift; python scripts/run_phase2.py "$@" >> "logs/phase2/${name}.log" 2>&1; }
gpu() { local idx="$1" name="$2"; shift 2; flock "$LOCK/gpu${idx}.lock" python scripts/run_phase2.py "$@" --device "cuda:${idx}" >> "logs/phase2/${name}.log" 2>&1; }

( gpu 0 p0_1_tabicl_major3 --stage p0_1 --models tabicl --targets major3
  gpu 0 p0_3_tabicl        --stage p0_3 --models tabicl
  gpu 0 p0_2c_inner_tabicl --stage p0_2c_inner --models tabicl ) &
( gpu 1 p0_1_tabicl_minor5 --stage p0_1 --models tabicl --targets minor5 ) &
( run p0_1_lightgbm_major3 --stage p0_1 --models lightgbm --targets major3
  run p0_2b_major3         --stage p0_2b --targets major3 ) &
( run p0_1_lightgbm_minor5 --stage p0_1 --models lightgbm --targets minor5
  run p0_2b_minor5         --stage p0_2b --targets minor5 ) &
( run p0_1_cpu_light       --stage p0_1 --models logreg extratrees
  run p0_3_cpu             --stage p0_3 --models logreg extratrees lightgbm
  run p0_2c_inner_cpu      --stage p0_2c_inner --models logreg lda lightgbm ) &
wait
gpu 0 p0_2c_outer --stage p0_2c_outer
python scripts/summarize_phase2.py >> logs/phase2/summarize.log 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] phase2 queue 종료"
