"""모델 비교 전체 실행기. (모델, 목표, 영역)마다 별도 프로세스로 선별과 Nested CV를 돌린다.

끝난 작업은 결과 파일이 있으므로 다시 실행하면 건너뛴다(중단 후 재개 가능).
CPU 작업과 GPU 작업의 동시 실행 수를 따로 제한한다. 각 프로세스는 스레드 1개만 쓴다.
사용: python scripts/run_all.py [--cpu-slots 5] [--gpu-devices cuda:0,cuda:0,cuda:1] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from silsok import config
from silsok.models import MODELS

ROOT = config.PROJECT_ROOT
LOGS = ROOT / 'logs' / 'runs'
# 예상 비용이 큰 것부터 시작한다(전체 소요 시간을 줄이기 위한 순서일 뿐 결과와 무관).
ORDER = ['realmlp', 'catboost', 'tabm', 'cnn1d', 'rf', 'logreg', 'xgboost', 'extratrees', 'lightgbm', 'tabpfn', 'mlp',
         'tabicl', 'svm_rbf', 'knn', 'plsda', 'dummy']
REGION_MODELS = ['logreg', 'lightgbm', 'tabicl']      # 영역 비교용으로 미리 정한 모델(결과를 보기 전에 고정)


def jobs():
    out = []
    for target in ('major3', 'minor5'):
        for model in ORDER:
            out.append({'model': model, 'target': target, 'region': 'all18', 'mode': 'both'})
    for region in ('vis12', 'nir6'):
        for target in ('major3', 'minor5'):
            for model in REGION_MODELS:
                out.append({'model': model, 'target': target, 'region': region, 'mode': 'nested'})
    return out


NESTED_DIR = config.REPORTS_DIR / 'nested_v1'


def done(job) -> bool:
    return (NESTED_DIR / f"{job['model']}__{job['target']}__{job['region']}.json").exists()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu-slots', type=int, default=5)
    ap.add_argument('--gpu-devices', default='cuda:0,cuda:0,cuda:1')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--white', choices=['per_batch', 'common'], default='per_batch',
                    help="common: 공통 White 반사율로 전체 18채널 Nested CV만 다시 돈다(결과는 reports/nested_v1_commonwhite)")
    a = ap.parse_args()
    global NESTED_DIR, LOGS
    all_jobs = jobs()
    if a.white == 'common':
        NESTED_DIR = config.REPORTS_DIR / 'nested_v1_commonwhite'
        LOGS = ROOT / 'logs' / 'runs_commonwhite'
        all_jobs = [{**j, 'mode': 'nested'} for j in all_jobs if j['region'] == 'all18']
    LOGS.mkdir(parents=True, exist_ok=True)
    pending = [j for j in all_jobs if not done(j)]
    print(f'{len(pending)} jobs pending', flush=True)
    if a.dry_run:
        for j in pending:
            print(j)
        return 0
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
           'SILSOK_MODEL_THREADS': '1', 'PYTHONWARNINGS': 'ignore'}
    free_gpu = a.gpu_devices.split(',')
    free_cpu = a.cpu_slots
    running, failed, t0 = [], [], time.time()
    while pending or running:
        for proc, job, device, log in list(running):
            if proc.poll() is not None:
                running.remove((proc, job, device, log))
                log.close()
                if device == 'cpu':
                    free_cpu += 1
                else:
                    free_gpu.append(device)
                status = 'ok' if proc.returncode == 0 and done(job) else f'FAILED({proc.returncode})'
                if status != 'ok':
                    failed.append(job)
                print(f"[{(time.time() - t0) / 60:6.1f} min] {status} {job['model']} {job['target']} {job['region']} "
                      f"| running {len(running)} pending {len(pending)}", flush=True)
        for job in list(pending):
            gpu = MODELS[job['model']].gpu
            if gpu and free_gpu:
                device = free_gpu.pop(0)
            elif not gpu and free_cpu > 0:
                device, free_cpu = 'cpu', free_cpu - 1
            else:
                continue
            pending.remove(job)
            stem = f"{job['model']}__{job['target']}__{job['region']}"
            log = (LOGS / f'{stem}.log').open('a', encoding='utf-8')
            cmd = [sys.executable, '-W', 'ignore', '-m', 'silsok.experiment', '--mode', job['mode'], '--model', job['model'],
                   '--target', job['target'], '--region', job['region'], '--device', device]
            if a.white != 'per_batch':
                cmd += ['--white', a.white, '--out-dir', str(NESTED_DIR)]
            running.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), job, device, log))
        time.sleep(5)
    print(f'ALL DONE in {(time.time() - t0) / 60:.1f} min, failed: {failed}', flush=True)
    (LOGS / '_done').write_text(f'failed={failed}\n', encoding='utf-8')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
