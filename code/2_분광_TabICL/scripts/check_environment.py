"""환경·GPU 호환성 점검. 결과를 environment/environment_check.json에 기록한다.

프로젝트 데이터는 쓰지 않는다. 무작위 합성 데이터(300행 x 18열, 3클래스)로 각 라이브러리가
이 워크스테이션의 GPU에서 실제로 동작하는지만 확인한다(성능 평가 아님).
사전학습 가중치가 필요한 모델은 --with-tabicl 처럼 명시했을 때만 내려받는다.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'pyarrow', 'openpyxl', 'matplotlib', 'pytest', 'torch',
            'xgboost', 'lightgbm', 'catboost', 'optuna', 'shap', 'pytabkit', 'tabicl', 'tabpfn', 'tabm']


def synthetic(seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, size=300)
    X = (rng.normal(size=(300, 18)) + y[:, None] * 0.8).astype(np.float32)
    return X[:240], y[:240], X[240:], y[240:]


def attempt(results: dict, name: str, fn) -> None:
    t = time.time()
    try:
        detail = fn()
        results[name] = {'ok': True, 'seconds': round(time.time() - t, 2), **(detail or {})}
    except Exception as exc:  # 점검 스크립트이므로 실패를 기록하고 계속한다
        results[name] = {'ok': False, 'seconds': round(time.time() - t, 2), 'error': f'{type(exc).__name__}: {exc}',
                         'traceback_tail': traceback.format_exc().splitlines()[-3:]}
    print(f"{name}: {'OK' if results[name]['ok'] else 'FAIL'} {json.dumps({k: v for k, v in results[name].items() if k not in ('ok', 'traceback_tail')}, ensure_ascii=False)[:300]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--with-tabicl', action='store_true', help='TabICL 공개 가중치(BSD-3, 약 110MB)를 프로젝트 캐시에 받아 점검')
    args = ap.parse_args()
    os.environ.setdefault('HF_HOME', str(ROOT / '.model-cache' / 'huggingface'))

    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    smi = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version', '--format=csv,noheader'],
                         capture_output=True, text=True)
    report = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'python': platform.python_version(), 'platform': platform.platform(),
        'packages': versions, 'nvidia_smi': smi.stdout.strip().splitlines(), 'checks': {},
    }
    checks = report['checks']
    Xtr, ytr, Xte, yte = synthetic()

    def torch_gpu():
        import torch
        out = {'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
               'arch_list': torch.cuda.get_arch_list(), 'devices': []}
        assert torch.cuda.is_available(), 'CUDA를 사용할 수 없음'
        for i in range(torch.cuda.device_count()):
            dev = torch.device(f'cuda:{i}')
            x = torch.randn(512, 512, device=dev, requires_grad=True)
            loss = (x @ x.T).relu().mean()
            loss.backward()
            conv = torch.nn.Conv1d(1, 4, 3).to(dev)(torch.randn(8, 1, 18, device=dev))   # cuDNN 경로
            torch.cuda.synchronize(dev)
            assert torch.isfinite(loss).item() and torch.isfinite(conv).all().item()
            out['devices'].append({'index': i, 'name': torch.cuda.get_device_name(i),
                                   'capability': list(torch.cuda.get_device_capability(i)),
                                   'total_memory_gb': round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2)})
        return out

    def torch_mlp_train():
        import torch
        dev = torch.device('cuda:0')
        net = torch.nn.Sequential(torch.nn.Linear(18, 64), torch.nn.ReLU(), torch.nn.Linear(64, 3)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        X, y = torch.tensor(Xtr, device=dev), torch.tensor(ytr, device=dev)
        for _ in range(100):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(X), y).backward()
            opt.step()
        acc = (net(torch.tensor(Xte, device=dev)).argmax(1).cpu().numpy() == yte).mean()
        return {'synthetic_accuracy': float(acc)}

    def xgb_gpu():
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=30, device='cuda', tree_method='hist', verbosity=0).fit(Xtr, ytr)
        return {'synthetic_accuracy': float((m.predict(Xte) == yte).mean()), 'build_info_cuda': xgb.build_info().get('USE_CUDA')}

    def lgbm_cpu():
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(Xtr, ytr)
        return {'synthetic_accuracy': float((m.predict(Xte) == yte).mean()), 'device': 'cpu'}

    def catboost_gpu():
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=30, task_type='GPU', devices='0', verbose=False,
                               train_dir=str(ROOT / 'logs' / 'catboost_info')).fit(Xtr, ytr)
        return {'synthetic_accuracy': float((m.predict(Xte).ravel() == yte).mean())}

    def catboost_cpu():
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=30, verbose=False, train_dir=str(ROOT / 'logs' / 'catboost_info')).fit(Xtr, ytr)
        return {'synthetic_accuracy': float((m.predict(Xte).ravel() == yte).mean())}

    def realmlp_gpu():
        from pytabkit import RealMLP_TD_Classifier
        m = RealMLP_TD_Classifier(device='cuda:0', random_state=0, n_cv=1, n_refit=0, n_epochs=16).fit(Xtr, ytr)
        return {'synthetic_accuracy': float((m.predict(Xte) == yte).mean())}

    def tabm_gpu():
        from pytabkit import TabM_D_Classifier
        m = TabM_D_Classifier(device='cuda:0', random_state=0, n_cv=1, n_refit=0, n_epochs=16).fit(Xtr, ytr)
        return {'synthetic_accuracy': float((m.predict(Xte) == yte).mean())}

    def tabicl_gpu():
        import torch
        from tabicl import TabICLClassifier
        torch.cuda.reset_peak_memory_stats(0)
        m = TabICLClassifier(device='cuda:0').fit(Xtr, ytr)
        acc = float((m.predict(Xte) == yte).mean())
        return {'synthetic_accuracy': acc, 'peak_gpu_memory_gb': round(torch.cuda.max_memory_allocated(0) / 2**30, 2)}

    def imports_only():
        import optuna, shap, tabpfn  # noqa: F401,E401
        return {'optuna': optuna.__version__, 'shap': shap.__version__, 'tabpfn': md.version('tabpfn'),
                'note': 'TabPFN은 가중치 라이선스 결정 전이라 import만 확인(가중치 미다운로드)'}

    attempt(checks, 'torch_cuda_both_gpus', torch_gpu)
    attempt(checks, 'torch_mlp_train_gpu', torch_mlp_train)
    attempt(checks, 'xgboost_gpu', xgb_gpu)
    attempt(checks, 'lightgbm_cpu', lgbm_cpu)
    attempt(checks, 'catboost_gpu', catboost_gpu)
    attempt(checks, 'catboost_cpu', catboost_cpu)
    attempt(checks, 'realmlp_pytabkit_gpu', realmlp_gpu)
    attempt(checks, 'tabm_pytabkit_gpu', tabm_gpu)
    attempt(checks, 'imports_optuna_shap_tabpfn', imports_only)
    if args.with_tabicl:
        attempt(checks, 'tabicl_gpu', tabicl_gpu)

    out = ROOT / 'environment' / 'environment_check.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print('saved', out)


if __name__ == '__main__':
    main()
