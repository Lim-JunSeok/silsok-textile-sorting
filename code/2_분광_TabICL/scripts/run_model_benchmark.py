"""E-017(일부) 후보 모델 16종의 학습·추론 시간, 저장 용량, GPU 메모리 실측.

성능 평가가 아니다. 원단 1,678개 전체로 한 번 적합해 자원 사용만 잰다(대분류 3종, 배치별 White).
설정은 Nested CV(E-003)에서 Outer Fold 5개 중 가장 자주 고른 신호 조합과, 그 조합을 고른 Fold 가운데 Inner 점수가 가장 높은 Fold의 하이퍼파라미터다.
추론 시간은 의류 70조각(배치)과 1조각(20회 중앙값)으로 잰다. 다른 실험과 CPU·GPU를 나눠 쓰는 중에 잰 값이라 대략의 크기로만 본다.

산출물: reports/model_comparison_v2/benchmark.csv
"""
from __future__ import annotations

import argparse
import collections
import io
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from silsok import config, external
from silsok import preprocessing as pp
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'model_comparison_v2'


def modal_config(model_key: str, target: str = 'major3', white: str = 'per_batch') -> dict:
    folds = external.fold_configs(model_key, target, white)['folds']
    signal = collections.Counter(f['signal'] for f in folds).most_common(1)[0][0]
    best = max((f for f in folds if f['signal'] == signal), key=lambda f: f['inner_macro_f1'])
    return {'signal': signal, 'params': best['params'], 'folds_choosing_signal': sum(f['signal'] == signal for f in folds)}


def pickled_bytes(obj) -> int | None:
    try:
        buf = io.BytesIO()
        pickle.dump(obj, buf, protocol=pickle.HIGHEST_PROTOCOL)
        return buf.getbuffer().nbytes
    except Exception:
        return None


def bench(model_key: str, device: str) -> dict:
    import torch
    spec = MODELS[model_key]
    cfg = modal_config(model_key)
    data = external.fabric_data('major3', 'per_batch')
    gar = external.load_garments()
    basis, prep = pp.parse_signal(cfg['signal'])
    X, Xg = data.X[basis], external.new_batch_inputs(gar, 'per_batch')[basis]
    dev = device if spec.gpu else 'cpu'
    on_gpu = dev.startswith('cuda')
    if on_gpu:
        torch.cuda.init(); gi = int(dev.split(':')[1]) if ':' in dev else 0
        torch.cuda.reset_peak_memory_stats(gi); torch.cuda.synchronize(gi)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        t0 = time.perf_counter()
        pre = pp.make_preprocessor(prep).fit(X)
        model = spec.build(dict(cfg['params']), 0, dev)
        Xt = np.asarray(pre.transform(X), dtype=np.float32)
        model.fit(Xt, data.y, data.groups) if spec.uses_groups else model.fit(Xt, data.y)
        fit_s = time.perf_counter() - t0
        Xgt = np.asarray(pre.transform(Xg), dtype=np.float32)
        model.predict(Xgt[:2])                                   # 첫 호출의 초기화 비용 제외
        t0 = time.perf_counter(); model.predict(Xgt); pred70 = time.perf_counter() - t0
        one = []
        for i in range(20):
            t0 = time.perf_counter(); model.predict(Xgt[i:i + 1]); one.append(time.perf_counter() - t0)
    peak = float(torch.cuda.max_memory_allocated(gi) / 2 ** 20) if on_gpu else 0.0
    return {'model': model_key, 'model_name': spec.name, 'signal': cfg['signal'], 'params': str(cfg['params']),
            'folds_choosing_signal_of_5': cfg['folds_choosing_signal'], 'device': dev, 'n_train': len(X),
            'fit_seconds_1678_rows': round(fit_s, 3), 'predict_seconds_70_rows': round(pred70, 4),
            'predict_ms_per_row_batch70': round(1000 * pred70 / 70, 3), 'predict_ms_single_row_median': round(1000 * float(np.median(one)), 3),
            'gpu_peak_allocated_mib': round(peak, 1), 'pickled_model_mib': None if (b := pickled_bytes(model)) is None else round(b / 2 ** 20, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--models', nargs='*', default=list(MODELS))
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in args.models:
        try:
            rows.append(bench(m, args.device))
        except Exception as e:                                   # 실패도 기록한다
            rows.append({'model': m, 'model_name': MODELS[m].name, 'device': args.device, 'error': f'{type(e).__name__}: {e}'[:300]})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / f'benchmark{args.tag}.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
