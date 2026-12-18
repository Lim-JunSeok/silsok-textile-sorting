"""실행 예제. 패키지 루트에서:  python examples/run_example.py [--model tabicl_robust] [--device cpu]

세 가지 입력 방식을 보여 준다: (1) Raw CSV + Calibration CSV, (2) 반사율 CSV, (3) NumPy 배열 한 시료.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                                    # noqa: E402

from silsok_spectral import SpectralPredictor, list_models            # noqa: E402
from silsok_spectral.predictor import read_calibration_csv, read_input_csv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='tabicl_robust')
ap.add_argument('--device', default='cpu')
ap.add_argument('--out', default=None)
a = ap.parse_args()

print('배포 모델:', ', '.join(list_models()))
p = SpectralPredictor(a.model, train_scope='fabric', device=a.device)
print(f'불러옴: {a.model} ({p.load_seconds:.1f}초, 장치 {p.device}, 특징 {p.cfg["feature"]})')

ex = ROOT / 'examples'
# (1) Raw 카운트 CSV + 같은 Calibration의 Dark/White
out = p.predict_csv(ex / 'example_raw.csv', input_kind='raw', calibration_csv=ex / 'example_calibration.csv')
for r in out['results']:
    print(f"  {r['sample_id']:>8}  대분류 {r['major3']['label']:<10} {r['major3']['confidence']:.3f}"
          f"{' (보류)' if r['major3']['abstain'] else '':<6} 소분류 {r['minor5']['label']:<17} {r['minor5']['confidence']:.3f}"
          f"{' (보류)' if r['minor5']['abstain'] else ''}")
print(f"  {out['n_samples']}개, {out['inference_seconds']:.2f}초")

# (2) 이미 보정된 반사율(%) CSV. 공통 White 모델은 그 반사율을 만든 Calibration의 White − Dark가 함께 있어야 한다
dark, white = read_calibration_csv(ex / 'example_calibration.csv')
out2 = p.predict_csv(ex / 'example_reflectance_batch.csv', input_kind='reflectance_batch', dark=dark, white=white)
same = all(r1['minor5']['label'] == r2['minor5']['label'] for r1, r2 in zip(out['results'], out2['results']))
print('Raw 입력과 반사율 입력의 예측이 같은가:', same)

# (3) NumPy 한 시료. wavelengths로 열 순서를 반드시 알려 준다
X, ids = read_input_csv(ex / 'example_raw.csv', 'raw')
one = p.predict_one(X[0], input_kind='raw', wavelengths=p.wavelengths, dark=dark, white=white, sample_id=ids[0])
print('한 시료:', one['sample_id'], one['major3']['label'], one['minor5']['label'])

# 융합용 확률 행렬 (n, 3). 열 순서는 natural, synthetic, blend = [Cotton, Single Synthetic, Blend]
P = p.predict_proba(X, target='major3', input_kind='raw', wavelengths=p.wavelengths, dark=dark, white=white)
print('확률 행렬 모양:', P.shape, '행 합:', np.round(P.sum(axis=1), 6).tolist())

if a.out:
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('저장:', a.out)
