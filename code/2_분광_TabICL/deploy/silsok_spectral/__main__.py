"""명령줄 실행.

  python -m silsok_spectral list
  python -m silsok_spectral predict --model tabicl_robust --input examples/example_raw.csv --input-kind raw \
         --calibration examples/example_calibration.csv --device cpu --out result.json
"""
from __future__ import annotations

import argparse
import json
import sys

from .errors import SpectralInputError, SpectralPackageError
from .predictor import SpectralPredictor, list_models


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m silsok_spectral')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list', help='배포 모델 목록')
    p = sub.add_parser('predict', help='CSV 예측')
    p.add_argument('--model', required=True)
    p.add_argument('--train-scope', default='fabric')
    p.add_argument('--input', required=True)
    p.add_argument('--input-kind', required=True, help='raw | reflectance_batch | reflectance_common (자동 추정하지 않는다)')
    p.add_argument('--calibration', default=None, help='열 wavelength, dark_raw, white_raw 의 CSV')
    p.add_argument('--device', default='cpu')
    p.add_argument('--abstain-rule', default='default', help="default | acc95 | cov80 | none")
    p.add_argument('--out', default=None, help='결과 JSON 경로. 없으면 표준 출력')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'list':
            out = {'ok': True, 'models': list_models()}
        else:
            pred = SpectralPredictor(a.model, train_scope=a.train_scope, device=a.device)
            out = pred.predict_csv(a.input, input_kind=a.input_kind, calibration_csv=a.calibration,
                                   abstain_rule=None if a.abstain_rule == 'none' else a.abstain_rule)
    except (SpectralInputError, SpectralPackageError) as e:
        out = {'ok': False, 'error': e.to_dict()}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if getattr(a, 'out', None):
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(text)
    else:
        sys.stdout.write(text + '\n')
    return 0 if out.get('ok') else 2


if __name__ == '__main__':
    raise SystemExit(main())
