"""모델링용 데이터셋을 만든다. 사용: python scripts/build_dataset.py [--version v1]"""
from __future__ import annotations

import argparse
import json

from silsok.dataset import build_dataset
from silsok.dataset_v2 import build_dataset_v2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1')
    args = ap.parse_args()
    if args.version == 'v2':
        m = build_dataset_v2()
        print(json.dumps({k: m[k] for k in ('counts', 'checks', 'garments', 'reproducibility_original_batches', 'calibration_batches')},
                         ensure_ascii=False, indent=1, default=str))
        return
    m = build_dataset(args.version)
    print(json.dumps({'counts': m['counts'], 'checks': m['checks'], 'run_accounting': m['run_accounting'],
                      'outputs': {k: {'rows': v['rows'], 'columns': v['columns'], 'content_sha256': v['content_sha256'][:16]}
                                  for k, v in m['outputs'].items()}}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
