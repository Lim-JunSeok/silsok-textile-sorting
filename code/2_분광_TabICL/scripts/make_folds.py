"""공통 Grouped Fold 파일을 만들고 검증한다.

산출물(splits/):
  folds_<버전>_master.csv    MASTER당 1행. 다른 모달리티는 MASTER_ID로 조인해 쓴다.
  folds_<버전>_samples.csv   COLOR_ID당 1행(위 표를 펼친 것).
  folds_<버전>_manifest.json 알고리즘, 시드, 입력 해시, Fold별 구성, 검증 결과.
이미 Fold 파일이 있으면 덮어쓰지 않는다(--force 필요). 확정된 Fold는 바꾸지 않는 것이 원칙이다.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from silsok import config
from silsok.dataset import load_samples, training_pool
from silsok.folds import make_folds, sample_folds, validate_folds
from silsok.source_verify import sha256_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    master_path = config.SPLITS_DIR / f'folds_{args.version}_master.csv'
    if master_path.exists() and not args.force:
        print(f'{master_path} 이미 있음. 다시 만들려면 --force.')
        return 1

    samples = training_pool(load_samples(args.version))
    dataset_manifest = json.loads((config.DERIVED_DIR / args.version / 'dataset_manifest.json').read_text(encoding='utf-8'))
    folds, selection = make_folds(samples)
    report = validate_folds(folds, samples)
    if report['errors']:
        print(json.dumps(report['errors'], ensure_ascii=False, indent=1))
        return 2

    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    folds.to_csv(master_path, index=False, encoding='utf-8-sig', lineterminator='\n')
    samples_path = config.SPLITS_DIR / f'folds_{args.version}_samples.csv'
    sample_folds(samples, folds).to_csv(samples_path, index=False, encoding='utf-8-sig', lineterminator='\n')
    manifest = {
        'data_version': args.version,
        'created_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'group_key': 'MASTER_ID (samples.split_group_id)',
        'n_outer': config.N_OUTER_FOLDS, 'n_inner': config.N_INNER_FOLDS,
        'stratification': 'label_minor5 (대분류 포함) x calibration_batch_no, 그룹 단위',
        'inputs_used': ['group_id', 'label_minor5', 'calibration_batch_no', 'n_samples'],
        'spectra_used': False,
        'selection': selection,
        'dataset_samples_content_sha256': dataset_manifest['outputs']['samples']['content_sha256'],
        'files_sha256': {master_path.name: sha256_file(master_path), samples_path.name: sha256_file(samples_path)},
        'validation': report,
    }
    (config.SPLITS_DIR / f'folds_{args.version}_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')

    print('imbalance', round(selection['outer']['imbalance_score'], 4))
    for o in report['outer']:
        t = o['test']
        print(f"outer {o['outer_fold']}: test groups {t['groups']:>2} samples {t['samples']:>3} | "
              f"minor5 groups {list(t['minor5_groups'].values())} samples {list(t['minor5_samples'].values())} | "
              f"major3 samples {list(t['major3_samples'].values())} | batches {t['calibration_batches']}")
    worst = min(min(i['validation']['minor5_groups'].values()) for i in report['inner'])
    print('inner validation: min groups per minor5 class =', worst)
    print('nylon outer folds by calibration batch:', report['nylon_outer_folds_by_calibration_batch'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
