"""원본 패키지 검증을 실행하고 reports/source_verification_<버전>.json에 기록한다.

사용: python scripts/verify_source.py [--version v1]
종료 코드 0 = 모든 검사 통과.
"""
from __future__ import annotations

import argparse
import json
import sys

from silsok import config
from silsok.source_verify import verify_source


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1')
    args = ap.parse_args()
    report = verify_source(args.version)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS_DIR / f'source_verification_{args.version}.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    m = report['manifest']
    print(json.dumps({
        'ok': report['ok'],
        'manifest_records': m['records'],
        'hash_mismatch': len(m['size_or_hash_mismatch']),
        'missing': len(m['missing']),
        'extra': len(m['extra_files_on_disk']),
        'filename_normalization_differences': len(m['filename_normalization_differences']),
        'nfc_collisions': len(m['nfc_collisions_manifest']) + len(m['nfc_collisions_disk']),
        'casefold_collisions': len(m['casefold_collisions_manifest']) + len(m['casefold_collisions_disk']),
        'errors': report['errors'],
        'report': str(out),
    }, ensure_ascii=False, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
