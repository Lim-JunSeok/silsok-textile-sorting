"""A. 전체 연구 인수인계 패키지: ~/silsok-transfer/SILSOK_SPECTRAL_FINAL_TRANSFER.zip

담는 것: 저장소의 추적·미추적(무시 대상 제외) 파일 전부(문서, 소스, 스크립트, 테스트, 설정, Fold, 결과, 로그, 지시서 원문,
        배포·융합 패키지의 원본) + 파생 데이터(data/derived) + 패키지용 문서 + Git 이력(이메일 제외)·환경·테스트 결과.
빼는 것: 가상환경, 캐시, 사전학습 가중치(배포 패키지 C에 들어 있다), 원본 데이터, .git, 조립용 dist/.
기존 SILSOK_MODELING_TRANSFER.zip(Phase 1 인수인계)은 건드리지 않는다.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_common as pc                                           # noqa: E402
from build_transfer_package import collect_files, du, run             # noqa: E402

ROOT = pc.ROOT
NAME = 'SILSOK_SPECTRAL_FINAL_TRANSFER'
REQUIRED = ['README_START.md', 'REPRODUCTION_GUIDE.md', 'EXCLUDED_FILES.md', 'docs/FINAL_HANDOFF_REPORT.md', 'docs/PROGRESS.md', 'docs/RESULTS_SUMMARY.md',
            'docs/FINAL_MODEL_RECOMMENDATION.md', 'docs/KNOWN_LIMITATIONS.md', 'docs/EXPERIMENT_LOG.md', 'docs/DECISION_LOG.md', 'docs/PHASE2_RESULTS.md',
            'docs/PHASE2_EXPERIMENT_LOG.md', 'docs/PHASE2_NEXT_ACTIONS.md', 'docs/DEPLOYMENT.md', 'docs/MULTIMODAL_INTEGRATION_GUIDE.md',
            'prompts/2026-12-11_PHASE2_ROBUST_SPECTRAL_CLASSIFICATION.md', 'prompts/2026-12-11_PHASE2_CLOSED_DATASET_UPDATE.md',
            'prompts/2026-12-11_PHASE2_P1_SCOPE_AND_ADDITIONAL_RESEARCH.md', 'prompts/2026-12-11_DEPLOYMENT_AND_MULTIMODAL_HANDOFF.md',
            'splits/folds_v1_master.csv', 'data/derived/v1/samples.parquet', 'reports/phase2/PHASE2_UNIFIED_COMPARISON.csv',
            'reports/phase2/PHASE2_UNIFIED_CLASS_METRICS.csv', 'reports/phase2/PHASE2_UNIFIED_CONFUSION.csv', 'reports/deploy_v1/DEPLOY_CV_METRICS.csv',
            'reports/deploy_v1/verification/verification_report.json', 'deploy/silsok_spectral/predictor.py', 'handoff/fusion/README.md',
            'tests/test_deploy_handoff.py', 'package_meta/git_log.txt', 'package_meta/pip_freeze.txt', 'package_meta/pytest_result.txt']


def excluded_md(stage: Path) -> None:
    src = tomllib.loads((ROOT / 'configs' / 'data_sources.toml').read_text(encoding='utf-8'))
    mb = lambda p: f'{du(p) / 2 ** 20:,.0f} MB'                        # noqa: E731
    name = lambda p: Path(p).name                                      # noqa: E731
    L = ['# 패키지에서 뺀 것', '', '아래는 용량·중복·개인정보 때문에 뺐다. 위치는 워크스테이션의 작업 폴더(`silsok-analysis`) 기준이다.', '',
         '| 항목 | 위치 | 크기 | 뺀 이유 | 재확보·재현 방법 |', '|---|---|---:|---|---|',
         f'| Python 가상환경 | `.env/` | {mb(ROOT / ".env")} | 용량, 장비 의존 | `environment/`의 기록과 `REPRODUCTION_GUIDE.md` 1절. 설치된 버전은 `package_meta/pip_freeze.txt` |',
         f'| conda·pip 캐시 | `.conda-pkgs/`, `.pip-cache/` | {mb(ROOT / ".conda-pkgs")} + {mb(ROOT / ".pip-cache")} | 내려받기 캐시 | 필요 없음 |',
         f'| 사전학습 가중치 | `.model-cache/` | {mb(ROOT / ".model-cache")} | 대용량 | TabICL 체크포인트는 배포 패키지 `SILSOK_SPECTRAL_DEPLOY`의 `checkpoints/`에 들어 있다. 아래 표 |',
         f'| 원본 데이터 v1 | 폴더 `{name(src["v1"]["root"])}` | – | 이미 따로 전달됨 | 해시는 `configs/data_sources.toml`의 `[v1.expected_sha256]`, 검증 `python scripts/verify_source.py --version v1` |',
         f'| 원본 데이터 v2 | 폴더 `{name(src["v2"]["root"])}` | – | 이미 따로 전달됨 | ZIP SHA-256 `{src["v2"]["expected_sha256"]["archive"]}`, 검증 `python scripts/verify_source.py --version v2` |',
         f'| Git 저장소 본체 | `.git/` | {mb(ROOT / ".git")} | 커밋 작성자 이메일(개인정보) | 이력은 `package_meta/git_log.txt`(이메일 제외) |',
         f'| 패키지 조립용 임시 폴더 | `dist/` | {mb(ROOT / "dist")} | 패키지 B·C의 내용과 같다 | `scripts/build_deploy_package.py`, `scripts/build_fusion_package.py` |',
         '| 파이썬 캐시, 임시 파일 | `__pycache__/` 등 | – | 실행 부산물 | 필요 없음 |', '',
         '## 사전학습 가중치 파일', '', '| 파일(.model-cache 기준) | 크기 | SHA-256 | 출처 |', '|---|---:|---|---|']
    for p in sorted((ROOT / '.model-cache').rglob('*')):
        if p.is_file() and not p.is_symlink() and p.stat().st_size > 5 * 2 ** 20:
            rel = p.relative_to(ROOT / '.model-cache').as_posix()
            origin = ('TabICL 공개 가중치(모델 카드 표기 BSD-3-Clause), https://huggingface.co/jingang/TabICL . 배포 패키지 C에 포함' if 'tabicl' in rel.lower()
                      else 'TabPFN v2 가중치(Phase 1 비교에만 사용, 배포 모델 아님)' if 'tabpfn' in rel.lower() else '라이브러리가 자동으로 받는 파일')
            L.append(f'| `{rel}` | {p.stat().st_size / 2 ** 20:,.0f} MB | `{pc.sha256(p)}` | {origin} |')
    L += ['', '## 배포 모델에 대하여', '',
          '배포 모델(전체 데이터 적합)의 설정·보정값·LightGBM Booster는 `reports/deploy_v1/package_artifacts/`에 있고, 실행 가능한 형태는 배포 패키지 C다. '
          'TabICL은 따로 학습된 가중치가 없다. 공개 체크포인트 + 학습 참조 데이터(`reports/deploy_v1/train_reference.csv`) + 설정으로 복원한다(`docs/DEPLOYMENT.md`).', '',
          '## 패키지에 넣은 파생 데이터', '',
          '`data/derived/v1`, `data/derived/v2`의 parquet는 원본 DB에서 뽑은 분석용 표다(원본 파일의 복사본이 아니다). 저장소에서는 Git 추적 대상이 아니지만 원본 없이도 결과를 다시 계산할 수 있도록 넣었다.']
    (stage / 'EXCLUDED_FILES.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pytest-log', default=str(ROOT / 'logs' / 'deploy' / 'pytest_final.log'))
    ap.add_argument('--verify-dir', required=True, help='연구 폴더 밖의 검증용 폴더')
    args = ap.parse_args()
    stage = pc.fresh_dir(pc.DIST / NAME)
    for p in collect_files():
        dst = stage / p.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    shutil.copy2(ROOT / 'docs' / 'package' / 'FINAL_README_START.md', stage / 'README_START.md')
    (stage / 'REPRODUCTION_GUIDE.md').write_text((ROOT / 'docs' / 'package' / 'REPRODUCTION_GUIDE.md').read_text(encoding='utf-8')
                                                 + (ROOT / 'docs' / 'package' / 'REPRODUCTION_GUIDE_PHASE2_DEPLOY.md').read_text(encoding='utf-8'), encoding='utf-8')
    meta = stage / 'package_meta'
    meta.mkdir()
    (meta / 'git_log.txt').write_text(run(['git', 'log', '--date=iso', '--format=%h | %ad | %s']) + '\n', encoding='utf-8')
    (meta / 'git_log_with_files.txt').write_text(run(['git', 'log', '--date=iso', '--stat', '--format=--- %h | %ad | %s']) + '\n', encoding='utf-8')
    head, status = run(['git', 'rev-parse', 'HEAD']), run(['git', 'status', '--short'])
    (meta / 'git_status.txt').write_text(f'HEAD {head}\nbranch {run(["git", "rev-parse", "--abbrev-ref", "HEAD"])}\n'
                                         f'작업 트리: {"깨끗함(커밋되지 않은 변경 없음)" if not status else "커밋되지 않은 변경 있음"}\n{status}\n', encoding='utf-8')
    (meta / 'pip_freeze.txt').write_text(run([sys.executable, '-m', 'pip', 'freeze']) + '\n', encoding='utf-8')
    env = {'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine(), 'git_head': head,
           'nvidia_smi': run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader']),
           'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    (meta / 'environment.json').write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding='utf-8')
    pl = Path(args.pytest_log)
    (meta / 'pytest_result.txt').write_text(pl.read_text(encoding='utf-8', errors='ignore') if pl.exists() else '테스트 로그 없음\n', encoding='utf-8')
    siblings = {}
    for n in ('SILSOK_SPECTRAL_DEPLOY', 'SILSOK_SPECTRAL_FUSION'):
        z = pc.DEST / f'{n}.zip'
        if z.exists():
            siblings[n] = {'file': z.name, 'bytes': z.stat().st_size, 'sha256': pc.sha256(z)}
    (meta / 'sibling_packages.json').write_text(json.dumps(siblings, ensure_ascii=False, indent=1), encoding='utf-8')
    excluded_md(stage)
    hits = pc.scan_secrets(stage)
    (meta / 'secret_scan.json').write_text(json.dumps({'patterns': list(pc.SECRET_PATTERNS), 'email_allowlist': sorted(pc.EMAIL_ALLOW), 'n_hits': len(hits),
                                                       'hits': hits[:200]}, ensure_ascii=False, indent=1), encoding='utf-8')
    if hits:
        print(json.dumps(hits[:30], ensure_ascii=False, indent=1))
        raise SystemExit('민감정보 패턴이 검출돼 ZIP을 만들지 않았다')
    missing = [r for r in REQUIRED if not (stage / r).is_file()]
    if missing:
        raise SystemExit(f'필수 파일이 없다: {missing}')
    man = pc.write_manifest(stage, NAME, {'git_head': head, 'working_tree_clean': not status, 'required': REQUIRED})
    z = pc.make_zip(stage, NAME)
    v = pc.verify_extracted(Path(z['zip']), Path(args.verify_dir))
    top = Path(v.pop('extracted_to'))
    report = {**z, 'zip': f'~/silsok-transfer/{NAME}.zip', 'manifest_files': man['n_files'], 'extract_check': v,
              'missing_required_after_extract': [r for r in REQUIRED if not (top / r).is_file()], 'secret_scan_hits': 0,
              'git_head': head, 'working_tree_clean': not status, 'verified_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    report['ok'] = v['ok'] and not report['missing_required_after_extract']
    (pc.DEST / 'FINAL_TRANSFER_VERIFICATION.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if not report['ok']:
        raise SystemExit('패키지 검증 실패')


if __name__ == '__main__':
    main()
