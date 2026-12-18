"""인수인계 패키지 생성과 검증: ~/silsok-transfer/SILSOK_MODELING_TRANSFER.zip

담는 것: 저장소의 추적·미추적(무시 대상 제외) 파일 전부(문서, 소스, 스크립트, 테스트, 설정, Fold, 결과, 로그),
        파생 데이터(data/derived/**, 원본이 아닌 재생성 가능한 표), 패키지용 문서(README_START, REPRODUCTION_GUIDE, EXCLUDED_FILES),
        Git 이력·상태(문자열), 실행 환경 정보, 패키지 버전 목록, 테스트 실행 결과, FILE_MANIFEST.csv.
빼는 것: 가상환경(.env), 패키지·모델 가중치 캐시, 원본 데이터(이미 따로 전달됨), .git(작성자 이메일이 들어 있음), 파이썬 캐시.
        뺀 것의 목록·위치·해시·재확보 방법은 EXCLUDED_FILES.md에 적는다.
검증: 민감정보 패턴 검사 → ZIP 무결성 → 별도 임시 폴더에 풀기 → 파일 수·필수 문서·SHA-256 대조.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = Path.home() / 'silsok-transfer'
NAME = 'SILSOK_MODELING_TRANSFER'
REQUIRED = ['README_START.md', 'FILE_MANIFEST.csv', 'REPRODUCTION_GUIDE.md', 'EXCLUDED_FILES.md', 'docs/RESULTS_SUMMARY.md', 'docs/EXPERIMENT_LOG.md',
            'docs/REQUIREMENTS_AUDIT.md', 'docs/ORIGINAL_REQUIREMENTS.md', 'docs/MODEL_COMPARISON.md', 'docs/CALIBRATION_ANALYSIS.md',
            'docs/REPRODUCIBILITY_ANALYSIS.md', 'docs/GARMENT_EVALUATION.md', 'docs/DOMAIN_ADAPTATION.md', 'docs/XAI_ANALYSIS.md',
            'docs/FINAL_MODEL_RECOMMENDATION.md', 'docs/MULTIMODAL_INTEGRATION_GUIDE.md', 'docs/RESEARCH_WHITEPAPER_DRAFT.md',
            'docs/KNOWN_LIMITATIONS.md', 'docs/NEXT_ACTIONS.md', 'splits/folds_v1_master.csv', 'package_meta/git_log.txt',
            'package_meta/git_status.txt', 'package_meta/pip_freeze.txt', 'package_meta/environment.json', 'package_meta/pytest_result.txt']
SECRET_PATTERNS = {
    'private_key': r'-----BEGIN [A-Z ]*PRIVATE KEY-----', 'aws_key': r'AKIA[0-9A-Z]{16}', 'openai_like_key': r'\bsk-[A-Za-z0-9_\-]{20,}',
    'github_token': r'\bgh[pousr]_[A-Za-z0-9]{30,}', 'hf_token': r'\bhf_[A-Za-z0-9]{30,}', 'slack_token': r'\bxox[baprs]-[A-Za-z0-9\-]{10,}',
    'password_assignment': r'(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token)\b\s*[:=]\s*["\'][^"\']{6,}["\']',
    'email': r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}',
}
EMAIL_ALLOW = {'noreply@anthropic.com'}
TEXT_SUFFIX = {'.py', '.md', '.txt', '.csv', '.json', '.toml', '.log', '.sh', '.yml', '.yaml', '.cfg', '.ini', ''}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], cwd: Path = ROOT) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def du(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.exists() else 0


def collect_files() -> list[Path]:
    listed = run(['git', 'ls-files', '-co', '--exclude-standard', '-z']).split('\0')
    files = {ROOT / p for p in listed if p and (ROOT / p).is_file()}
    files |= {p for p in (ROOT / 'data' / 'derived').rglob('*') if p.is_file()}          # 파생 데이터(무시 대상이지만 패키지에는 넣는다)
    return sorted(p for p in files if '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.tmp'))


def excluded_md(staging: Path) -> None:
    import tomllib
    src = tomllib.loads((ROOT / 'configs' / 'data_sources.toml').read_text(encoding='utf-8'))
    L = ['# 패키지에서 뺀 것', '', '이 패키지는 분석·모델링 연구의 코드, 문서, 결과를 담는다. 아래는 용량·중복·개인정보 때문에 뺐다. 재확보·재현 방법을 함께 적는다.', '',
         '| 항목 | 워크스테이션의 위치 | 크기 | 뺀 이유 | 재확보·재현 방법 |', '|---|---|---:|---|---|']
    def mb(p): return f'{du(p) / 2 ** 20:,.0f} MB'
    L += [f'| Python 가상환경 | `~/silsok-analysis/.env/` | {mb(ROOT / ".env")} | 용량. 장비 의존 | `environment/`의 기록과 `REPRODUCTION_GUIDE.md` 1절로 다시 만든다. 설치된 버전은 `package_meta/pip_freeze.txt` |',
          f'| conda·pip 캐시 | `~/silsok-analysis/.conda-pkgs/`, `.pip-cache/` | {mb(ROOT / ".conda-pkgs")} + {mb(ROOT / ".pip-cache")} | 내려받기 캐시 | 필요 없음 |',
          f'| 사전학습 모델 가중치 | `~/silsok-analysis/.model-cache/` | {mb(ROOT / ".model-cache")} | 대용량. 공개 배포처에서 다시 받는다 | 아래 표 |',
          '| 원본 데이터 v1 | `' + src['v1']['root'] + '` | – | 이미 `SILSOK_ANALYSIS_TRANSFER.zip`으로 전달됨 | 해시는 `configs/data_sources.toml`의 `[v1.expected_sha256]`, 검증은 `python scripts/verify_source.py --version v1` |',
          '| 원본 데이터 v2 | `' + src['v2']['root'] + '` | – | 이미 `SILSOK_COMPLETE.zip`으로 전달됨 | ZIP SHA-256 `' + src['v2']['expected_sha256']['archive'] + '`, 검증은 `python scripts/verify_source.py --version v2` |',
          f'| Git 저장소 본체 | `~/silsok-analysis/.git/` | {mb(ROOT / ".git")} | 커밋 작성자 이메일(개인정보)이 들어 있다 | 이력은 `package_meta/git_log.txt`(이메일 제외), 상태는 `package_meta/git_status.txt`. 전체 이력이 필요하면 워크스테이션에서 직접 본다 |',
          '| 파이썬 캐시, 임시 파일 | `__pycache__/`, `.pytest_cache/`, `logs/catboost_info/` | – | 실행 부산물 | 필요 없음 |', '',
          '## 사전학습 가중치 파일', '', '| 파일(.model-cache 기준) | 크기 | SHA-256 | 출처·라이선스 |', '|---|---:|---|---|']
    for p in sorted((ROOT / '.model-cache').rglob('*')):
        if p.is_file() and not p.is_symlink() and p.stat().st_size > 5 * 2 ** 20:
            rel = p.relative_to(ROOT / '.model-cache').as_posix()
            origin = ('TabICL 공개 가중치(BSD-3). `TabICLClassifier(allow_auto_download=True)`가 처음 실행 때 받는다' if 'tabicl' in rel.lower()
                      else 'TabPFN v2 가중치(로그인 없이 받는 버전, D-025). `TabPFNClassifier.create_default_for_version(ModelVersion.V2)`가 받는다' if 'tabpfn' in rel.lower()
                      else '라이브러리가 자동으로 받는 파일')
            L.append(f'| `{rel}` | {p.stat().st_size / 2 ** 20:,.0f} MB | `{sha256(p)}` | {origin} |')
    L += ['', '## 최종 모델 가중치에 대하여', '',
          '따로 저장한 "최종 모델 파일"은 없다. 최종 독립 평가가 없어 확정 모델을 정하지 않았기 때문이다(`docs/FINAL_MODEL_RECOMMENDATION.md`). '
          '잠정 추천 설정은 설정 파일과 스크립트로 다시 적합할 수 있다(원단 1,678개 기준 수 초~수 분). TabICL·TabPFN은 추론 때 학습 데이터 전체를 문맥으로 쓰므로 '
          '배포물은 "공개 가중치 + 학습 데이터(`data/derived/v1/samples.parquet`) + 전처리 설정"이다. 별도 배포용 패키지는 만들지 않았다.', '',
          '## 패키지에 넣은 파생 데이터', '',
          '`data/derived/v1`, `data/derived/v2`의 parquet는 원본 DB에서 뽑은 분석용 표다(원본 파일의 복사본이 아니다). 저장소에서는 Git 추적 대상이 아니지만, 원본 없이도 결과를 다시 계산할 수 있도록 이 패키지에는 넣었다.']
    (staging / 'EXCLUDED_FILES.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


def scan_secrets(staging: Path) -> list[dict]:
    hits = []
    for p in staging.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIX or p.stat().st_size > 30 * 2 ** 20:
            continue
        try:
            text = p.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            continue
        for name, pat in SECRET_PATTERNS.items():
            for m in re.finditer(pat, text):
                if name == 'email' and (m.group(0).lower() in EMAIL_ALLOW or m.group(0).lower().endswith(('.png', '.pdf', '.csv', '.json'))):
                    continue
                hits.append({'file': p.relative_to(staging).as_posix(), 'pattern': name, 'match_prefix': m.group(0)[:6] + '…'})
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pytest-log', default=str(ROOT / 'logs' / 'pytest_final.log'))
    ap.add_argument('--verify-dir', default='/tmp/claude-1000/s/366017400084/scratchpad/package_verify')
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    staging = DEST / '_staging' / NAME
    if staging.parent.exists():
        shutil.rmtree(staging.parent)                    # 이 스크립트가 만든 임시 폴더만 지운다
    staging.mkdir(parents=True)

    files = collect_files()
    for p in files:
        dst = staging / p.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    for name in ('README_START.md', 'REPRODUCTION_GUIDE.md'):
        shutil.copy2(ROOT / 'docs' / 'package' / name, staging / name)
    meta = staging / 'package_meta'
    meta.mkdir()
    (meta / 'git_log.txt').write_text(run(['git', 'log', '--date=iso', '--format=%h | %ad | %s']) + '\n', encoding='utf-8')
    (meta / 'git_log_with_files.txt').write_text(run(['git', 'log', '--date=iso', '--stat', '--format=--- %h | %ad | %s']) + '\n', encoding='utf-8')
    head = run(['git', 'rev-parse', 'HEAD'])
    status = run(['git', 'status', '--short'])
    (meta / 'git_status.txt').write_text(f'HEAD {head}\nbranch {run(["git", "rev-parse", "--abbrev-ref", "HEAD"])}\n'
                                         f'작업 트리: {"깨끗함(커밋되지 않은 변경 없음)" if not status else "커밋되지 않은 변경 있음"}\n{status}\n', encoding='utf-8')
    (meta / 'pip_freeze.txt').write_text(run([sys.executable, '-m', 'pip', 'freeze']) + '\n', encoding='utf-8')
    env = {'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine(),
           'cpu_count': __import__('os').cpu_count(), 'nvidia_smi': run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader']),
           'mem_total_gib': round(int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemTotal')).split()[1]) / 2 ** 20, 1),
           'git_head': head, 'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    try:
        import torch
        env['torch'], env['torch_cuda'] = torch.__version__, torch.version.cuda
    except Exception:
        pass
    (meta / 'environment.json').write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding='utf-8')
    pl = Path(args.pytest_log)
    (meta / 'pytest_result.txt').write_text(pl.read_text(encoding='utf-8', errors='ignore') if pl.exists() else '테스트 로그 없음\n', encoding='utf-8')
    excluded_md(staging)

    hits = scan_secrets(staging)
    (meta / 'secret_scan.json').write_text(json.dumps({'patterns': list(SECRET_PATTERNS), 'email_allowlist': sorted(EMAIL_ALLOW), 'n_hits': len(hits), 'hits': hits[:200]},
                                                      ensure_ascii=False, indent=1), encoding='utf-8')
    if hits:
        print('민감정보 패턴 검출:', json.dumps(hits[:30], ensure_ascii=False, indent=1))
        raise SystemExit('민감정보 패턴이 검출돼 ZIP을 만들지 않았다. 원인을 확인한다.')

    packed = sorted(p for p in staging.rglob('*') if p.is_file())
    with (staging / 'FILE_MANIFEST.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['relative_path', 'size_bytes', 'sha256'])
        for p in packed:
            w.writerow([p.relative_to(staging).as_posix(), p.stat().st_size, sha256(p)])
    zpath = DEST / f'{NAME}.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(p for p in staging.rglob('*') if p.is_file()):
            z.write(p, (Path(NAME) / p.relative_to(staging)).as_posix())
    zsha = sha256(zpath)
    (DEST / f'{NAME}.zip.sha256').write_text(f'{zsha}  {NAME}.zip\n', encoding='utf-8')

    # ---- 검증: 별도 임시 폴더에 풀어 대조
    vdir = Path(args.verify_dir)
    if vdir.exists():
        shutil.rmtree(vdir)
    vdir.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        names = [n for n in z.namelist() if not n.endswith('/')]
        z.extractall(vdir)
    root = vdir / NAME
    with (root / 'FILE_MANIFEST.csv').open(encoding='utf-8', newline='') as f:
        records = list(csv.DictReader(f))
    mismatch = [r['relative_path'] for r in records if not (root / r['relative_path']).is_file()
                or (root / r['relative_path']).stat().st_size != int(r['size_bytes']) or sha256(root / r['relative_path']) != r['sha256']]
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    extra = sorted(on_disk - {r['relative_path'] for r in records} - {'FILE_MANIFEST.csv'})
    missing_required = [r for r in REQUIRED if not (root / r).is_file()]
    report = {'zip_path': str(zpath), 'zip_bytes': zpath.stat().st_size, 'zip_sha256': zsha, 'testzip_first_bad_file': bad,
              'files_in_zip': len(names), 'manifest_records': len(records), 'files_extracted': len(on_disk),
              'hash_or_size_mismatch': mismatch, 'files_not_in_manifest': extra, 'missing_required_files': missing_required,
              'secret_scan_hits': len(hits), 'git_head': head, 'working_tree_clean': not status,
              'verified_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'verify_dir': str(vdir),
              'ok': bad is None and not mismatch and not extra and not missing_required and len(names) == len(records) + 1}
    (DEST / 'PACKAGE_VERIFICATION.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    shutil.rmtree(staging.parent)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if not report['ok']:
        raise SystemExit('패키지 검증 실패')


if __name__ == '__main__':
    main()
