"""세 인수인계 패키지(DEPLOY, FUSION, FINAL_TRANSFER) 공용: 해시, MANIFEST, 민감정보 검사, ZIP 생성·검증."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'dist'
DEST = Path.home() / 'silsok-transfer'
SECRET_PATTERNS = {
    'private_key': r'-----BEGIN [A-Z ]*PRIVATE KEY-----', 'aws_key': r'AKIA[0-9A-Z]{16}', 'openai_like_key': r'\bsk-[A-Za-z0-9_\-]{20,}',
    'github_token': r'\bgh[pousr]_[A-Za-z0-9]{30,}', 'hf_token': r'\bhf_[A-Za-z0-9]{30,}', 'slack_token': r'\bxox[baprs]-[A-Za-z0-9\-]{10,}',
    'password_assignment': r'(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token)\b\s*[:=]\s*["\'][^"\']{6,}["\']',
    'email': r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}',
}
EMAIL_ALLOW = {'noreply@anthropic.com'}
TEXT_SUFFIX = {'.py', '.md', '.txt', '.csv', '.json', '.toml', '.log', '.sh', '.bat', '.yml', '.yaml', '.cfg', '.ini', ''}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fresh_dir(path: Path) -> Path:
    """dist/ 아래의 조립 폴더만 지우고 다시 만든다."""
    assert DIST in path.parents, path
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def scan_secrets(stage: Path, absolute_path_check: bool = False) -> list[dict]:
    hits = []
    for p in sorted(stage.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIX or p.stat().st_size > 30_000_000:
            continue
        text = p.read_text(encoding='utf-8', errors='ignore')
        for name, pat in SECRET_PATTERNS.items():
            for m in re.finditer(pat, text):
                if name == 'email' and (m.group(0) in EMAIL_ALLOW or m.group(0).endswith(('.png', '.pdf', '.csv', '.py'))):
                    continue
                hits.append({'file': str(p.relative_to(stage)), 'pattern': name, 'match': m.group(0)[:40]})
        if absolute_path_check and ('/' + 'home/' in text or 'C:' + '\\Users' in text):
            hits.append({'file': str(p.relative_to(stage)), 'pattern': 'absolute_path', 'match': ''})
    return hits


def write_manifest(stage: Path, name: str, extra: dict | None = None) -> dict:
    """MANIFEST.json(파일별 크기·SHA-256)과 SHA256SUMS.txt(sha256sum -c 형식)를 쓴다. 두 파일 자신은 목록에 넣지 않는다."""
    files = [{'path': p.relative_to(stage).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256(p)}
             for p in sorted(stage.rglob('*')) if p.is_file() and p.name not in ('MANIFEST.json', 'SHA256SUMS.txt')]
    man = {'package': name, 'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'n_files': len(files),
           'total_bytes': sum(f['bytes'] for f in files), **(extra or {}), 'files': files}
    (stage / 'MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding='utf-8')
    (stage / 'SHA256SUMS.txt').write_text(''.join(f"{f['sha256']}  {f['path']}\n" for f in files), encoding='utf-8')
    return man


def make_zip(stage: Path, name: str) -> dict:
    """<DEST>/<name>.zip 을 만들고 무결성을 검사한 뒤 .sha256 파일을 쓴다. ZIP 안의 최상위 폴더 이름은 <name>이다."""
    DEST.mkdir(parents=True, exist_ok=True)
    out = DEST / f'{name}.zip'
    tmp = out.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(stage.rglob('*')):
            if p.is_file():
                z.write(p, f'{name}/{p.relative_to(stage).as_posix()}')
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        n = len(z.namelist())
    if bad is not None:
        tmp.unlink()
        raise RuntimeError(f'ZIP 무결성 검사 실패: {bad}')
    tmp.replace(out)
    digest = sha256(out)
    (DEST / f'{name}.zip.sha256').write_text(f'{digest}  {name}.zip\n', encoding='utf-8')
    return {'zip': str(out), 'bytes': out.stat().st_size, 'sha256': digest, 'n_entries': n, 'testzip': 'ok'}


def verify_extracted(zip_path: Path, target: Path) -> dict:
    """ZIP을 target(연구 폴더 밖)에 풀고 MANIFEST의 모든 파일 해시를 대조한다."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(target)
    top = next(target.iterdir())
    man = json.loads((top / 'MANIFEST.json').read_text(encoding='utf-8'))
    missing = [f['path'] for f in man['files'] if not (top / f['path']).exists()]
    wrong = [f['path'] for f in man['files'] if (top / f['path']).exists() and sha256(top / f['path']) != f['sha256']]
    extra = sorted({p.relative_to(top).as_posix() for p in top.rglob('*') if p.is_file()} - {f['path'] for f in man['files']} - {'MANIFEST.json', 'SHA256SUMS.txt'})
    return {'extracted_to': str(top), 'n_files': man['n_files'], 'missing': missing, 'hash_mismatch': wrong, 'unlisted': extra,
            'ok': not missing and not wrong and not extra}
