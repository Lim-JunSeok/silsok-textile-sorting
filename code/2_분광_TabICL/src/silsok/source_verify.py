"""원본 이전 패키지의 읽기 전용 검증.

패키지의 docs/verify_package.py와 달리 파일명을 Unicode NFC로 정규화해 비교한다.
(ZIP·manifest에는 NFD로, 압축 해제된 디스크에는 NFC로 기록된 한글 파일명이 있다.)
정규화 뒤 서로 다른 파일이 같은 이름이 되는 충돌도 검사한다. 원본은 수정하지 않는다.
표준 라이브러리만 사용한다.
"""
from __future__ import annotations

import csv
import hashlib
import os
import json
import sqlite3
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import config


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def nfc(text: str) -> str:
    return unicodedata.normalize('NFC', text)


class PendingWalError(RuntimeError):
    """원본 DB 옆에 아직 본체에 합쳐지지 않은 WAL이 있다."""


def wal_state(db_path: Path) -> dict:
    """원본 DB 옆의 -wal/-shm 부속 파일 상태. 파일을 열거나 만들지 않고 크기만 본다."""
    wal, shm = Path(str(db_path) + '-wal'), Path(str(db_path) + '-shm')
    return {'wal_exists': wal.exists(), 'wal_bytes': wal.stat().st_size if wal.exists() else 0, 'shm_exists': shm.exists()}


def consistent_snapshot(db_path: Path, snapshot_dir: Path) -> Path:
    """WAL에 유효 데이터가 남아 있는 DB를 원본을 건드리지 않고 읽기 위한 사본을 만든다.
    DB 본체와 -wal을 저장소 안(snapshot_dir)으로 복사한 뒤 사본에서 체크포인트한다. 원본 폴더에는 쓰지 않는다."""
    import shutil
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    dst = snapshot_dir / db_path.name
    shutil.copy2(db_path, dst)
    wal = Path(str(db_path) + '-wal')
    if wal.exists():
        shutil.copy2(wal, Path(str(dst) + '-wal'))
    con = sqlite3.connect(dst)
    con.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    con.close()
    return dst


def open_readonly(db_path: Path, snapshot_dir: Path | None = None) -> sqlite3.Connection:
    """정적 스냅샷 전용. 실행 중인 계측 DB에는 immutable=1을 쓰지 않는다.

    `mode=ro&immutable=1`은 원본 옆에 -wal/-shm을 만들지 않지만, 남아 있는 WAL의 내용도 읽지 않는다. 그래서 열기 전에
    -wal 크기를 확인한다. 비어 있지 않으면 기록이 빠질 수 있으므로, snapshot_dir(저장소 안)을 받았을 때만 사본을 만들어
    그 사본을 열고, 아니면 멈춘다(D-045)."""
    state = wal_state(db_path)
    if state['wal_bytes'] > 0:
        if snapshot_dir is None:
            raise PendingWalError(f'{db_path.name} 옆에 비어 있지 않은 -wal({state["wal_bytes"]}바이트)이 있다. '
                                  'immutable로 열면 그 내용이 빠진다. consistent_snapshot()으로 사본을 만들어 읽는다.')
        db_path = consistent_snapshot(db_path, snapshot_dir)
    con = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    con.execute('PRAGMA query_only=ON')
    return con


def directory_fingerprint(root: Path) -> dict:
    """폴더 안 모든 파일의 (상대 경로, 크기, 수정 시각 ns). 읽기 작업 전후로 비교해 원본 폴더에 쓰기가 없었는지 본다."""
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob('*')) if p.is_file()}


def _collisions(paths: list[str], key) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for p in paths:
        groups.setdefault(key(p), []).append(p)
    return [sorted(v) for v in groups.values() if len(v) > 1]


def check_manifest(root: Path, manifest_name: str | None, manifest_path: Path | None = None,
                   exclude_dirs: tuple[str, ...] = ()) -> dict:
    """manifest_path를 주면 패키지 밖(저장소)의 manifest로 대조한다. exclude_dirs는 root 안에 놓인 다른 등록 버전의 폴더로,
    이 버전의 파일 목록에서 뺀다(그 폴더는 자기 버전의 manifest로 따로 검증한다)."""
    with (manifest_path or (root / manifest_name)).open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    manifest_paths = [r['relative_path'] for r in records]
    disk_paths = sorted(q for q in (p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file())
                        if not any(q == d or q.startswith(d + '/') for d in exclude_dirs))
    disk_by_nfc = {nfc(p): p for p in disk_paths}

    missing, mismatched, source_mismatch, unsafe, name_form_diff = [], [], [], [], []
    for r in records:
        rel = r['relative_path']
        if rel.startswith('/') or '..' in Path(rel).parts:
            unsafe.append(rel)
            continue
        actual = disk_by_nfc.get(nfc(rel))
        if actual is None:
            missing.append(rel)
            continue
        if actual != rel:
            name_form_diff.append({'manifest_nfc': nfc(rel), 'manifest_is_nfc': nfc(rel) == rel,
                                   'disk_is_nfc': nfc(actual) == actual})
        path = root / actual
        if path.stat().st_size != int(r['size_bytes']) or sha256_file(path) != r['sha256']:
            mismatched.append(rel)
        if r.get('source_sha256') and r['source_sha256'] != r['sha256']:
            source_mismatch.append(rel)
    recorded_nfc = {nfc(p) for p in manifest_paths}
    extra = sorted(p for p in disk_by_nfc if p not in recorded_nfc and p != manifest_name)
    name_form_diff.sort(key=lambda d: d['manifest_nfc'])
    return {
        'records': len(records),
        'disk_files': len(disk_paths),
        'missing': missing,
        'size_or_hash_mismatch': mismatched,
        'source_copy_hash_mismatch': source_mismatch,
        'unsafe_paths': unsafe,
        'extra_files_on_disk': extra,
        'filename_normalization_differences': name_form_diff,
        'nfc_collisions_manifest': _collisions(manifest_paths, nfc),
        'nfc_collisions_disk': _collisions(disk_paths, nfc),
        'casefold_collisions_manifest': _collisions(manifest_paths, lambda p: nfc(p).casefold()),
        'casefold_collisions_disk': _collisions(disk_paths, lambda p: nfc(p).casefold()),
    }


def check_database(db_path: Path) -> dict:
    con = open_readonly(db_path)
    one = lambda sql: con.execute(sql).fetchone()[0]
    out = {
        'integrity_check': [r[0] for r in con.execute('PRAGMA integrity_check')],
        'foreign_key_errors': len(con.execute('PRAGMA foreign_key_check').fetchall()),
        'dataset': [list(r) for r in con.execute('SELECT mode,schema_version FROM dataset')],
        'task_states': dict(con.execute('SELECT status,COUNT(*) FROM tasks GROUP BY status')),
        'samples': one('SELECT COUNT(*) FROM samples'),
        'groups': one('SELECT COUNT(DISTINCT group_id) FROM samples'),
        'runs_total': one('SELECT COUNT(*) FROM runs'),
        'frames_total': one('SELECT COUNT(*) FROM frames'),
        'calibrations': one('SELECT COUNT(*) FROM calibrations'),
        'sessions': one('SELECT COUNT(*) FROM sessions'),
        'valid_sample_runs': one("SELECT COUNT(*) FROM runs WHERE valid=1 AND kind='SAMPLE' "
                                 "AND experiment_mode='PRODUCTION' AND status='complete'"),
        'valid_sample_frames': one("SELECT COUNT(*) FROM frames f JOIN runs r ON r.id=f.run_id WHERE r.valid=1 "
                                   "AND r.kind='SAMPLE' AND r.experiment_mode='PRODUCTION' AND r.status='complete'"),
        'representative_link_errors': one(
            """SELECT COUNT(*) FROM tasks t LEFT JOIN runs r ON r.id=t.representative_run_id
               WHERE r.id IS NULL OR r.task_id<>t.id OR r.valid<>1 OR r.kind<>'SAMPLE'
               OR r.status<>'complete' OR r.experiment_mode<>'PRODUCTION'"""),
        'representative_repeat_distribution': [list(r) for r in con.execute(
            """SELECT n,COUNT(*) FROM (SELECT t.id,COUNT(f.number) n FROM tasks t LEFT JOIN frames f
               ON f.run_id=t.representative_run_id GROUP BY t.id) GROUP BY n""")],
        'representative_frames': one('SELECT COUNT(*) FROM frames f JOIN tasks t ON t.representative_run_id=f.run_id'),
        'representative_frames_without_correction': one(
            """SELECT COUNT(*) FROM frames f JOIN tasks t ON t.representative_run_id=f.run_id
               LEFT JOIN corrections c ON c.run_id=f.run_id AND c.number=f.number WHERE c.run_id IS NULL"""),
        'groups_with_multiple_calibrations': one(
            """SELECT COUNT(*) FROM (SELECT s.group_id FROM tasks t JOIN samples s ON s.sample_id=t.sample_id
               JOIN runs r ON r.id=t.representative_run_id GROUP BY s.group_id
               HAVING COUNT(DISTINCT r.calibration_id)>1)"""),
        'duplicate_physical_ids': one('SELECT COUNT(*) FROM (SELECT physical_id FROM samples GROUP BY physical_id HAVING COUNT(*)>1)'),
        'tasks_per_sample_distribution': [list(r) for r in con.execute(
            'SELECT n,COUNT(*) FROM (SELECT COUNT(*) n FROM tasks GROUP BY sample_id) GROUP BY n')],
    }
    bad_channels = 0
    for (payload,) in con.execute('SELECT f.payload FROM frames f JOIN tasks t ON t.representative_run_id=f.run_id'):
        p = json.loads(payload)
        if len(p.get('raw', [])) != 18 or len(p.get('calibrated', [])) != 18 or p.get('status') != 'ok':
            bad_channels += 1
    out['representative_frames_bad_payload'] = bad_channels
    content = con.execute('SELECT content FROM imports ORDER BY created').fetchall()
    out['imports_rows'] = len(content)
    out['imports_content_sha256'] = hashlib.sha256(content[0][0]).hexdigest() if len(content) == 1 else None
    out['imports_content_sha256_all'] = [hashlib.sha256(c[0]).hexdigest() for c in content]
    out['valid_preliminary_sample_runs'] = [list(r) for r in con.execute(
        """SELECT r.id, r.label, r.calibration_id, r.created,
                  (SELECT COUNT(*) FROM frames f WHERE f.run_id = r.id),
                  (SELECT COUNT(*) FROM corrections c WHERE c.run_id = r.id)
           FROM runs r WHERE r.kind='SAMPLE' AND r.experiment_mode='PRELIMINARY' AND r.valid=1 AND r.status='complete'
           ORDER BY r.created""")]
    con.close()
    return out


def _table_digest(con: sqlite3.Connection, sql: str) -> str:
    h = hashlib.sha256()
    for row in con.execute(sql):
        h.update(repr(row).encode('utf-8'))
    return h.hexdigest()


# 이전 버전의 시료(samples.ordinal <= n)에 속한 기록이 새 스냅샷에서도 같은지 보는 질의
_PREVIOUS_RECORD_SQL = {
    'samples': 'SELECT sample_id, physical_id, group_id, fabric, color, ordinal, product_name FROM samples WHERE ordinal <= {n} ORDER BY sample_id',
    'tasks': """SELECT t.id, t.sample_id, t.position, t.face, t.status, t.representative_run_id, t.ordinal FROM tasks t
                JOIN samples s ON s.sample_id = t.sample_id WHERE s.ordinal <= {n} ORDER BY t.id""",
    'representative_runs': """SELECT r.id, r.kind, r.experiment_mode, r.status, r.valid, r.calibration_id, r.task_id, r.created, r.qc,
                              r.actual_conditions, r.attempt FROM runs r JOIN tasks t ON t.representative_run_id = r.id
                              JOIN samples s ON s.sample_id = t.sample_id WHERE s.ordinal <= {n} ORDER BY r.id""",
    'representative_frames': """SELECT f.run_id, f.number, f.payload FROM frames f JOIN tasks t ON t.representative_run_id = f.run_id
                                JOIN samples s ON s.sample_id = t.sample_id WHERE s.ordinal <= {n} ORDER BY f.run_id, f.number""",
    'representative_corrections': """SELECT c.run_id, c.number, c.raw, c.cal FROM corrections c JOIN tasks t ON t.representative_run_id = c.run_id
                                     JOIN samples s ON s.sample_id = t.sample_id WHERE s.ordinal <= {n} ORDER BY c.run_id, c.number""",
}


def check_extends(db_path: Path, previous_db_path: Path, n_previous_samples: int) -> dict:
    """새 스냅샷이 이전 버전의 시료·Task·대표 Run·프레임·보정값을 그대로 포함하는지 확인한다(둘 다 읽기 전용)."""
    new, old = open_readonly(db_path), open_readonly(previous_db_path)
    out = {}
    for name, sql in _PREVIOUS_RECORD_SQL.items():
        q = sql.format(n=int(n_previous_samples))
        a, b = _table_digest(old, q), _table_digest(new, q)
        out[name] = {'identical': a == b, 'digest_previous': a[:16], 'digest_new': b[:16]}
    out['previous_sample_count'] = old.execute('SELECT COUNT(*) FROM samples').fetchone()[0]
    new.close()
    old.close()
    return out


def check_csv_rows(csv_dir: Path, expected: dict) -> dict:
    out = {}
    for name in sorted(expected):
        with (csv_dir / name).open(encoding='utf-8-sig', newline='') as f:
            out[name] = sum(1 for _ in csv.DictReader(f))
    return out


def count_unevaluated_snr(csv_dir: Path) -> dict:
    """대표 Run x 채널 중 SNR 공란 수. 공란은 '미평가'이며 0이나 완벽한 안정성이 아니다."""
    counts = Counter()
    with (csv_dir / 'task_features.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            for basis in ('raw', 'cal'):
                counts[basis] += sum(row[f'{basis}_snr_rep_{w}'] == '' for w in config.WAVELENGTHS)
    return dict(counts)


def verify_source(version: str = 'v1') -> dict:
    cfg = config.source_config(version)
    root = config.source_root(version)
    files = {k: root / v for k, v in cfg['files'].items()}
    exp = cfg['expected_counts']
    errors: list[str] = []

    def require(ok: bool, message: str) -> None:
        if not ok:
            errors.append(message)

    # manifest가 패키지 안에 없으면(v2) 저장소에 둔 manifest(받은 ZIP에서 만든 것)를 쓴다.
    repo_manifest = config.PROJECT_ROOT / cfg['manifest_in_repo'] if 'manifest_in_repo' in cfg else None
    manifest_file = repo_manifest or files['manifest']
    hashes = {'manifest': sha256_file(manifest_file), 'sqlite': sha256_file(files['sqlite']), 'excel': sha256_file(files['excel'])}
    for k, v in hashes.items():
        require(v == cfg['expected_sha256'][k], f'고정 해시 불일치: {k}')
    if 'archive' in cfg:                                    # 받은 ZIP의 해시도 대조한다
        # 다른 워크스테이션: <env_override>_ARCHIVE 환경변수(예: SILSOK_SOURCE_V2_ARCHIVE)로 ZIP 경로를 바꾼다
        archive = Path(os.environ.get(cfg.get('env_override', '') + '_ARCHIVE', cfg['archive']))
        hashes['archive'] = sha256_file(archive) if archive.is_file() else None
        require(hashes['archive'] == cfg['expected_sha256']['archive'], 'ZIP 해시 불일치 또는 ZIP 없음')

    # 이 버전의 폴더 안에 놓인 다른 등록 버전의 폴더는 이 버전의 파일로 세지 않는다.
    nested = []
    for other in config.load_sources():
        if other == version:
            continue
        other_root = config.source_root(other)
        if other_root != root and root in other_root.parents:
            nested.append(other_root.relative_to(root).as_posix())
    manifest = check_manifest(root, cfg['files'].get('manifest'), repo_manifest, tuple(nested))
    manifest['nested_version_roots_excluded'] = nested
    # 사용자가 이 폴더 안에 둔 "등록된 ZIP의 사본"은 이 버전의 파일로 세지 않는다. 이름이 아니라 SHA-256이 등록된
    # 아카이브 해시와 같을 때만 뺀다(파일은 옮기거나 지우지 않는다, D-045).
    known_archives = {c['expected_sha256']['archive']: v for v, c in config.load_sources().items()
                      if 'archive' in c.get('expected_sha256', {})}
    copies = [{'path': q, 'registered_archive_of': known_archives[h]} for q in manifest['extra_files_on_disk']
              if q.lower().endswith('.zip') and (h := sha256_file(root / q)) in known_archives]
    manifest['registered_archive_copies_excluded'] = copies
    manifest['extra_files_on_disk'] = [q for q in manifest['extra_files_on_disk'] if q not in {c['path'] for c in copies}]
    manifest['wal_state'] = wal_state(files['sqlite'])
    require(manifest['wal_state']['wal_bytes'] == 0, '원본 DB 옆에 비어 있지 않은 -wal이 있다(스냅샷이 닫히지 않았거나 다른 프로그램이 연 흔적)')
    require(manifest['records'] == exp['manifest_files'], 'manifest 레코드 수')
    for key in ('missing', 'size_or_hash_mismatch', 'source_copy_hash_mismatch', 'unsafe_paths',
                'extra_files_on_disk', 'nfc_collisions_manifest', 'nfc_collisions_disk',
                'casefold_collisions_manifest', 'casefold_collisions_disk'):
        require(not manifest[key], f'manifest 검사 실패: {key} ({len(manifest[key])}건)')

    db = check_database(files['sqlite'])
    require(db['integrity_check'] == ['ok'], 'SQLite integrity_check')
    require(db['foreign_key_errors'] == 0, 'SQLite 외래 키')
    require(db['dataset'] == [['REAL', 4]], 'dataset mode/schema')
    require(db['task_states'] == {'complete': exp['tasks_complete']}, '완료 Task 수')
    for key in ('samples', 'groups', 'runs_total', 'frames_total', 'calibrations', 'sessions',
                'valid_sample_runs', 'valid_sample_frames', 'representative_frames'):
        require(db[key] == exp[key], f'DB 건수 불일치: {key}={db[key]} (기대 {exp[key]})')
    require(db['representative_link_errors'] == 0, '대표 Run 연결')
    require(db['representative_repeat_distribution'] == [[3, exp['samples']]], '대표 Run 반복 수')
    require(db['representative_frames_without_correction'] == 0, '대표 프레임 보정값 누락')
    require(db['representative_frames_bad_payload'] == 0, '대표 프레임 payload(18채널/status)')
    require(db['groups_with_multiple_calibrations'] == 0, 'MASTER가 여러 Calibration에 걸침(문서와 다름)')
    require(db['duplicate_physical_ids'] == 0, '수기번호 중복')
    require(db['tasks_per_sample_distribution'] == [[1, exp['samples']]], '시료당 Task 수')
    if 'expected_imports_sha256' in cfg:                    # 여러 번 가져온 스냅샷: 가져온 순서대로 대조
        require(db['imports_content_sha256_all'] == list(cfg['expected_imports_sha256']), 'DB imports.content 해시 목록 불일치')
        require(hashes['excel'] in db['imports_content_sha256_all'], 'Excel과 DB imports.content 바이트 불일치')
    else:
        require(db['imports_content_sha256'] == hashes['excel'], 'Excel과 DB imports.content 바이트 불일치')
    extends = None
    if 'extends' in cfg:
        prev = cfg['extends']
        extends = check_extends(files['sqlite'], config.source_file(prev, 'sqlite'),
                                config.source_config(prev)['expected_counts']['samples'])
        extends['previous_version'] = prev
        for name in _PREVIOUS_RECORD_SQL:
            require(extends[name]['identical'], f'이전 버전({prev}) 기록과 다름: {name}')
    if 'preliminary_sample_runs' in exp:
        runs = db['valid_preliminary_sample_runs']
        require(len(runs) == exp['preliminary_sample_runs'], f'유효 예비실험 SAMPLE Run 수 {len(runs)}')
        require(all(r[4] == 3 and r[5] == 3 for r in runs), '예비실험 Run의 프레임·보정값 수')

    csv_rows = check_csv_rows(files['csv_dir'], cfg['expected_csv_rows'])
    for name, n in cfg['expected_csv_rows'].items():
        require(csv_rows[name] == n, f'CSV 행 수 불일치: {name}={csv_rows[name]} (기대 {n})')
    snr = count_unevaluated_snr(files['csv_dir'])
    require(snr == {'raw': exp['snr_unevaluated_run_channels'], 'cal': exp['snr_unevaluated_run_channels']},
            f'SNR 미평가 채널 수: {snr}')

    return {
        'ok': not errors,
        'version': version,
        'checked_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source_root': str(root),
        'sha256': hashes,
        'manifest': manifest,
        'database': db,
        'extends': extends,
        'csv_rows': csv_rows,
        'snr_unevaluated_run_channels': snr,
        'errors': errors,
        'limits': [
            '바이트·건수·연결 정합성 검사이며 광학 정확도나 정답 라벨의 참값을 인증하지 않는다.',
            'v1: ZIP 자체의 해시는 대조할 기록(archive_receipt.json)이 패키지에 없어 검사하지 않는다. '
            'v2: 패키지 안에 manifest가 없어, 받은 ZIP에서 만든 manifest와 ZIP 해시를 저장소에 고정해 대조한다.',
        ],
    }
