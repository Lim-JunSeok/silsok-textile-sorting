"""모델링용 데이터셋 구축 (원본 읽기 전용 -> data/derived/<버전>/).

산출물
  samples.parquet  시료(COLOR_ID)당 1행: 식별자, 정답, 배치 정보, Excel 메타, 분광 3종(raw/cal/refl) x 18채널
  repeats.parquet  대표 Run의 반복 프레임당 1행(시료당 3행): 같은 분광 3종
  qc.parquet       시료당 1행: 반복성·포화·Drift 통계. 미평가(SNR/CV 공란)는 NaN으로 보존
  dataset_manifest.json  입력 해시, 선택 조건, 제외 건수, 검증 결과, 산출물 해시, 한계

대표 Run은 tasks.representative_run_id로만 선택한다. 분광 평균은 DB의 프레임에서 직접 다시 계산하고
계측 프로그램이 내보낸 task_features.csv와 대조한다.
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from . import config
from .source_verify import open_readonly, sha256_file, verify_source

W = config.WAVELENGTHS
KST = timezone(timedelta(hours=9))

REPRESENTATIVE_SQL = """
SELECT t.id AS task_id, t.sample_id, t.position, t.face, t.ordinal AS task_ordinal,
       t.representative_run_id, s.physical_id, s.group_id, s.fabric, s.product_name,
       r.calibration_id, r.session_id, r.boot_id, r.preset_id, r.operator,
       r.created AS run_created_utc, r.ended AS run_ended_utc, r.attempt, r.qc, r.actual_conditions
FROM tasks t
JOIN samples s ON s.sample_id = t.sample_id
JOIN runs r ON r.id = t.representative_run_id
WHERE r.task_id = t.id AND r.valid = 1 AND r.kind = 'SAMPLE'
  AND r.experiment_mode = 'PRODUCTION' AND r.status = 'complete'
ORDER BY t.ordinal
"""

FRAME_SQL = """
SELECT f.run_id, f.number, f.created, f.payload, c.raw AS refl_raw, c.cal AS refl_cal
FROM frames f
JOIN tasks t ON t.representative_run_id = f.run_id
JOIN corrections c ON c.run_id = f.run_id AND c.number = f.number
ORDER BY t.ordinal, f.number
"""

QC_PREFIXES = ['raw_sd', 'raw_snr_rep', 'raw_cv', 'cal_sd', 'cal_snr_rep', 'cal_cv', 'saturation_percent',
               'white_drift_percent', 'white_drift_raw_percent', 'white_drift_cal_percent']


def read_sheet(path: Path, sheet: str) -> pd.DataFrame:
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[sheet]
    rows = [r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]
    keep = [i for i, h in enumerate(rows[0]) if h is not None]
    return pd.DataFrame([[r[i] for i in keep] for r in rows[1:]], columns=[rows[0][i] for i in keep])


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(f'데이터셋 구축 검증 실패: {message}')


def _content_hash(df: pd.DataFrame) -> str:
    """파일 형식과 무관한 내용 해시(컬럼 순서·행 순서 포함)."""
    text = df.to_csv(index=False, float_format='%.17g', lineterminator='\n')
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def load_labels(excel_path: Path) -> pd.DataFrame:
    color = read_sheet(excel_path, 'COLOR_ID')
    master = read_sheet(excel_path, 'MASTER_ID')
    for c in ('COLOR_ID', 'MASTER ID', '수기번호'):
        color[c] = color[c].astype(str)
    master['MASTER ID'] = master['MASTER ID'].astype(str)
    out = pd.DataFrame({
        'sample_id': color['COLOR_ID'],
        'excel_group_id': color['MASTER ID'],
        'excel_physical_id': color['수기번호'],
        'excel_product_name': color['제품명'].astype(str),
        'label_minor5_ko': color['소분류 (5종)'].astype(str),
        'excel_major3_ko': color['학습 라벨 (대분류 3종)'].astype(str),
        'meta_cotton_pct': pd.to_numeric(color['면 (%)']),
        'meta_polyester_pct': pd.to_numeric(color['폴리 (%)']),
        'meta_nylon_pct': pd.to_numeric(color['나일론 (%)']),
        'meta_weave': color['조직'].astype(str),
        'meta_coating': color['코팅 여부'].astype(str),
        'meta_photo_brightness_L': pd.to_numeric(color['밝기 L']),
        'meta_fabric_no': color['원단 번호'].astype(str),
        'meta_color_no': color['색 번호'].astype(str),
    })
    m = master.rename(columns={'MASTER ID': 'excel_group_id'})
    m = pd.DataFrame({
        'excel_group_id': m['excel_group_id'],
        'master_minor5_ko': m['소분류 (5종)'].astype(str),
        'master_major3_ko': m['대분류 (3종)'].astype(str),
        'master_cotton_pct': pd.to_numeric(m['면 (%)']),
        'master_polyester_pct': pd.to_numeric(m['폴리 (%)']),
        'master_nylon_pct': pd.to_numeric(m['나일론 (%)']),
        'meta_yarn_count': pd.to_numeric(m['번수 (수)']),
        'meta_denier': pd.to_numeric(m['Denier (D)']),
        'meta_thickness_mm': pd.to_numeric(m['대표 두께 (mm)']),
        'meta_finish_label': m['가공·기타 LABEL'].astype(str),
    })
    _require(m['excel_group_id'].is_unique, 'Excel MASTER_ID 시트의 MASTER ID 중복')
    _require(out['sample_id'].is_unique, 'Excel COLOR_ID 중복')
    return out.merge(m, on='excel_group_id', how='left', validate='many_to_one')


def build_dataset(version: str = 'v1', out_dir: Path | None = None) -> dict:
    cfg = config.source_config(version)
    verification = verify_source(version)
    _require(verification['ok'], f"원본 검증 실패: {verification['errors']}")
    out_dir = out_dir or (config.DERIVED_DIR / version)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = config.source_file(version, 'sqlite')
    excel_path = config.source_file(version, 'excel')
    csv_dir = config.source_file(version, 'csv_dir')
    checks: dict = {}

    con = open_readonly(db_path)
    base = pd.read_sql_query(REPRESENTATIVE_SQL, con, dtype={'position': str, 'attempt': 'int64'})
    run_table = pd.read_sql_query(
        """SELECT r.kind, r.experiment_mode, r.status, r.valid, COUNT(*) AS runs,
                  SUM(EXISTS(SELECT 1 FROM tasks t WHERE t.representative_run_id = r.id)) AS selected
           FROM runs r GROUP BY 1,2,3,4 ORDER BY runs DESC""", con)
    frames = pd.read_sql_query(FRAME_SQL, con)
    con.close()

    n = len(base)
    _require(n == cfg['expected_counts']['samples'], f'대표 Task 수 {n}')
    _require(base['sample_id'].is_unique and base['representative_run_id'].is_unique, '시료/대표 Run 중복')
    _require(base['qc'].map(lambda s: json.loads(s)['status']).eq('PASS').all(), '대표 Run QC가 PASS가 아님')
    conditions = base['actual_conditions'].map(lambda s: json.dumps(json.loads(s), sort_keys=True)).unique().tolist()
    checks['distinct_actual_conditions'] = conditions
    checks['distinct_position_face'] = sorted({f'{p}/{f}' for p, f in zip(base['position'], base['face'])})
    checks['distinct_presets'] = int(base['preset_id'].nunique())
    checks['distinct_operators'] = int(base['operator'].nunique())

    # ---- 프레임에서 분광 3종 재계산 -------------------------------------------------
    payload = frames['payload'].map(json.loads)
    raw = np.array([p['raw'] for p in payload], dtype=float)
    cal = np.array([p['calibrated'] for p in payload], dtype=float)
    refl = np.array(frames['refl_raw'].map(json.loads).tolist(), dtype=float)
    refl_cal = np.array(frames['refl_cal'].map(json.loads).tolist(), dtype=float)
    _require(raw.shape == cal.shape == refl.shape == refl_cal.shape == (3 * n, 18), f'프레임 배열 형태 {raw.shape}')
    _require(np.isfinite(raw).all() and np.isfinite(cal).all() and np.isfinite(refl).all(), '비유한 분광 값')
    _require(frames.groupby('run_id', sort=False)['number'].apply(list).map(lambda v: v == [1, 2, 3]).all(),
             '반복 번호가 1,2,3이 아님')
    _require((frames['run_id'].to_numpy().reshape(n, 3)[:, 0] == base['representative_run_id'].to_numpy()).all(),
             '프레임과 대표 Run 순서 불일치')
    checks['max_abs_diff_refl_raw_vs_refl_cal'] = float(np.abs(refl - refl_cal).max())
    ratio = cal / raw
    checks['cal_over_raw_ratio_per_channel'] = [float(x) for x in ratio.mean(axis=0)]
    checks['cal_over_raw_ratio_max_relative_spread'] = float(((ratio.max(0) - ratio.min(0)) / ratio.mean(0)).max())

    key_cols = ['sample_id', 'group_id', 'physical_id', 'representative_run_id']
    rep_keys = base[key_cols].loc[base.index.repeat(3)].reset_index(drop=True)
    repeats = pd.concat([
        rep_keys.rename(columns={'representative_run_id': 'run_id'}),
        pd.DataFrame({'repeat_number': frames['number'].astype('int64'), 'frame_created_utc': frames['created']}),
        pd.DataFrame(raw, columns=[f'raw_{w}' for w in W]),
        pd.DataFrame(cal, columns=[f'cal_{w}' for w in W]),
        pd.DataFrame(refl, columns=[f'refl_{w}' for w in W]),
    ], axis=1)
    spectra = {
        'raw': raw.reshape(n, 3, 18).mean(axis=1),
        'cal': cal.reshape(n, 3, 18).mean(axis=1),
        'refl': refl.reshape(n, 3, 18).mean(axis=1),
    }

    # ---- 계측 프로그램 내보내기(task_features.csv)와 대조 ----------------------------
    tf = pd.read_csv(csv_dir / 'task_features.csv', encoding='utf-8-sig', dtype=str, keep_default_na=False)
    tf = tf.set_index('task_id').loc[base['task_id']].reset_index()
    _require((tf['representative_run_id'].to_numpy() == base['representative_run_id'].to_numpy()).all()
             and (tf['sample_id'].to_numpy() == base['sample_id'].to_numpy()).all(), 'task_features.csv와 DB 키 불일치')
    for name, prefix in (('raw', 'raw_mean'), ('cal', 'cal_mean'), ('refl', 'reflectance_raw_mean')):
        ref = tf[[f'{prefix}_{w}' for w in W]].astype(float).to_numpy()
        diff = float(np.abs(ref - spectra[name]).max())
        checks[f'max_abs_diff_vs_task_features_{name}'] = diff
        _require(np.allclose(ref, spectra[name], rtol=1e-9, atol=1e-9), f'{name} 평균이 task_features.csv와 다름 ({diff})')

    # ---- 정답·메타(Excel) -----------------------------------------------------------
    labels = load_labels(excel_path)
    _require(set(labels['sample_id']) == set(base['sample_id']), 'Excel과 DB의 COLOR_ID 집합 불일치')
    lab = labels.set_index('sample_id').loc[base['sample_id']].reset_index()
    for db_col, ex_col in (('group_id', 'excel_group_id'), ('physical_id', 'excel_physical_id'),
                           ('fabric', 'label_minor5_ko'), ('product_name', 'excel_product_name')):
        _require((base[db_col].astype(str).to_numpy() == lab[ex_col].to_numpy()).all(), f'Excel과 DB 불일치: {db_col}')
    _require(set(lab['label_minor5_ko']) <= set(config.MINOR5_FROM_EXCEL), '알 수 없는 소분류 값')
    minor5 = lab['label_minor5_ko'].map(config.MINOR5_FROM_EXCEL)
    major3 = minor5.map(config.MAJOR3_FROM_MINOR5)
    _require((lab['excel_major3_ko'].map(config.MAJOR3_FROM_EXCEL) == major3).all(), 'Excel 대분류와 합의된 대분류 정의 불일치')
    _require((lab['master_minor5_ko'] == lab['label_minor5_ko']).all()
             and (lab['master_major3_ko'] == lab['excel_major3_ko']).all(), 'COLOR_ID 시트와 MASTER_ID 시트의 분류 불일치')
    comp_mismatch = lab[(lab['meta_cotton_pct'] != lab['master_cotton_pct'])
                        | (lab['meta_polyester_pct'] != lab['master_polyester_pct'])
                        | (lab['meta_nylon_pct'] != lab['master_nylon_pct'])]
    checks['composition_color_vs_master_sheet_mismatch'] = {
        'samples': int(len(comp_mismatch)), 'groups': sorted(comp_mismatch['excel_group_id'].unique().tolist())}
    checks['composition_sum_not_100_samples'] = int(
        (lab[['meta_cotton_pct', 'meta_polyester_pct', 'meta_nylon_pct']].sum(axis=1) != 100).sum())

    # ---- 배치 정보 ------------------------------------------------------------------
    created = pd.to_datetime(base['run_created_utc'], utc=True, format='ISO8601')
    first_by_cal = created.groupby(base['calibration_id']).min().sort_values()
    batch_no = {c: i + 1 for i, c in enumerate(first_by_cal.index)}
    _require(base.groupby('group_id')['calibration_id'].nunique().eq(1).all(), 'MASTER가 여러 Calibration에 걸침')

    samples = pd.concat([
        pd.DataFrame({
            'data_version': version,
            'data_role': cfg['data_role'],
            'sample_id': base['sample_id'].astype(str),
            'group_id': base['group_id'].astype(str),
            'split_group_id': base['group_id'].astype(str),
            'physical_id': base['physical_id'].astype(str),
            'product_name': base['product_name'].astype(str),
            'task_id': base['task_id'].astype(str),
            'representative_run_id': base['representative_run_id'].astype(str),
            'label_major3': major3,
            'label_minor5': minor5,
            'label_minor5_ko': lab['label_minor5_ko'],
            'calibration_id': base['calibration_id'].astype(str),
            'calibration_batch_no': base['calibration_id'].map(batch_no).astype('int64'),
            'session_id': base['session_id'].astype(str),
            'boot_id': base['boot_id'].astype(str),
            'measured_at_utc': base['run_created_utc'],
            'measured_date_kst': created.dt.tz_convert(KST).dt.strftime('%Y-%m-%d'),
            'measure_order': created.rank(method='first').astype('int64'),
            'attempt': base['attempt'],
        }),
        lab[[c for c in lab.columns if c.startswith('meta_')]],
        pd.DataFrame(spectra['raw'], columns=[f'raw_{w}' for w in W]),
        pd.DataFrame(spectra['cal'], columns=[f'cal_{w}' for w in W]),
        pd.DataFrame(spectra['refl'], columns=[f'refl_{w}' for w in W]),
    ], axis=1)
    repeats.insert(0, 'data_role', cfg['data_role'])
    repeats.insert(0, 'data_version', version)

    # ---- QC(미평가는 NaN 보존) -------------------------------------------------------
    qc = pd.DataFrame({'sample_id': samples['sample_id'], 'group_id': samples['group_id'],
                       'representative_run_id': samples['representative_run_id'], 'qc_status': 'PASS'})
    qc_values = {f'{p}_{w}': pd.to_numeric(tf[f'{p}_{w}'].replace('', np.nan)) for p in QC_PREFIXES for w in W}
    qc = pd.concat([qc, pd.DataFrame(qc_values)], axis=1)
    qc['n_snr_unevaluated_raw'] = qc[[f'raw_snr_rep_{w}' for w in W]].isna().sum(axis=1)
    qc['n_snr_unevaluated_cal'] = qc[[f'cal_snr_rep_{w}' for w in W]].isna().sum(axis=1)
    snr_na = int(qc['n_snr_unevaluated_raw'].sum())
    _require(snr_na == cfg['expected_counts']['snr_unevaluated_run_channels'], f'SNR 미평가 수 {snr_na}')
    checks['snr_unevaluated_run_channels_raw'] = snr_na
    checks['runs_with_unevaluated_channel_raw'] = int((qc['n_snr_unevaluated_raw'] > 0).sum())
    checks['saturation_percent_max'] = float(qc[[f'saturation_percent_{w}' for w in W]].to_numpy().max())

    outputs = {}
    for name, df in (('samples', samples), ('repeats', repeats), ('qc', qc)):
        path = out_dir / f'{name}.parquet'
        df.to_parquet(path, index=False)
        outputs[name] = {'file': path.name, 'rows': int(len(df)), 'columns': int(df.shape[1]),
                         'file_sha256': sha256_file(path), 'content_sha256': _content_hash(df)}

    manifest = {
        'data_version': version,
        'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source_root': str(config.source_root(version)),
        'input_sha256': {**verification['sha256'], 'task_features.csv': sha256_file(csv_dir / 'task_features.csv')},
        'selection': {
            'unit': 'COLOR_ID(sample_id)당 대표 Run 1개',
            'rule': "tasks.representative_run_id = runs.id AND runs.task_id = tasks.id AND valid=1 AND kind='SAMPLE' "
                    "AND experiment_mode='PRODUCTION' AND status='complete'",
            'spectra': '대표 Run의 반복 3프레임 산술 평균(raw=센서 원시 카운트, cal=센서 보정 출력, '
                       'refl=저장된 Calibration 기준 PTFE 상대 반사율 %, Raw 기반)',
            'labels': "Excel COLOR_ID 시트 '소분류 (5종)' -> label_minor5, 합의된 대응표로 label_major3",
        },
        'run_accounting': run_table.to_dict(orient='records'),
        'counts': {
            'samples': n, 'groups': int(samples['group_id'].nunique()), 'repeat_rows': int(len(repeats)),
            'runs_total': int(run_table['runs'].sum()), 'runs_selected': int(run_table['selected'].sum()),
            'runs_excluded': int(run_table['runs'].sum() - run_table['selected'].sum()),
            'label_major3_samples': samples['label_major3'].value_counts().to_dict(),
            'label_minor5_samples': samples['label_minor5'].value_counts().to_dict(),
            'label_major3_groups': samples.groupby('label_major3')['group_id'].nunique().to_dict(),
            'label_minor5_groups': samples.groupby('label_minor5')['group_id'].nunique().to_dict(),
            'calibration_batch_samples': {str(k): int(v) for k, v in
                                          samples['calibration_batch_no'].value_counts().sort_index().items()},
        },
        'calibration_batches': [
            {'batch_no': b, 'calibration_id': c, 'first_run_utc': first_by_cal[c].isoformat(),
             'minor5': samples.loc[samples['calibration_id'] == c, 'label_minor5'].value_counts().to_dict()}
            for c, b in batch_no.items()],
        'checks': checks,
        'column_groups': {
            'id': ['data_version', 'data_role', 'sample_id', 'group_id', 'split_group_id', 'physical_id',
                   'product_name', 'task_id', 'representative_run_id'],
            'label': ['label_major3', 'label_minor5', 'label_minor5_ko'],
            'batch': ['calibration_id', 'calibration_batch_no', 'session_id', 'boot_id', 'measured_at_utc',
                      'measured_date_kst', 'measure_order', 'attempt'],
            'meta': [c for c in samples.columns if c.startswith('meta_')],
            'features': {b: config.feature_columns(b) for b in config.BASES},
        },
        'outputs': outputs,
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
        'limits': [
            '정답은 Excel의 팀 분류 표기이며 독립 시험으로 확인한 조성은 아니다.',
            '소재와 Calibration 배치가 거의 완전히 겹친다(면=1차, 폴리=2차, 나일론=2·3차, 혼방=4차).',
            'cal은 raw에 채널별 상수를 곱한 값이다(checks.cal_over_raw_ratio_max_relative_spread 참조).',
            'meta_ 컬럼(조성 %, 조직, 코팅, 사진 밝기 등)은 정답 또는 정답과 직결된 정보라 모델 입력으로 쓰지 않는다.',
            'QC PASS는 모든 채널의 SNR/CV 평가 완료를 뜻하지 않는다. 미평가는 qc.parquet에 NaN으로 보존했다.',
        ],
    }
    (out_dir / 'dataset_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def load_samples(version: str = 'v1') -> pd.DataFrame:
    return pd.read_parquet(config.DERIVED_DIR / version / 'samples.parquet')


def load_repeats(version: str = 'v1') -> pd.DataFrame:
    return pd.read_parquet(config.DERIVED_DIR / version / 'repeats.parquet')


def load_qc(version: str = 'v1') -> pd.DataFrame:
    return pd.read_parquet(config.DERIVED_DIR / version / 'qc.parquet')


def training_pool(samples: pd.DataFrame) -> pd.DataFrame:
    """학습에 쓸 수 있는 역할의 행만 돌려준다. 재현성 검증·독립 테스트 의류는 제외된다."""
    return samples[samples['data_role'].isin(config.TRAINABLE_ROLES)].reset_index(drop=True)


def make_xy(samples: pd.DataFrame, basis: str, target: str, region: str = 'all18'):
    """모델 입력 X(허용된 분광 컬럼만), 정답 y, 분할 그룹을 돌려준다."""
    if target not in config.TARGETS:
        raise KeyError(f'알 수 없는 target: {target}')
    cols = config.feature_columns(basis, region)
    return samples[cols].to_numpy(dtype=float), samples[f'label_{target}'].to_numpy(), samples['split_group_id'].to_numpy()
