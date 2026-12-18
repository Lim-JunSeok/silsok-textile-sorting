"""데이터 버전 v2(최종 수집 스냅샷)의 파생 데이터 구축. 원본은 읽기 전용이다.

v2 스냅샷은 v1의 원단 1,678개를 그대로 포함한다. 여기서는 새로 추가된 것만 data/derived/v2에 만든다.
  samples.parquet            의류 조각(COLOR_ID)당 1행, 70행. 역할 garment_external(학습 금지)
  repeats.parquet, qc.parquet 의류의 반복 프레임과 QC
  reproducibility.parquet    기존 원단 재측정 Run당 1행, 10행. 역할 reproducibility_check(학습 금지)
  reproducibility_repeats.parquet  재측정 반복 프레임(30행)
  calibration_references.csv 사용된 Calibration의 Dark·White 기준값(배치 × 파장)
  dataset_manifest.json      입력 해시, 선택 조건, 정정 매핑, 검증 결과, 한계

학습용 원단과 Fold는 v1의 것을 그대로 쓴다. v2 DB에서 원단 값을 다시 계산해 v1 파생 데이터와 같은지 확인만 한다.
재현성 Run과 실물의 대응은 configs/reproducibility_mapping_v2.csv(측정 순서와 Run ID 기준 정정 매핑)로만 정한다.
"""
from __future__ import annotations

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .dataset import KST, QC_PREFIXES, _content_hash, _require, load_samples, read_sheet
from .source_verify import open_readonly, sha256_file, verify_source

W = config.WAVELENGTHS
LABEL_STATUS = {'가정값·케어라벨 확인 필요': 'assumed', '사용자 제공 혼용률': 'user_provided'}

TASK_SQL = """
SELECT t.id AS task_id, t.sample_id, t.position, t.face, t.representative_run_id, s.physical_id, s.group_id, s.fabric,
       s.product_name, s.ordinal AS sample_ordinal, r.calibration_id, r.session_id, r.boot_id, r.preset_id, r.operator,
       r.created AS run_created_utc, r.attempt, r.qc, r.actual_conditions
FROM tasks t JOIN samples s ON s.sample_id = t.sample_id JOIN runs r ON r.id = t.representative_run_id
WHERE r.task_id = t.id AND r.valid = 1 AND r.kind = 'SAMPLE' AND r.experiment_mode = 'PRODUCTION' AND r.status = 'complete'
  AND s.ordinal {op} {n}
ORDER BY t.ordinal
"""
FRAME_SQL = """
SELECT f.run_id, f.number, f.created, f.payload, c.raw AS refl_raw
FROM frames f JOIN corrections c ON c.run_id = f.run_id AND c.number = f.number
WHERE f.run_id IN ({marks}) ORDER BY f.run_id, f.number
"""


def _spectra(con, run_ids: list[str]) -> tuple[pd.DataFrame, dict]:
    """Run 목록의 반복 프레임과 Run별 평균(raw, cal, refl)을 Run 목록 순서대로 돌려준다."""
    frames = pd.read_sql_query(FRAME_SQL.format(marks=','.join('?' * len(run_ids))), con, params=run_ids)
    order = {r: i for i, r in enumerate(run_ids)}
    frames = frames.assign(_o=frames['run_id'].map(order)).sort_values(['_o', 'number']).drop(columns='_o').reset_index(drop=True)
    n = len(run_ids)
    _require(len(frames) == 3 * n and frames.groupby('run_id', sort=False)['number'].apply(list).map(lambda v: v == [1, 2, 3]).all(),
             f'반복 프레임 수가 Run당 3이 아님 ({len(frames)} / {n})')
    payload = frames['payload'].map(json.loads)
    _require(payload.map(lambda p: p.get('status') == 'ok' and len(p['raw']) == 18 and len(p['calibrated']) == 18).all(), '프레임 payload')
    arrays = {'raw': np.array([p['raw'] for p in payload], dtype=float),
              'cal': np.array([p['calibrated'] for p in payload], dtype=float),
              'refl': np.array(frames['refl_raw'].map(json.loads).tolist(), dtype=float)}
    _require(all(a.shape == (3 * n, 18) and np.isfinite(a).all() for a in arrays.values()), '분광 배열 형태 또는 비유한 값')
    rep = pd.concat([frames[['run_id']], pd.DataFrame({'repeat_number': frames['number'].astype('int64'), 'frame_created_utc': frames['created']})]
                    + [pd.DataFrame(a, columns=[f'{b}_{w}' for w in W]) for b, a in arrays.items()], axis=1)
    return rep, {b: a.reshape(n, 3, 18).mean(axis=1) for b, a in arrays.items()}


def _spectra_frame(means: dict) -> pd.DataFrame:
    return pd.concat([pd.DataFrame(means[b], columns=[f'{b}_{w}' for w in W]) for b in ('raw', 'cal', 'refl')], axis=1)


def load_garment_labels(excel_path: Path) -> pd.DataFrame:
    color, master = read_sheet(excel_path, 'COLOR_ID'), read_sheet(excel_path, 'MASTER_ID')
    for c in ('COLOR_ID', 'MASTER ID', '수기번호'):
        color[c] = color[c].astype(str)
    master['MASTER ID'] = master['MASTER ID'].astype(str)
    _require(color['COLOR_ID'].is_unique and master['MASTER ID'].is_unique, '의류 Excel의 ID 중복')
    out = pd.DataFrame({
        'sample_id': color['COLOR_ID'], 'excel_group_id': color['MASTER ID'], 'excel_physical_id': color['수기번호'],
        'excel_product_name': color['제품명'].astype(str), 'label_minor5_ko': color['소분류 (5종)'].astype(str),
        'excel_major3_ko': color['학습 라벨 (대분류 3종)'].astype(str), 'label_status_ko': color['라벨 확인 상태'].astype(str),
        'meta_cotton_pct': pd.to_numeric(color['면 (%)']), 'meta_polyester_pct': pd.to_numeric(color['폴리 (%)']),
        'meta_nylon_pct': pd.to_numeric(color['나일론 (%)']), 'meta_weave': color['조직'].astype(str),
        'meta_garment_color': color['색'].astype(str), 'meta_cut_position': color['자른 위치'].astype(str),
        'meta_thickness_mm': pd.to_numeric(color['대표 두께 (mm)']), 'meta_piece_no': color['색 번호'].astype(str),
    })
    m = pd.DataFrame({'excel_group_id': master['MASTER ID'], 'master_minor5_ko': master['소분류 (5종)'].astype(str),
                      'master_status_ko': master['라벨 확인 상태'].astype(str), 'master_cotton_pct': pd.to_numeric(master['면 (%)']),
                      'master_polyester_pct': pd.to_numeric(master['폴리 (%)'])})
    return out.merge(m, on='excel_group_id', how='left', validate='many_to_one')


def calibration_references(con, batch_of: dict, extra: dict) -> pd.DataFrame:
    """batch_of: {calibration_id: 배치 번호}, extra: {calibration_id: 이름}(배치가 아닌 확인용 Calibration)."""
    rows = []
    for cid, created, snapshot, compared_to in con.execute('SELECT id, created, snapshot, compared_to FROM calibrations ORDER BY created'):
        if cid not in batch_of and cid not in extra:
            continue
        s = json.loads(snapshot)
        for i, w in enumerate(W):
            rows.append({'calibration_id': cid, 'batch_no': batch_of.get(cid), 'role': extra.get(cid, 'measurement_batch'),
                         'created_utc': created, 'compared_to': compared_to, 'wavelength': w, 'dark_raw': s['dark_raw'][i],
                         'white_raw': s['white_raw'][i], 'white_minus_dark': s['white_raw'][i] - s['dark_raw'][i],
                         'white_drift_vs_compared_pct': (s.get('drift') or {}).get('raw', [None] * 18)[i]})
    return pd.DataFrame(rows)


def build_dataset_v2(out_dir: Path | None = None) -> dict:
    version = 'v2'
    cfg = config.source_config(version)
    prev = cfg['extends']
    verification = verify_source(version)
    _require(verification['ok'], f"원본 검증 실패: {verification['errors']}")
    out_dir = out_dir or (config.DERIVED_DIR / version)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp, checks = cfg['expected_counts'], {}
    n_prev = config.source_config(prev)['expected_counts']['samples']
    new_cal = cfg['new_calibration_id']
    con = open_readonly(config.source_file(version, 'sqlite'))

    # ---- 1. 원단: v2 DB에서 다시 계산한 값이 v1 파생 데이터와 같은가 --------------------------------
    v1 = load_samples(prev)
    fabric = pd.read_sql_query(TASK_SQL.format(op='<=', n=n_prev), con)
    _require(len(fabric) == len(v1) and (fabric['sample_id'].to_numpy() == v1['sample_id'].to_numpy()).all()
             and (fabric['representative_run_id'].to_numpy() == v1['representative_run_id'].to_numpy()).all(),
             'v2의 원단 Task·대표 Run이 v1 파생 데이터와 다름')
    _, fabric_means = _spectra(con, fabric['representative_run_id'].tolist())
    for b in ('raw', 'cal', 'refl'):
        diff = float(np.abs(fabric_means[b] - v1[[f'{b}_{w}' for w in W]].to_numpy()).max())
        checks[f'fabric_max_abs_diff_vs_v1_{b}'] = diff
        _require(diff == 0.0, f'v2에서 다시 계산한 원단 {b} 값이 v1과 다름 ({diff})')
    batch_of = dict(v1.drop_duplicates('calibration_id')[['calibration_id', 'calibration_batch_no']].itertuples(index=False, name=None))
    new_batch = max(batch_of.values()) + 1
    batch_of[new_cal] = new_batch

    # ---- 2. 의류 70개 ------------------------------------------------------------------------------
    g = pd.read_sql_query(TASK_SQL.format(op='>', n=n_prev), con, dtype={'position': str, 'attempt': 'int64'})
    n = len(g)
    _require(n == exp['garment_samples'] and g['group_id'].nunique() == exp['garment_groups'], f'의류 시료 {n}개 / 그룹 {g["group_id"].nunique()}개')
    _require(g['sample_id'].is_unique and g['calibration_id'].eq(new_cal).all(), '의류 COLOR_ID 중복 또는 Calibration이 신규 배치가 아님')
    _require(g['qc'].map(lambda s: json.loads(s)['status']).eq('PASS').all(), '의류 대표 Run QC가 PASS가 아님')
    _require(g.groupby('group_id').size().eq(5).all(), '의류당 조각 수가 5가 아님')
    cond = lambda s: json.dumps(json.loads(s), sort_keys=True)  # noqa: E731
    checks['garment_conditions'] = sorted(g['actual_conditions'].map(cond).unique())
    checks['fabric_conditions'] = sorted(fabric['actual_conditions'].map(cond).unique())
    _require(checks['garment_conditions'] == checks['fabric_conditions'], '의류와 원단의 측정 조건이 다름')
    _require(set(g['preset_id']) == set(fabric['preset_id']), '의류와 원단의 프리셋이 다름')
    g_rep, g_means = _spectra(con, g['representative_run_id'].tolist())

    csv_dir = config.source_file(version, 'csv_dir')
    tf = pd.read_csv(csv_dir / 'task_features.csv', encoding='utf-8-sig', dtype=str, keep_default_na=False).set_index('task_id')
    tfg = tf.loc[g['task_id']].reset_index()
    for b, prefix in (('raw', 'raw_mean'), ('cal', 'cal_mean'), ('refl', 'reflectance_raw_mean')):
        ref = tfg[[f'{prefix}_{w}' for w in W]].astype(float).to_numpy()
        checks[f'garment_max_abs_diff_vs_task_features_{b}'] = float(np.abs(ref - g_means[b]).max())
        _require(np.allclose(ref, g_means[b], rtol=1e-9, atol=1e-9), f'의류 {b} 평균이 task_features.csv와 다름')

    lab = load_garment_labels(config.source_file(version, 'excel'))
    _require(set(lab['sample_id']) == set(g['sample_id']), '의류 Excel과 DB의 COLOR_ID 집합 불일치')
    lab = lab.set_index('sample_id').loc[g['sample_id']].reset_index()
    for db_col, ex_col in (('group_id', 'excel_group_id'), ('physical_id', 'excel_physical_id'), ('fabric', 'label_minor5_ko'),
                           ('product_name', 'excel_product_name')):
        _require((g[db_col].astype(str).to_numpy() == lab[ex_col].to_numpy()).all(), f'의류 Excel과 DB 불일치: {db_col}')
    _require(set(lab['label_minor5_ko']) <= set(config.MINOR5_FROM_EXCEL) and set(lab['label_status_ko']) <= set(LABEL_STATUS), '알 수 없는 소분류 또는 라벨 확인 상태')
    _require((lab['master_minor5_ko'] == lab['label_minor5_ko']).all() and (lab['master_status_ko'] == lab['label_status_ko']).all()
             and (lab['master_cotton_pct'] == lab['meta_cotton_pct']).all(), '의류 COLOR_ID 시트와 MASTER_ID 시트 불일치')
    minor5 = lab['label_minor5_ko'].map(config.MINOR5_FROM_EXCEL)
    major3 = minor5.map(config.MAJOR3_FROM_MINOR5)
    _require((lab['excel_major3_ko'].map(config.MAJOR3_FROM_EXCEL) == major3).all(), '의류 Excel 대분류와 합의된 대분류 정의 불일치')
    status = lab['label_status_ko'].map(LABEL_STATUS)
    created = pd.to_datetime(g['run_created_utc'], utc=True, format='ISO8601')
    samples = pd.concat([pd.DataFrame({
        'data_version': version, 'data_role': config.ROLE_GARMENT_EXTERNAL, 'sample_id': g['sample_id'].astype(str),
        'group_id': g['group_id'].astype(str), 'split_group_id': g['group_id'].astype(str), 'physical_id': g['physical_id'].astype(str),
        'product_name': g['product_name'].astype(str), 'task_id': g['task_id'].astype(str),
        'representative_run_id': g['representative_run_id'].astype(str),
        'label_major3': major3, 'label_minor5': minor5, 'label_minor5_ko': lab['label_minor5_ko'],
        'label_status': status, 'label_status_ko': lab['label_status_ko'], 'label_confirmed': status.eq('user_provided'),
        'calibration_id': g['calibration_id'].astype(str), 'calibration_batch_no': np.int64(new_batch),
        'session_id': g['session_id'].astype(str), 'boot_id': g['boot_id'].astype(str), 'measured_at_utc': g['run_created_utc'],
        'measured_date_kst': created.dt.tz_convert(KST).dt.strftime('%Y-%m-%d'), 'measure_order': created.rank(method='first').astype('int64'),
        'attempt': g['attempt']}), lab[[c for c in lab.columns if c.startswith('meta_')]], _spectra_frame(g_means)], axis=1)
    keys = g[['sample_id', 'group_id', 'physical_id']].loc[g.index.repeat(3)].reset_index(drop=True)
    repeats = pd.concat([pd.DataFrame({'data_version': version, 'data_role': config.ROLE_GARMENT_EXTERNAL}, index=range(3 * n)), keys, g_rep], axis=1)
    qc = pd.DataFrame({'sample_id': samples['sample_id'], 'group_id': samples['group_id'],
                       'representative_run_id': samples['representative_run_id'], 'qc_status': 'PASS'})
    qc = pd.concat([qc, pd.DataFrame({f'{p}_{w}': pd.to_numeric(tfg[f'{p}_{w}'].replace('', np.nan)) for p in QC_PREFIXES for w in W})], axis=1)
    qc['n_snr_unevaluated_raw'] = qc[[f'raw_snr_rep_{w}' for w in W]].isna().sum(axis=1)
    qc['n_snr_unevaluated_cal'] = qc[[f'cal_snr_rep_{w}' for w in W]].isna().sum(axis=1)
    checks['garment_snr_unevaluated_run_channels_raw'] = int(qc['n_snr_unevaluated_raw'].sum())
    checks['garment_saturation_percent_max'] = float(qc[[f'saturation_percent_{w}' for w in W]].to_numpy().max())

    # ---- 3. 재현성 재측정 10개 (예비실험 Run, 정정 매핑) -------------------------------------------
    with (config.PROJECT_ROOT / cfg['reproducibility_mapping']).open(encoding='utf-8', newline='') as f:
        mapping = pd.DataFrame(list(csv.DictReader(f)))
    mapping['measure_order'] = mapping['measure_order'].astype(int)
    mapping['corrected'] = mapping['corrected'].astype(int)
    runs = pd.read_sql_query(
        """SELECT id AS run_id, label, calibration_id, session_id, boot_id, preset_id, operator, created, qc, actual_conditions, context
           FROM runs WHERE kind='SAMPLE' AND experiment_mode='PRELIMINARY' AND valid=1 AND status='complete' AND calibration_id = ?
           ORDER BY created""", con, params=[new_cal])
    _require(len(runs) == exp['preliminary_sample_runs'] == len(mapping), f'재현성 Run {len(runs)}개 / 매핑 {len(mapping)}행')
    _require(runs['run_id'].tolist() == mapping.sort_values('measure_order')['run_id'].tolist(), '매핑의 측정 순서가 DB의 Run 생성 순서와 다름')
    mapping = mapping.sort_values('measure_order').reset_index(drop=True)
    _require((runs['label'].to_numpy() == mapping['db_label'].to_numpy()).all(), '매핑의 db_label이 DB와 다름')
    ctx = runs['context'].map(json.loads)
    _require((ctx.map(lambda c: c.get('sample', '')).to_numpy() == mapping['db_context_sample'].to_numpy()).all(), '매핑의 db_context_sample이 DB와 다름')
    ok_rows = mapping['corrected'] == 0
    _require(all(lbl.endswith('_' + pid) for lbl, pid in zip(mapping.loc[ok_rows, 'db_label'], mapping.loc[ok_rows, 'physical_id'])),
             '정정하지 않은 행의 실험명이 수기번호와 맞지 않음')
    _require(mapping['physical_id'].is_unique and runs['qc'].map(lambda s: json.loads(s)['status']).eq('PASS').all(), '재현성 수기번호 중복 또는 QC')
    orig = v1.set_index('physical_id')
    _require(orig.index.is_unique and set(mapping['physical_id']) <= set(orig.index), '재현성 수기번호가 v1에 없거나 중복')
    o = orig.loc[mapping['physical_id']].reset_index()
    r_rep, r_means = _spectra(con, runs['run_id'].tolist())
    checks['reproducibility_conditions'] = sorted(runs['actual_conditions'].map(cond).unique())
    presets = {pid: json.loads(s) for pid, s in con.execute('SELECT id, settings FROM presets')}
    p_new, p_old = presets[runs['preset_id'].iloc[0]], presets[fabric['preset_id'].iloc[0]]
    checks['reproducibility_preset_differs_from_production'] = {
        k: {'production': p_old.get(k), 'reproducibility': p_new.get(k)} for k in sorted(set(p_old) | set(p_new)) if p_old.get(k) != p_new.get(k)}
    checks['reproducibility_context'] = [dict(sorted({k: v for k, v in c.items() if k not in ('experiment', 'sample')}.items())) for c in ctx][:1]
    r_created = pd.to_datetime(runs['created'], utc=True, format='ISO8601')
    repro = pd.concat([pd.DataFrame({
        'data_version': version, 'data_role': config.ROLE_REPRODUCIBILITY, 'measure_order': mapping['measure_order'],
        'run_id': runs['run_id'], 'db_label': runs['label'], 'mapping_corrected': mapping['corrected'].astype(bool),
        'physical_id': mapping['physical_id'], 'sample_id': o['sample_id'], 'group_id': o['group_id'], 'split_group_id': o['split_group_id'],
        'product_name': o['product_name'], 'label_major3': o['label_major3'], 'label_minor5': o['label_minor5'],
        'calibration_id': runs['calibration_id'], 'calibration_batch_no': np.int64(new_batch),
        'original_run_id': o['representative_run_id'], 'original_calibration_id': o['calibration_id'],
        'original_calibration_batch_no': o['calibration_batch_no'], 'original_measured_at_utc': o['measured_at_utc'],
        'measured_at_utc': runs['created'], 'measured_date_kst': r_created.dt.tz_convert(KST).dt.strftime('%Y-%m-%d'),
        'preset_id': runs['preset_id'], 'session_id': runs['session_id'], 'boot_id': runs['boot_id']}), _spectra_frame(r_means)], axis=1)
    rkeys = repro[['measure_order', 'physical_id', 'sample_id', 'group_id']].loc[repro.index.repeat(3)].reset_index(drop=True)
    repro_repeats = pd.concat([pd.DataFrame({'data_version': version, 'data_role': config.ROLE_REPRODUCIBILITY}, index=range(30)), rkeys, r_rep], axis=1)

    refs = calibration_references(con, batch_of, {cfg['closing_calibration_id']: 'closing_check'})
    closing = refs[refs['role'] == 'closing_check']
    checks['closing_white_drift_max_abs_pct'] = float(closing['white_drift_vs_compared_pct'].abs().max())
    checks['closing_white_drift_max_wavelength'] = int(closing.loc[closing['white_drift_vs_compared_pct'].abs().idxmax(), 'wavelength'])
    _require(closing['compared_to'].eq(new_cal).all(), '종료 확인 Calibration의 비교 대상이 신규 배치가 아님')
    run_table = pd.read_sql_query("SELECT kind, experiment_mode, status, valid, COUNT(*) AS runs FROM runs GROUP BY 1,2,3,4 ORDER BY runs DESC", con)
    con.close()

    outputs = {}
    for name, df in (('samples', samples), ('repeats', repeats), ('qc', qc), ('reproducibility', repro), ('reproducibility_repeats', repro_repeats)):
        path = out_dir / f'{name}.parquet'
        df.to_parquet(path, index=False)
        outputs[name] = {'file': path.name, 'rows': int(len(df)), 'columns': int(df.shape[1]), 'file_sha256': sha256_file(path),
                         'content_sha256': _content_hash(df)}
    refs.to_csv(out_dir / 'calibration_references.csv', index=False, encoding='utf-8-sig')
    outputs['calibration_references'] = {'file': 'calibration_references.csv', 'rows': int(len(refs)), 'content_sha256': _content_hash(refs)}

    by_garment = samples.groupby('group_id', sort=False).agg(label_minor5=('label_minor5', 'first'), label_status=('label_status', 'first'),
                                                             cotton_pct=('meta_cotton_pct', 'first'), polyester_pct=('meta_polyester_pct', 'first'),
                                                             weave=('meta_weave', 'first'), pieces=('sample_id', 'size'))
    manifest = {
        'data_version': version, 'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source_root': str(config.source_root(version)), 'extends': prev,
        'input_sha256': {**verification['sha256'], 'task_features.csv': sha256_file(csv_dir / 'task_features.csv'),
                         'reproducibility_mapping': sha256_file(config.PROJECT_ROOT / cfg['reproducibility_mapping'])},
        'selection': {
            'garments': f"samples.ordinal > {n_prev} 의 Task. 대표 Run 규칙은 v1과 같다(tasks.representative_run_id, valid=1, SAMPLE, PRODUCTION, complete)",
            'reproducibility': "kind='SAMPLE' AND experiment_mode='PRELIMINARY' AND valid=1 AND status='complete' AND calibration_id=신규 배치. "
                               "실물 대응은 정정 매핑(측정 순서와 Run ID)으로 정한다. 패키지의 09번 CSV·PNG(8개만 포함)는 쓰지 않았다",
            'fabric': 'v1 파생 데이터를 그대로 쓴다. v2 DB에서 다시 계산한 값과 일치함을 확인했다',
        },
        'counts': {'garment_samples': n, 'garments': int(samples['group_id'].nunique()), 'garment_repeat_rows': int(len(repeats)),
                   'reproducibility_runs': int(len(repro)), 'reproducibility_repeat_rows': int(len(repro_repeats)),
                   'reproducibility_groups': int(repro['group_id'].nunique()),
                   'garment_label_status_samples': samples['label_status'].value_counts().to_dict(),
                   'garment_label_minor5_garments': by_garment['label_minor5'].value_counts().to_dict(),
                   'runs_total': int(run_table['runs'].sum())},
        'garments': by_garment.reset_index().to_dict(orient='records'),
        'reproducibility_mapping': mapping.to_dict(orient='records'),
        'reproducibility_original_batches': repro.groupby('original_calibration_batch_no')['physical_id'].apply(list).to_dict(),
        'calibration_batches': {str(b): c for c, b in sorted(batch_of.items(), key=lambda kv: kv[1])},
        'run_accounting': run_table.to_dict(orient='records'),
        'checks': checks, 'outputs': outputs,
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
        'limits': [
            'G1~G10의 소재는 Excel의 가정값이다(label_status=assumed, label_confirmed=False). 케어라벨 확인 전에는 확정 학습·평가에 쓰지 않는다.',
            'G11~G14의 혼용률은 사용자 제공값이다(label_status=user_provided). 독립 시험으로 확인한 조성은 아니다.',
            '의류 14벌은 모두 흰색으로 기록돼 있고 5조각은 같은 의류에서 잘랐다. 독립 단위는 의류 14벌이다.',
            '재현성 10개는 5개 MASTER에서 2개씩이다. 나일론은 3차 배치의 MASTER 하나뿐이고 2차 배치 나일론은 없다.',
            '재현성 Run은 예비실험 모드로 측정됐다. 프리셋 ID는 본실험과 다르지만 설정값은 같다'
            '(checks.reproducibility_preset_differs_from_production이 빈 값이면 차이 없음).',
            '의류와 재현성 시료는 모두 하나의 신규 Calibration에서 측정됐다. 신규 배치의 효과와 의류라는 대상의 효과는 서로 겹친다.',
        ],
    }
    (out_dir / 'dataset_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return manifest


def load_reproducibility(version: str = 'v2') -> pd.DataFrame:
    return pd.read_parquet(config.DERIVED_DIR / version / 'reproducibility.parquet')


def load_reproducibility_repeats(version: str = 'v2') -> pd.DataFrame:
    return pd.read_parquet(config.DERIVED_DIR / version / 'reproducibility_repeats.parquet')


def load_calibration_references(version: str = 'v2') -> pd.DataFrame:
    return pd.read_csv(config.DERIVED_DIR / version / 'calibration_references.csv', encoding='utf-8-sig')
