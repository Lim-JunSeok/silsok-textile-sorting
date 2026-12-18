"""E-019: 재현성 재측정 10개의 심층 분석. 산출물: reports/reproducibility_deepdive_v2/

1. E-009·E-010 수치의 독립 재계산과 대조(지표, 채널별·칩별 변화, 예측 일치율, 확률 변화, Fold 배정).
2. 식별 대조: 재측정 스펙트럼을 기존 1,678개 전체와 White에 무관한 표현(Dark 차감 Raw의 로그 모양, 칩 이득 제거, VIS/NIR 따로)으로 견줘
   자기 기존 측정의 순위, 같은 MASTER 안 순위, 측정 순서가 인접한 시료까지의 거리를 낸다(22-32의 ID 대응 오류 가능성 점검).
3. 22-28·22-32: 같은 MASTER(SYN-P-022) 32색 안에서 기존 측정·재측정의 위치, DB 원본 기록.
4. 본실험 전 예비 측정(2026-12-09, 승인되지 않은 Run)과 본측정의 대조 — 보조 자료. 실험명 문자열로 추정한 대응이라 결론에 쓰지 않는다.
5. White 대 Raw 반사실 분해: 그 MASTER가 학습에 없던 Outer Fold의 단순 모델에 (기존 Raw ÷ 기존 White), (재측정 Raw ÷ 기존 White),
   (기존 Raw ÷ 5차 White), (재측정 Raw ÷ 5차 White)를 넣어, 예측을 움직인 것이 시료의 Raw인지 White 기준값인지 본다.
6. 특징 공간 이동: 재측정 MASTER 5개를 뺀 원단으로 만든 PCA·LDA 축에서 기존→재측정 이동과 클래스 중심까지의 거리.

재현성 재측정 10개는 어떤 적합에도 들어가지 않는다. 5·6의 모델·축은 원단(v1)만으로 만들고, 설정은 미리 정해 둔 고정 설정이다(D-032).
"""
from __future__ import annotations

import json
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from silsok import config, external, plotting
from silsok import preprocessing as pp
from silsok.dataset import load_repeats, load_samples
from silsok.dataset_v2 import load_calibration_references
from silsok.experiment import git_commit
from silsok.models import MODELS
from silsok.source_verify import open_readonly
from silsok.splits import load_folds, outer_splits

OUT = config.REPORTS_DIR / 'reproducibility_deepdive_v2'
E009 = config.REPORTS_DIR / 'reproducibility_v2'
E010 = config.REPORTS_DIR / 'reproducibility_models_v2'
W = list(config.WAVELENGTHS)
DEVICE_OF = {w: d for d, ws in config.SENSOR_DEVICE.items() for w in ws}
DEVICES = list(config.SENSOR_DEVICE)
DEV_IDX = [np.array([W.index(w) for w in config.SENSOR_DEVICE[d]]) for d in DEVICES]
VIS, NIR = np.arange(12), np.arange(12, 18)
FIXED = {'logreg': 'refl|standard', 'lightgbm': 'refl|original'}        # D-032의 고정 설정(기본 하이퍼파라미터, 시드 0)


def cols(b):
    return [f'{b}_{w}' for w in W]


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def device_share(v):
    c = v - v.mean()
    return float(sum(len(ix) * c[ix].mean() ** 2 for ix in DEV_IDX) / (c ** 2).sum()), [float(c[ix].mean()) for ix in DEV_IDX]


def shapes(raw_dc: np.ndarray) -> dict[str, np.ndarray]:
    """White 기준값과 무관한 표현들. 입력은 Dark 차감 Raw(양수). 단위는 로그(×100 하면 대략 %)."""
    L = np.log(np.clip(raw_dc, 0.5, None))
    out = {'log_level': L, 'log_shape_all18': L - L.mean(1, keepdims=True)}
    df = L.copy()
    for ix in DEV_IDX:
        df[:, ix] -= L[:, ix].mean(1, keepdims=True)
    out['device_gain_free'] = df
    out['log_shape_vis12'] = L[:, VIS] - L[:, VIS].mean(1, keepdims=True)
    out['log_shape_nir6'] = L[:, NIR] - L[:, NIR].mean(1, keepdims=True)
    return out


def load_all():
    fabric = load_samples('v1').reset_index(drop=True)
    rep = external.load_reproducibility_checked().reset_index(drop=True)
    refs = load_calibration_references('v2')
    refs = refs[refs['role'] == 'measurement_batch'].assign(batch_no=lambda d: d['batch_no'].astype(int))
    wmd = refs.pivot(index='batch_no', columns='wavelength', values='white_minus_dark')[W]
    dark = refs.pivot(index='batch_no', columns='wavelength', values='dark_raw')[W]
    idx_old = fabric.set_index('sample_id').index.get_indexer(rep['sample_id'])
    assert (fabric['physical_id'].to_numpy()[idx_old] == rep['physical_id'].to_numpy()).all()
    fab_dc = fabric[cols('raw')].to_numpy(float) - dark.loc[fabric['calibration_batch_no']].to_numpy()
    rep_dc = rep[cols('raw')].to_numpy(float) - dark.loc[rep['calibration_batch_no']].to_numpy()
    return fabric, rep, wmd, dark, idx_old, fab_dc, rep_dc


# ----------------------------------------------------------------------------- 1. 재계산·대조

def recheck(fabric, rep, wmd, dark, idx_old, fab_dc, rep_dc) -> dict:
    common = wmd.loc[[1, 2, 3, 4]].to_numpy().mean(0)
    old = {'raw': fabric[cols('raw')].to_numpy(float)[idx_old], 'cal': fabric[cols('cal')].to_numpy(float)[idx_old],
           'refl': fabric[cols('refl')].to_numpy(float)[idx_old], 'refl_common_white': fab_dc[idx_old] / common * 100}
    new = {'raw': rep[cols('raw')].to_numpy(float), 'cal': rep[cols('cal')].to_numpy(float), 'refl': rep[cols('refl')].to_numpy(float),
           'refl_common_white': rep_dc / common * 100}
    rows, wave = [], []
    for name in old:
        for i, pid in enumerate(rep['physical_id']):
            o, n = old[name][i], new[name][i]
            d = n - o
            rel = d / o * 100
            rows.append({'physical_id': pid, 'representation': name, 'rmse': float(np.sqrt((d ** 2).mean())), 'mae': float(np.abs(d).mean()),
                         'spectral_angle_deg': angle_deg(n, o), 'pearson_r': float(np.corrcoef(n, o)[0, 1]),
                         'mean_relative_diff_pct': float(rel.mean()), 'relative_rmse_pct': float(np.sqrt((rel ** 2).mean()))})
            wave += [{'physical_id': pid, 'representation': name, 'wavelength': w, 'device': DEVICE_OF[w], 'original': o[j], 'remeasured': n[j],
                      'diff': d[j], 'relative_diff_pct': rel[j]} for j, w in enumerate(W)]
    mine, wave = pd.DataFrame(rows), pd.DataFrame(wave)
    mine.to_csv(OUT / 'recomputed_metrics.csv', index=False, encoding='utf-8-sig')
    wave.to_csv(OUT / 'recomputed_per_wavelength.csv', index=False, encoding='utf-8-sig')
    ref = pd.read_csv(E009 / 'per_sample_metrics.csv', encoding='utf-8-sig')
    j = mine.merge(ref, on=['physical_id', 'representation'], suffixes=('', '_e009'), validate='one_to_one')
    checks = {f'metrics_max_abs_diff__{c}': float((j[c] - j[c + '_e009']).abs().max())
              for c in ('rmse', 'mae', 'spectral_angle_deg', 'pearson_r', 'mean_relative_diff_pct', 'relative_rmse_pct')}
    checks['metrics_rows_compared'] = int(len(j))
    refw = pd.read_csv(E009 / 'per_wavelength.csv', encoding='utf-8-sig')
    jw = wave.merge(refw, on=['physical_id', 'representation', 'wavelength'], suffixes=('', '_e009'), validate='one_to_one')
    checks['per_wavelength_max_abs_diff__relative_diff_pct'] = float((jw['relative_diff_pct'] - jw['relative_diff_pct_e009']).abs().max())
    checks['per_wavelength_rows_compared'] = int(len(jw))
    # 칩별 변화
    refd = pd.read_csv(E009 / 'device_decomposition.csv', encoding='utf-8-sig')
    refd = refd[refd['kind'] == 'sample_raw_change'].set_index('name')
    dev_rows = []
    for i, pid in enumerate(rep['physical_id']):
        v = np.log(rep_dc[i] / fab_dc[idx_old[i]])
        share, offs = device_share(v)
        dev_rows.append({'physical_id': pid, 'raw_level_change_pct': float(v.mean() * 100), 'raw_shape_sd_pct': float(v.std() * 100),
                         'between_device_share': share, **{f'offset_{d}_pct': o * 100 for d, o in zip(DEVICES, offs)},
                         'between_device_share_e009': float(refd.loc[pid, 'between_device_share']),
                         **{f'channel_change_{w}_pct': float((v[j] - v.mean()) * 100) for j, w in enumerate(W)}})
    dev = pd.DataFrame(dev_rows)
    dev.to_csv(OUT / 'recomputed_device_change.csv', index=False, encoding='utf-8-sig')
    checks['device_share_max_abs_diff'] = float((dev['between_device_share'] - dev['between_device_share_e009']).abs().max())
    checks['device_offset_max_abs_diff_pct'] = float(max((dev[f'offset_{d}_pct'] - refd.loc[dev['physical_id'], f'offset_{d}_pct'].to_numpy()).abs().max() for d in DEVICES))
    # 모델 예측: 요약 재계산 + Fold 배정 검사
    pred = pd.read_csv(E010 / 'predictions.csv', encoding='utf-8-sig')
    folds = load_folds('v1')
    fold_of = dict(zip(folds['group_id'], folds['outer_fold']))
    rep_fold = {p: int(fold_of[g]) for p, g in zip(rep['physical_id'], rep['split_group_id'])}
    checks['prediction_rows'] = int(len(pred))
    checks['prediction_rows_using_fold_where_master_was_held_out'] = int((pred['outer_fold'] == pred['physical_id'].map(rep_fold)).sum())
    truth = {'major3': dict(zip(rep['physical_id'], rep['label_major3'])), 'minor5': dict(zip(rep['physical_id'], rep['label_minor5']))}
    checks['prediction_rows_with_matching_truth'] = int(sum(truth[t][p] == y for t, p, y in zip(pred['target'], pred['physical_id'], pred['y_true'])))
    agg = pred.groupby(['white', 'target', 'model'], sort=False).agg(
        prediction_changed=('prediction_changed', 'sum'), correct_original=('correct_original', 'sum'), correct_remeasured=('correct_remeasured', 'sum'),
        mean_abs_p_true_change=('p_true_change', lambda v: float(np.abs(v).mean())), mean_total_variation=('total_variation', 'mean')).reset_index()
    refm = pd.read_csv(E010 / 'summary_by_model.csv', encoding='utf-8-sig')
    jm = agg.merge(refm, on=['white', 'target', 'model'], suffixes=('', '_e010'), validate='one_to_one')
    for c in ('prediction_changed', 'correct_original', 'correct_remeasured', 'mean_abs_p_true_change', 'mean_total_variation'):
        checks[f'model_summary_max_abs_diff__{c}'] = float((jm[c] - jm[c + '_e010']).abs().max())
    # 확률 변화의 직접 재계산(저장된 확률 벡터에서)
    tv = []
    for r in pred.itertuples():
        cl = config.TARGETS[r.target]
        po = np.array([getattr(r, f'p_original_{c}') for c in cl]); pn = np.array([getattr(r, f'p_remeasured_{c}') for c in cl])
        tv.append(0.5 * np.abs(pn - po).sum())
    checks['total_variation_max_abs_diff'] = float(np.abs(np.array(tv) - pred['total_variation'].to_numpy()).max())
    overall = pred.groupby(['white', 'target']).agg(
        n=('model', 'size'), agreement_rate=('prediction_changed', lambda v: float(1 - v.mean())), correct_original=('correct_original', 'mean'),
        correct_remeasured=('correct_remeasured', 'mean'), mean_p_true_original=('p_true_original', 'mean'),
        mean_p_true_remeasured=('p_true_remeasured', 'mean'), mean_abs_p_true_change=('p_true_change', lambda v: float(np.abs(v).mean())),
        mean_total_variation=('total_variation', 'mean')).reset_index()
    overall.to_csv(OUT / 'prediction_agreement_overall.csv', index=False, encoding='utf-8-sig')
    by_sample = pred.groupby(['white', 'target', 'physical_id'], sort=False).agg(
        n_models=('model', 'size'), agreement=('prediction_changed', lambda v: int((~v).sum())), correct_original=('correct_original', 'sum'),
        correct_remeasured=('correct_remeasured', 'sum'), mean_p_true_original=('p_true_original', 'mean'),
        mean_p_true_remeasured=('p_true_remeasured', 'mean'), modal_pred_remeasured=('pred_remeasured', lambda v: v.value_counts().idxmax()),
        n_modal_pred_remeasured=('pred_remeasured', lambda v: int(v.value_counts().iloc[0]))).reset_index()
    by_sample.to_csv(OUT / 'prediction_agreement_by_sample.csv', index=False, encoding='utf-8-sig')
    return {'checks': checks, 'metrics': mine, 'device': dev, 'overall': overall, 'pred': pred}


# ----------------------------------------------------------------------------- 2. 식별 대조

def matching(fabric, rep, idx_old, fab_dc, rep_dc) -> pd.DataFrame:
    A, B = shapes(fab_dc), shapes(rep_dc)
    group, order_no, pid_all = fabric['group_id'].to_numpy(), fabric['measure_order'].to_numpy(), fabric['physical_id'].to_numpy()
    rows, detail = [], []
    for i, pid in enumerate(rep['physical_id']):
        true = idx_old[i]
        same = group == group[true]
        near_time = np.abs(order_no - order_no[true]) <= 3
        for name in A:
            dist = np.sqrt(((A[name] - B[name][i]) ** 2).mean(1)) * 100
            order = np.argsort(dist)
            rank = int(np.where(order == true)[0][0]) + 1
            in_master = np.flatnonzero(same)[np.argsort(dist[same])]
            orig_to_others = np.sqrt(((A[name][same] - A[name][true]) ** 2).mean(1)) * 100
            rows.append({'physical_id': pid, 'representation': name, 'distance_to_own_original_pct': float(dist[true]),
                         'rank_of_own_original_among_1678': rank, 'rank_of_own_original_within_master': int(np.where(in_master == true)[0][0]) + 1,
                         'n_colours_in_master': int(same.sum()),
                         'best_match': pid_all[order[0]], 'best_match_distance_pct': float(dist[order[0]]), 'best_match_same_master': bool(same[order[0]]),
                         'second_match': pid_all[order[1]], 'second_match_distance_pct': float(dist[order[1]]),
                         'third_match': pid_all[order[2]], 'third_match_distance_pct': float(dist[order[2]]),
                         'best_match_within_master': pid_all[in_master[0]], 'best_within_master_distance_pct': float(dist[in_master[0]]),
                         'best_match_among_adjacent_in_measure_order': pid_all[np.flatnonzero(near_time)[np.argmin(dist[near_time])]],
                         'best_adjacent_distance_pct': float(dist[near_time].min()),
                         'median_distance_original_to_other_colours_of_master_pct': float(np.median(orig_to_others[orig_to_others > 0]))})
            if pid in ('22-28', '22-32'):
                detail += [{'physical_id': pid, 'representation': name, 'candidate': pid_all[k], 'candidate_group': group[k],
                            'candidate_measure_order': int(order_no[k]), 'distance_pct': float(dist[k]),
                            'rank_among_1678': int(np.where(order == k)[0][0]) + 1} for k in np.flatnonzero(same | near_time)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'match_ranks.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(detail).to_csv(OUT / 'match_candidates_polyester_022.csv', index=False, encoding='utf-8-sig')
    return df


# ----------------------------------------------------------------------------- 3. MASTER 022 안에서의 위치와 DB 기록

def master_022(fabric, rep, idx_old, fab_dc, rep_dc) -> dict:
    A, B = shapes(fab_dc), shapes(rep_dc)
    gid = fabric['group_id'].to_numpy()[idx_old[list(rep['physical_id']).index('22-32')]]
    m = np.flatnonzero(fabric['group_id'].to_numpy() == gid)
    frames = load_repeats('v1')
    rows = []
    for name in ('log_shape_nir6', 'log_shape_vis12', 'device_gain_free', 'log_shape_all18'):
        med = np.median(A[name][m], axis=0)
        d = np.sqrt(((A[name][m] - med) ** 2).mean(1)) * 100
        for k, dk in zip(m, d):
            rows.append({'representation': name, 'physical_id': fabric['physical_id'][k], 'measurement': 'original',
                         'distance_to_master_median_pct': float(dk), 'percentile_within_master': float((d <= dk).mean() * 100)})
        for pid in ('22-28', '22-32'):
            i = list(rep['physical_id']).index(pid)
            dn = float(np.sqrt(((B[name][i] - med) ** 2).mean()) * 100)
            rows.append({'representation': name, 'physical_id': pid, 'measurement': 'remeasured', 'distance_to_master_median_pct': dn,
                         'percentile_within_master': float((d <= dn).mean() * 100)})
    pos = pd.DataFrame(rows)
    pos.to_csv(OUT / 'master_022_position.csv', index=False, encoding='utf-8-sig')
    # 반복 3프레임의 일치도(기존 측정): 채널별 CV의 최댓값과 프레임 간 모양 차이
    fr = []
    for k in m:
        x = frames.loc[frames['sample_id'] == fabric['sample_id'][k], cols('raw')].to_numpy(float)
        L = np.log(np.clip(x, 0.5, None)); L = L - L.mean(1, keepdims=True)
        fr.append({'physical_id': fabric['physical_id'][k], 'n_frames': len(x), 'min_raw_count': float(x.mean(0).min()),
                   'max_channel_cv_pct': float((x.std(0, ddof=1) / x.mean(0)).max() * 100),
                   'frame_shape_rms_pct': float(np.sqrt(((L - L.mean(0)) ** 2).mean()) * 100)})
    fr = pd.DataFrame(fr)
    fr.to_csv(OUT / 'master_022_original_frame_consistency.csv', index=False, encoding='utf-8-sig')

    # DB 원본 기록
    con = open_readonly(config.source_file('v2', 'sqlite'))
    sids = rep.loc[rep['physical_id'].isin(['22-28', '22-32']), 'sample_id'].tolist()
    q = ','.join('?' * len(sids))
    runs = pd.read_sql_query(f"""SELECT t.sample_id, r.id AS run_id, r.label, r.experiment_mode, r.status, r.valid, r.attempt, r.reason, r.created, r.qc,
                                        r.approval_note, r.invalidated_note, r.parent_run_id, r.context, r.calibration_id
                                 FROM runs r JOIN tasks t ON t.id = r.task_id WHERE t.sample_id IN ({q}) ORDER BY r.created""", con, params=sids)
    runs['qc_status'] = runs['qc'].map(lambda s: json.loads(s)['status'] if s else None)
    runs['qc_reasons'] = runs['qc'].map(lambda s: '; '.join(json.loads(s).get('reasons', [])) if s else None)
    queue = pd.read_sql_query(f"""SELECT q.id, t.sample_id, q.reason, q.created, q.status FROM remeasure_queue q JOIN tasks t ON t.id = q.task_id
                                  WHERE t.sample_id IN (SELECT sample_id FROM samples WHERE group_id = ?)""", con, params=[gid])
    # 같은 MASTER를 재던 시간대(13:55~14:03 UTC)의 거부·재측정 기록
    t0, t1 = fabric.loc[m, 'measured_at_utc'].min(), fabric.loc[m, 'measured_at_utc'].max()
    other = pd.read_sql_query("""SELECT r.id AS run_id, r.label, r.status, r.valid, r.attempt, r.created, t.sample_id FROM runs r LEFT JOIN tasks t ON t.id = r.task_id
                                 WHERE r.created BETWEEN ? AND ? AND NOT (r.status='complete' AND r.valid=1) ORDER BY r.created""", con, params=[t0, t1])
    rr = pd.read_sql_query("""SELECT id AS run_id, label, context, created, qc, preset_id FROM runs WHERE experiment_mode='PRELIMINARY' AND kind='SAMPLE'
                              AND valid=1 AND status='complete' AND calibration_id = ? ORDER BY created""", con, params=[config.source_config('v2')['new_calibration_id']])
    rr['context_sample'] = rr['context'].map(lambda s: json.loads(s).get('sample', ''))
    rr['seconds_since_previous'] = pd.to_datetime(rr['created'], utc=True, format='ISO8601').diff().dt.total_seconds()
    con.close()
    runs.drop(columns=['qc']).to_csv(OUT / 'db_runs_22-28_22-32_original.csv', index=False, encoding='utf-8-sig')
    other.to_csv(OUT / 'db_nonvalid_runs_during_master_022.csv', index=False, encoding='utf-8-sig')
    rr.drop(columns=['qc', 'context']).assign(mapped_physical_id=rep['physical_id'].to_numpy()).to_csv(OUT / 'db_reproducibility_runs.csv', index=False, encoding='utf-8-sig')
    get = lambda name, pid, meas: float(pos[(pos['representation'] == name) & (pos['physical_id'] == pid) & (pos['measurement'] == meas)]['percentile_within_master'].iloc[0])  # noqa: E731
    return {'master_id': gid, 'n_colours': int(len(m)),
            'original_runs': runs[['sample_id', 'label', 'status', 'valid', 'attempt', 'qc_status', 'created']].to_dict(orient='records'),
            'remeasure_queue_entries_for_master': int(len(queue)), 'nonvalid_runs_during_master_window': other.to_dict(orient='records'),
            'frame_consistency_22-32': fr[fr['physical_id'] == '22-32'].iloc[0].to_dict(),
            'frame_consistency_master_median': {'max_channel_cv_pct': float(fr['max_channel_cv_pct'].median()), 'frame_shape_rms_pct': float(fr['frame_shape_rms_pct'].median())},
            'nir_shape_percentile_within_master': {f'{pid}|{meas}': get('log_shape_nir6', pid, meas) for pid in ('22-28', '22-32') for meas in ('original', 'remeasured')},
            'vis_shape_percentile_within_master': {f'{pid}|{meas}': get('log_shape_vis12', pid, meas) for pid in ('22-28', '22-32') for meas in ('original', 'remeasured')},
            'reproducibility_run_gaps_s': dict(zip(rep['physical_id'], rr['seconds_since_previous'].round(1)))}


# ----------------------------------------------------------------------------- 4. 예비 측정(보조)

def preliminary_pairs(fabric, dark, fab_dc) -> pd.DataFrame:
    """본실험 전(2026-12-09 08:45~08:52 UTC) 예비 Calibration에서 잰 Run 6개. status=awaiting_warning, valid=0 이라 공식 데이터가 아니다.
    실물 대응은 운영자가 적은 실험명(예: N_W_39_2 → 39-2)에서 읽은 추정이다. 스펙트럼 순위로 뒷받침되는지 함께 적는다."""
    con = open_readonly(config.source_file('v2', 'sqlite'))
    runs = pd.read_sql_query("""SELECT r.id, r.label, r.created, r.status, r.valid, r.preset_id, r.calibration_id, r.context, r.actual_conditions FROM runs r
                                WHERE r.kind='SAMPLE' AND r.experiment_mode='PRELIMINARY' AND r.valid=0 AND r.calibration_id IS NOT NULL ORDER BY r.created""", con)
    prod = con.execute("SELECT actual_conditions FROM runs WHERE experiment_mode='PRODUCTION' AND valid=1 LIMIT 1").fetchone()[0]
    snap = {cid: json.loads(s) for cid, s in con.execute('SELECT id, snapshot FROM calibrations')}
    rows = []
    A = shapes(fab_dc)
    pid_all = fabric['physical_id'].to_numpy()
    for r in runs.itertuples():
        mt = re.fullmatch(r'[A-Z]+_[WD]_0*(\d+)_0*(\d+)', r.label)
        if not mt:
            continue
        pid = f'{int(mt.group(1))}-{int(mt.group(2))}'
        if pid not in set(pid_all):
            continue
        raw = np.array([json.loads(p[0])['raw'] for p in con.execute('SELECT payload FROM frames WHERE run_id=? ORDER BY number', [r.id])], dtype=float)
        if len(raw) == 0:
            continue
        dc = raw.mean(0) - np.array(snap[r.calibration_id]['dark_raw'])
        k = int(np.flatnonzero(pid_all == pid)[0])
        S = shapes(dc[None, :])
        v = np.log(fab_dc[k] / dc)                                # 예비 → 본측정
        share, offs = device_share(v)
        row = {'run_label': r.label, 'presumed_physical_id': pid, 'presumed_group_id': fabric['group_id'][k], 'label_minor5': fabric['label_minor5'][k],
               'preliminary_created_utc': r.created, 'production_measured_at_utc': fabric['measured_at_utc'][k], 'status': r.status, 'valid': r.valid,
               'n_frames': len(raw), 'same_actual_conditions_as_production': json.loads(r.actual_conditions) == json.loads(prod),
               'context': r.context, 'raw_level_change_pct': float(v.mean() * 100), 'raw_shape_sd_pct': float(v.std() * 100),
               'between_device_share': share, **{f'offset_{d}_pct': o * 100 for d, o in zip(DEVICES, offs)}}
        for name in ('log_shape_all18', 'device_gain_free'):
            dist = np.sqrt(((A[name] - S[name][0]) ** 2).mean(1)) * 100
            order = np.argsort(dist)
            row.update({f'{name}__distance_to_presumed_pct': float(dist[k]), f'{name}__rank_of_presumed': int(np.where(order == k)[0][0]) + 1,
                        f'{name}__best_match': pid_all[order[0]]})
        rows.append(row)
    con.close()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'preliminary_vs_production_pairs.csv', index=False, encoding='utf-8-sig')
    return df


# ----------------------------------------------------------------------------- 5. White 대 Raw 반사실 분해

def counterfactual(fabric, rep, wmd, idx_old, fab_dc, rep_dc) -> pd.DataFrame:
    folds = load_folds('v1')
    groups = fabric['split_group_id'].to_numpy()
    batch = fabric['calibration_batch_no'].to_numpy()
    common = wmd.loc[[1, 2, 3, 4]].to_numpy().mean(0)
    Xtrain = {'per_batch': fab_dc / wmd.loc[batch].to_numpy() * 100, 'common': fab_dc / common * 100}
    assert np.allclose(Xtrain['per_batch'], fabric[cols('refl')].to_numpy(float), atol=1e-6)
    ob = rep['original_calibration_batch_no'].to_numpy()
    W_old, W_new = wmd.loc[ob].to_numpy(), wmd.loc[[5] * len(rep)].to_numpy()
    cond = {'per_batch': {'original (기존 Raw ÷ 기존 White)': fab_dc[idx_old] / W_old * 100,
                          'raw_only (재측정 Raw ÷ 기존 White)': rep_dc / W_old * 100,
                          'white_only (기존 Raw ÷ 5차 White)': fab_dc[idx_old] / W_new * 100,
                          'remeasured (재측정 Raw ÷ 5차 White)': rep_dc / W_new * 100},
            'common': {'original (기존 Raw ÷ 공통 White)': fab_dc[idx_old] / common * 100,
                       'remeasured (재측정 Raw ÷ 공통 White)': rep_dc / common * 100}}
    assert np.allclose(cond['per_batch']['remeasured (재측정 Raw ÷ 5차 White)'], rep[cols('refl')].to_numpy(float), atol=1e-6)
    fold_of_rep = np.array([dict(zip(folds['group_id'], folds['outer_fold']))[g] for g in rep['split_group_id']])
    rows = []
    for target in ('major3', 'minor5'):
        classes = list(config.TARGETS[target])
        y = np.array([classes.index(v) for v in fabric[f'label_{target}']])
        y_rep = np.array([classes.index(v) for v in rep[f'label_{target}']])
        for white in ('per_batch', 'common'):
            for k, train, test in outer_splits(groups, folds):
                sel = np.flatnonzero(fold_of_rep == k)
                if len(sel) == 0:
                    continue
                assert not set(groups[train]) & set(rep['split_group_id'].to_numpy()[sel])
                for mkey, signal in list(FIXED.items()) + [('lda', 'refl|standard')]:
                    prep = pp.parse_signal(signal)[1]
                    pre = pp.make_preprocessor(prep).fit(Xtrain[white][train])
                    model = LinearDiscriminantAnalysis() if mkey == 'lda' else MODELS[mkey].build(dict(MODELS[mkey].defaults), 0, 'cpu')
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        model.fit(np.asarray(pre.transform(Xtrain[white][train]), dtype=np.float32), y[train])
                        for cname, X in cond[white].items():
                            P = model.predict_proba(np.asarray(pre.transform(X[sel]), dtype=np.float32))
                            for a, i in enumerate(sel):
                                rows.append({'target': target, 'white': white, 'model': mkey, 'signal': signal, 'outer_fold': int(k),
                                             'physical_id': rep['physical_id'][i], 'original_batch': int(ob[i]), 'y_true': classes[y_rep[i]],
                                             'condition': cname.split(' ')[0], 'condition_ko': cname, 'pred': classes[int(P[a].argmax())],
                                             'p_true': float(P[a, y_rep[i]]), **{f'p_{c}': float(P[a, j]) for j, c in enumerate(classes)}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'counterfactual_white_vs_raw.csv', index=False, encoding='utf-8-sig')
    pb = df[df['white'] == 'per_batch'].pivot_table(index=['target', 'model', 'physical_id', 'y_true'], columns='condition', values='p_true').reset_index()
    pr = df[df['white'] == 'per_batch'].pivot_table(index=['target', 'model', 'physical_id'], columns='condition', values='pred', aggfunc='first').reset_index()
    pb = pb.merge(pr, on=['target', 'model', 'physical_id'], suffixes=('_p_true', '_pred'))
    pb['dp_total'] = pb['remeasured_p_true'] - pb['original_p_true']
    pb['dp_raw_only'] = pb['raw_only_p_true'] - pb['original_p_true']
    pb['dp_white_only'] = pb['white_only_p_true'] - pb['original_p_true']
    pb['changed_total'] = pb['remeasured_pred'] != pb['original_pred']
    pb['changed_by_raw_only'] = pb['raw_only_pred'] != pb['original_pred']
    pb['changed_by_white_only'] = pb['white_only_pred'] != pb['original_pred']
    pb.to_csv(OUT / 'counterfactual_white_vs_raw_by_sample.csv', index=False, encoding='utf-8-sig')
    summ = pb.groupby(['target', 'model']).agg(n=('physical_id', 'size'), changed_total=('changed_total', 'sum'), changed_by_raw_only=('changed_by_raw_only', 'sum'),
                                              changed_by_white_only=('changed_by_white_only', 'sum'), correct_original=('original_pred', lambda v: 0),
                                              mean_dp_total=('dp_total', 'mean'), mean_dp_raw_only=('dp_raw_only', 'mean'), mean_dp_white_only=('dp_white_only', 'mean'),
                                              mean_abs_dp_raw_only=('dp_raw_only', lambda v: float(np.abs(v).mean())),
                                              mean_abs_dp_white_only=('dp_white_only', lambda v: float(np.abs(v).mean()))).reset_index()
    for c in ('original', 'raw_only', 'white_only', 'remeasured'):
        summ[f'correct_{c}'] = pb.groupby(['target', 'model']).apply(lambda d, c=c: int((d[f'{c}_pred'] == d['y_true']).sum()), include_groups=False).to_numpy()
    summ.to_csv(OUT / 'counterfactual_white_vs_raw_summary.csv', index=False, encoding='utf-8-sig')
    return df


# ----------------------------------------------------------------------------- 6. 특징 공간 이동

def feature_space(fabric, rep, wmd, idx_old, fab_dc, rep_dc) -> tuple[pd.DataFrame, dict]:
    batch = fabric['calibration_batch_no'].to_numpy()
    common = wmd.loc[[1, 2, 3, 4]].to_numpy().mean(0)
    ob = rep['original_calibration_batch_no'].to_numpy()
    reps = {'per_batch': (fab_dc / wmd.loc[batch].to_numpy() * 100, fab_dc[idx_old] / wmd.loc[ob].to_numpy() * 100, rep_dc / wmd.loc[[5] * len(rep)].to_numpy() * 100),
            'common': (fab_dc / common * 100, fab_dc[idx_old] / common * 100, rep_dc / common * 100)}
    keep = ~np.isin(fabric['split_group_id'].to_numpy(), rep['split_group_id'].unique())      # 재측정 MASTER 5개는 축을 만드는 데 쓰지 않는다
    minor = fabric['label_minor5'].to_numpy()
    classes = list(config.MINOR5_CLASSES)
    rows, plot = [], {}
    for white, (Xf, Xo, Xn) in reps.items():
        sc = StandardScaler().fit(Xf[keep])
        Zf, Zo, Zn = sc.transform(Xf), sc.transform(Xo), sc.transform(Xn)
        lda = LinearDiscriminantAnalysis(solver='svd', store_covariance=True).fit(Zf[keep], minor[keep])
        pca = PCA(n_components=5, random_state=0).fit(Zf[keep])
        Lf, Lo, Ln = lda.transform(Zf), lda.transform(Zo), lda.transform(Zn)      # 4개 판별 축. 축 안에서 군내 공분산이 단위행렬에 가깝다
        Pf, Po, Pn = pca.transform(Zf), pca.transform(Zo), pca.transform(Zn)
        cent = {c: Lf[keep & (minor == c)].mean(0) for c in classes}
        # 군내 흩어짐의 척도: 같은 MASTER 안 색상들이 MASTER 중심에서 떨어진 거리(판별 공간)
        gm = pd.DataFrame(Lf[keep]).groupby(fabric['split_group_id'].to_numpy()[keep]).transform('mean').to_numpy()
        within_master = float(np.sqrt(((Lf[keep] - gm) ** 2).sum(1)).mean())
        between_cc = float(np.linalg.norm(cent['cotton'] - cent['cotton_polyester']))
        pooled_pc_sd = Pf[keep].std(0)
        for i, pid in enumerate(rep['physical_id']):
            do = {c: float(np.linalg.norm(Lo[i] - cent[c])) for c in classes}
            dn = {c: float(np.linalg.norm(Ln[i] - cent[c])) for c in classes}
            t = rep['label_minor5'][i]
            po, pn = lda.predict_proba(Zo[[i]])[0], lda.predict_proba(Zn[[i]])[0]
            u = (cent['cotton'] - cent['cotton_polyester']) / between_cc
            rows.append({'white': white, 'physical_id': pid, 'y_true': t, 'original_batch': int(ob[i]),
                         'lda_shift_norm': float(np.linalg.norm(Ln[i] - Lo[i])), 'lda_shift_over_mean_within_master_spread': float(np.linalg.norm(Ln[i] - Lo[i]) / within_master),
                         'nearest_centroid_original': min(do, key=do.get), 'nearest_centroid_remeasured': min(dn, key=dn.get),
                         'dist_true_centroid_original': do[t], 'dist_true_centroid_remeasured': dn[t],
                         'dist_cotton_centroid_original': do['cotton'], 'dist_cotton_centroid_remeasured': dn['cotton'],
                         'dist_cotton_polyester_centroid_original': do['cotton_polyester'], 'dist_cotton_polyester_centroid_remeasured': dn['cotton_polyester'],
                         'shift_along_cp_to_cotton_axis': float((Ln[i] - Lo[i]) @ u), 'cp_to_cotton_centroid_distance': between_cc,
                         'lda_pred_original': classes[int(np.argmax(po))] if list(lda.classes_) == sorted(classes) else lda.classes_[int(np.argmax(po))],
                         'lda_pred_remeasured': lda.classes_[int(np.argmax(pn))],
                         'lda_p_true_original': float(po[list(lda.classes_).index(t)]), 'lda_p_true_remeasured': float(pn[list(lda.classes_).index(t)]),
                         **{f'pca_shift_pc{k + 1}_in_sd': float((Pn[i, k] - Po[i, k]) / pooled_pc_sd[k]) for k in range(3)},
                         'ld1_original': float(Lo[i, 0]), 'ld2_original': float(Lo[i, 1]), 'ld1_remeasured': float(Ln[i, 0]), 'ld2_remeasured': float(Ln[i, 1])})
            rows[-1]['lda_pred_original'] = lda.classes_[int(np.argmax(po))]
        plot[white] = {'Lf': Lf, 'keep': keep, 'Lo': Lo, 'Ln': Ln, 'cent': cent, 'evr': lda.explained_variance_ratio_, 'within_master': within_master}
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'feature_space_shift.csv', index=False, encoding='utf-8-sig')
    return df, plot


# ----------------------------------------------------------------------------- 그림

def figures(fabric, rep, idx_old, fab_dc, rep_dc, wmd, cf, fs, fs_plot) -> None:
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    plotting.setup()
    common = wmd.loc[[1, 2, 3, 4]].to_numpy().mean(0)
    x = np.arange(18)
    pids = list(rep['physical_id'])
    # 그림 1: 폴리 22-28, 22-32 — 같은 MASTER의 다른 색 사이에서
    gid = fabric['group_id'].to_numpy()[idx_old[pids.index('22-32')]]
    m = np.flatnonzero(fabric['group_id'].to_numpy() == gid)
    fig, axes = plotting.new_figure(12.0, 7.0, ncols=2, nrows=2, gridspec_kw={'width_ratios': [1.3, 1]})
    data = []
    devcol = {'AS72651': plotting.SERIES[0], 'AS72652': plotting.SERIES[1], 'AS72653': plotting.SERIES[2]}
    for row, pid in enumerate(('22-28', '22-32')):
        i = pids.index(pid)
        ax = axes[row, 0]
        for k in m:
            ax.plot(x, fab_dc[k] / common * 100, color=plotting.GRID, lw=0.8, zorder=1)
        ax.plot(x, fab_dc[idx_old[i]] / common * 100, color=plotting.SERIES[0], marker='o', label='기존 측정(2차 배치)', zorder=3)
        ax.plot(x, rep_dc[i] / common * 100, color=plotting.SERIES[7], marker='o', label='재측정(5차 배치)', zorder=3)
        ax.plot([], [], color=plotting.AXIS, lw=1.2, label=f'같은 MASTER({gid})의 다른 색 {len(m) - 1}개')
        ax.set_yscale('log'); ax.set_xticks(x, W, rotation=60, fontsize=7.5); ax.set_ylabel('공통 White 반사율 (%, 로그축)')
        plotting.top_legend(ax, f'{pid}: 기존 측정과 재측정', ncol=3, fontsize=7.5)
        ax = axes[row, 1]
        v = np.log(rep_dc[i] / fab_dc[idx_old[i]]) * 100
        ax.bar(x, v, color=[devcol[DEVICE_OF[w]] for w in W], width=0.72)
        ax.axhline(0, color=plotting.AXIS, lw=0.8)
        ax.set_xticks(x, W, rotation=60, fontsize=7.5); ax.set_ylabel('Dark 차감 Raw의 변화 ln(재측정/기존) × 100')
        share, _ = device_share(v)
        ax.set_title(f'{pid}: 채널별 Raw 변화 (칩 사이 몫 {share * 100:.0f}%)', fontsize=10, pad=24)
        ax.legend(handles=[Line2D([], [], marker='s', ls='', color=c, label=d) for d, c in devcol.items()], loc='lower left', bbox_to_anchor=(0, 1.0),
                  ncol=3, fontsize=7.5, borderaxespad=0.2)
        data += [{'physical_id': pid, 'wavelength': w, 'device': DEVICE_OF[w], 'original_common_white_refl': fab_dc[idx_old[i], j] / common[j] * 100,
                  'remeasured_common_white_refl': rep_dc[i, j] / common[j] * 100, 'raw_log_change_x100': v[j]} for j, w in enumerate(W)]
    plotting.caption(fig, '왼쪽 회색 선은 같은 MASTER의 다른 색상(기존 측정). 공통 White 반사율은 Dark 차감 Raw를 1~4차 평균 White로 나눈 값이라 배치별 White의 차이가 들어 있지 않다.\n'
                          '22-28은 칩 단위로 묶여 움직였고(같은 색 막대끼리 같은 방향), 22-32는 칩과 무관하게 가시광 채널이 서로 반대로 움직였다. 재측정은 시료당 1회뿐이다.')
    plotting.save_all(fig, OUT / 'fig_polyester_022_original_vs_remeasured.png', data=pd.DataFrame(data))

    # 그림 2: 판별 공간에서의 이동
    fig, axes = plotting.new_figure(12.0, 5.6, ncols=2)
    data = []
    for ax, white in zip(axes, ('per_batch', 'common')):
        P = fs_plot[white]
        minor = fabric['label_minor5'].to_numpy()
        for c in config.MINOR5_CLASSES:
            mk = P['keep'] & (minor == c)
            ax.scatter(P['Lf'][mk, 0], P['Lf'][mk, 1], s=4, color=plotting.CLASS_COLOR[c], alpha=0.25, linewidths=0, rasterized=True)
        for i, pid in enumerate(pids):
            c = plotting.CLASS_COLOR[rep['label_minor5'][i]]
            ax.annotate('', xy=P['Ln'][i, :2], xytext=P['Lo'][i, :2], arrowprops=dict(arrowstyle='->', color=plotting.INK, lw=1.1))
            ax.scatter(*P['Lo'][i, :2], s=120, color=c, edgecolors=plotting.INK, linewidths=0.8, zorder=4)
            ax.text(*P['Lo'][i, :2], str(i + 1), ha='center', va='center_baseline', fontsize=6.5, fontweight='bold', color='white', zorder=5,
                    path_effects=[pe.withStroke(linewidth=1.2, foreground=plotting.INK)])
            data.append({'white': white, 'physical_id': pid, 'ld1_original': P['Lo'][i, 0], 'ld2_original': P['Lo'][i, 1],
                         'ld1_remeasured': P['Ln'][i, 0], 'ld2_remeasured': P['Ln'][i, 1]})
        ax.set_xlabel(f"LD1 ({P['evr'][0] * 100:.0f}%)"); ax.set_ylabel(f"LD2 ({P['evr'][1] * 100:.0f}%)")
        ax.legend(handles=[Line2D([], [], marker='o', ls='', color=plotting.CLASS_COLOR[c], markersize=5, label=plotting.CLASS_KO[c]) for c in config.MINOR5_CLASSES],
                  loc='lower left', bbox_to_anchor=(0, 1.0), ncol=5, fontsize=7.5, borderaxespad=0.2, columnspacing=0.8, handletextpad=0.2)
        ax.set_title(f"반사율({'배치별 White' if white == 'per_batch' else '공통 White'})의 판별 공간", pad=24, fontsize=10)
    key = '  '.join(f'{i + 1}={pid}' for i, pid in enumerate(pids))
    plotting.caption(fig, '옅은 점은 원단(재측정 MASTER 5개를 빼고 축을 만들었다). 번호 있는 점은 재측정 시료의 기존 측정, 화살표 끝이 재측정이다. 색은 정답 소분류.\n'
                          f'번호: {key}\n'
                          '배치별 White에서는 면·폴리 2개(51-5, 51-12)가 면 쪽으로 움직인다. 공통 White에서는 폴리 2개(22-28, 22-32)를 뺀 8개의 이동이 짧다. LD 4개 중 2개만 그렸다.')
    plotting.save_all(fig, OUT / 'fig_feature_space_shift.png', data=pd.DataFrame(data))

    # 그림 3: White 대 Raw 반사실 — 정답 확률
    d0 = cf[(cf['white'] == 'per_batch') & (cf['model'].isin(['logreg', 'lightgbm']))]
    order = ['original', 'raw_only', 'white_only', 'remeasured']
    ko = ['기존', 'Raw만\n재측정', 'White만\n5차', '재측정']
    fig, axes = plotting.new_figure(12.0, 5.6, ncols=4)
    k = 0
    for target in ('major3', 'minor5'):
        for mkey in ('logreg', 'lightgbm'):
            ax = axes[k]; k += 1
            d = d0[(d0['target'] == target) & (d0['model'] == mkey)]
            M = d.pivot(index='physical_id', columns='condition', values='p_true').loc[pids, order].to_numpy()
            ok = (d.pivot(index='physical_id', columns='condition', values='pred').loc[pids, order].to_numpy()
                  == d.drop_duplicates('physical_id').set_index('physical_id').loc[pids, 'y_true'].to_numpy()[:, None])
            ax.imshow(M, cmap=plotting.SEQ, vmin=0, vmax=1, aspect='auto')
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    ax.text(b, a, f'{M[a, b]:.2f}' + ('' if ok[a, b] else ' x'), ha='center', va='center', fontsize=7,
                            color='white' if M[a, b] > 0.6 else plotting.INK)
            ax.set_xticks(range(4), ko, fontsize=7.5); ax.set_yticks(range(len(pids)), pids if k == 1 else [''] * len(pids), fontsize=8)
            ax.grid(False)
            ax.set_title(f"{'대분류' if target == 'major3' else '소분류'} · {MODELS[mkey].name}", fontsize=9.5)
    plotting.caption(fig, '칸의 숫자는 정답 클래스의 확률, x는 오답. 각 시료는 그 MASTER가 학습에 없던 Outer Fold의 고정 설정 모델(로지스틱 refl|standard, LightGBM refl|original)로 평가했다.\n'
                          '"Raw만 재측정" = 재측정 Raw를 기존 배치 White로 나눈 값, "White만 5차" = 기존 Raw를 5차 White로 나눈 값. 시료 10개·MASTER 5개. 재측정은 학습에 쓰지 않았다.')
    plotting.save_all(fig, OUT / 'fig_counterfactual_white_vs_raw.png', data=d0)


# ----------------------------------------------------------------------------- 실행

def proposed_measurements(fabric) -> pd.DataFrame:
    """추가 측정 제안 목록(프로토콜 (a)). 정답·모델 결과를 쓰지 않는 규칙으로 고른다.
    - 기존 재측정 MASTER 5개: 이미 두 번 잰 색상 2개씩(세 번째 시점).
    - 예비 측정이 있는 MASTER 2개(NAT-C-001, SYN-P-023): 예비 Run의 실험명에 적힌 색상 2개씩.
    - 새 MASTER 7개: 2차 배치 나일론 3개 전부, 가장 얇은 폴리(SYN-P-021), 혼방 3개(색상 수가 가장 많은 면·나일론, 면 함량이 가장 높은·색상 수가 가장 많은 면·폴리).
      색상은 MASTER 안 VIS 평균 반사율의 90% 분위(밝음)와 10% 분위(어두움)에 가장 가까운 순위의 것.
    실물이 없으면 같은 MASTER의 이웃 분위 색상으로 바꾸고 바꾼 사실을 기록한다."""
    vis = fabric[[f'refl_{w}' for w in config.VIS_WAVELENGTHS]].to_numpy(float).mean(1)
    f = fabric.assign(vis_mean_refl=vis)
    fixed = {'NAT-C-011': ('existing_remeasured', ['11-10', '11-62']), 'SYN-P-022': ('existing_remeasured', ['22-28', '22-32']),
             'SYN-N-039': ('existing_remeasured', ['39-2', '39-25']), 'BL-CP-051': ('existing_remeasured', ['51-5', '51-12']),
             'BL-CN-043': ('existing_remeasured', ['43-4', '43-24']), 'NAT-C-001': ('preliminary_measured', ['1-2', '1-22']),
             'SYN-P-023': ('preliminary_measured', ['23-14', '23-44'])}
    m = f.drop_duplicates('group_id').set_index('group_id')
    n_col = f.groupby('group_id').size()
    cn, cpm = m[m['label_minor5'] == 'cotton_nylon'].index, m[m['label_minor5'] == 'cotton_polyester'].index
    new = ([g for g in m.index if m.loc[g, 'label_minor5'] == 'nylon' and m.loc[g, 'calibration_batch_no'] == 2]
           + [m[m['label_minor5'] == 'polyester']['meta_thickness_mm'].astype(float).idxmin()]
           + [n_col[[g for g in cn if g not in fixed]].idxmax()]
           + [m.loc[[g for g in cpm if g not in fixed], 'meta_cotton_pct'].astype(float).idxmax()]
           + [n_col[[g for g in cpm if g not in fixed]].idxmax()])
    rows = []
    for g in list(fixed) + list(dict.fromkeys(new)):
        d = f[f['group_id'] == g].sort_values('vis_mean_refl').reset_index(drop=True)
        if g in fixed:
            why, ids = fixed[g]
            picks = [(pid, 'bright' if i == 0 else 'dark') for i, pid in enumerate(ids)]
        else:
            why = 'new_master'
            picks = [(d['physical_id'].iloc[int(round(0.9 * (len(d) - 1)))], 'bright'), (d['physical_id'].iloc[int(round(0.1 * (len(d) - 1)))], 'dark')]
        for pid, tone in picks:
            r = d[d['physical_id'] == pid].iloc[0]
            rows.append({'group_id': g, 'label_minor5': r['label_minor5'], 'original_batch': int(r['calibration_batch_no']), 'physical_id': pid, 'sample_id': r['sample_id'],
                         'tone': tone, 'vis_mean_refl_original_pct': float(r['vis_mean_refl']), 'n_colours_in_master': len(d),
                         'thickness_mm': r['meta_thickness_mm'], 'coating': r['meta_coating'], 'cotton_pct': r['meta_cotton_pct'], 'why_selected': why})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'proposed_remeasurement_samples.csv', index=False, encoding='utf-8-sig')
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fabric, rep, wmd, dark, idx_old, fab_dc, rep_dc = load_all()
    rc = recheck(fabric, rep, wmd, dark, idx_old, fab_dc, rep_dc)
    mt = matching(fabric, rep, idx_old, fab_dc, rep_dc)
    m22 = master_022(fabric, rep, idx_old, fab_dc, rep_dc)
    pre = preliminary_pairs(fabric, dark, fab_dc)
    cf = counterfactual(fabric, rep, wmd, idx_old, fab_dc, rep_dc)
    fs, fs_plot = feature_space(fabric, rep, wmd, idx_old, fab_dc, rep_dc)
    figures(fabric, rep, idx_old, fab_dc, rep_dc, wmd, cf, fs, fs_plot)
    prop = proposed_measurements(fabric)

    pred = rc['pred']
    cp = pred[pred['physical_id'].isin(['51-5', '51-12'])]
    cp_table = cp.groupby(['white', 'target', 'physical_id']).agg(
        n_models=('model', 'size'), correct_original=('correct_original', 'sum'), correct_remeasured=('correct_remeasured', 'sum'),
        remeasured_called_cotton_or_natural=('pred_remeasured', lambda v: int(v.isin(['cotton', 'natural']).sum())),
        original_called_cotton_or_natural=('pred_original', lambda v: int(v.isin(['cotton', 'natural']).sum())),
        mean_p_true_original=('p_true_original', 'mean'), mean_p_true_remeasured=('p_true_remeasured', 'mean')).reset_index()
    cp_table.to_csv(OUT / 'cotton_polyester_51_summary.csv', index=False, encoding='utf-8-sig')
    cp[['white', 'target', 'model', 'physical_id', 'outer_fold', 'signal', 'y_true', 'pred_original', 'pred_remeasured', 'p_true_original', 'p_true_remeasured']]\
        .to_csv(OUT / 'cotton_polyester_51_by_model.csv', index=False, encoding='utf-8-sig')
    summ_cf = pd.read_csv(OUT / 'counterfactual_white_vs_raw_summary.csv', encoding='utf-8-sig')
    key = lambda name: mt[mt['representation'] == name].set_index('physical_id')  # noqa: E731
    summary = {
        'experiment_id': 'E-019', 'git_commit': git_commit(), 'n_samples': int(len(rep)), 'n_masters': int(rep['split_group_id'].nunique()),
        'masters': sorted(rep['split_group_id'].unique()), 'recheck': rc['checks'],
        'prediction_agreement_overall': rc['overall'].to_dict(orient='records'),
        'match_rank_of_own_original': {name: key(name)['rank_of_own_original_among_1678'].to_dict() for name in mt['representation'].unique()},
        'match_distance_to_own_original_pct': {name: key(name)['distance_to_own_original_pct'].round(2).to_dict() for name in mt['representation'].unique()},
        'match_22-32': mt[mt['physical_id'] == '22-32'].to_dict(orient='records'),
        'master_022': m22,
        'preliminary_pairs': pre.drop(columns=['context']).to_dict(orient='records') if len(pre) else [],
        'counterfactual_summary': summ_cf.to_dict(orient='records'),
        'feature_space': fs.to_dict(orient='records'),
        'cotton_polyester_51': cp_table.to_dict(orient='records'),
        'proposed_remeasurement': {'n_samples': int(len(prop)), 'n_masters': int(prop['group_id'].nunique()),
                                   'masters_by_class': prop.drop_duplicates('group_id')['label_minor5'].value_counts().to_dict()},
        'limits': ['재측정 시료 10개는 MASTER 5개(소분류당 1개)에서 2개씩이다. 나일론은 3차 배치 MASTER 하나, 폴리는 SYN-P-022 하나뿐이다.',
                   '재측정은 시료당 Run 1회다. 같은 Calibration 안에서 다시 놓고 잰 반복이 없어 놓임새의 변동과 배치의 변동을 가를 수 없다.',
                   '반사실 분해는 고정 설정의 단순 모델 3종에 대한 것이며, 다른 모델로 일반화하지 않는다.',
                   '예비 측정 쌍은 승인되지 않은 Run이고 실물 대응이 실험명 문자열에서 읽은 추정이다. 결론에 쓰지 않는다.',
                   '이 자료로 소재 신호와 배치 효과의 비율을 분리했다고 말할 수 없다.'],
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    pd.set_option('display.width', 250)
    print(json.dumps(rc['checks'], indent=1))
    print(mt[mt['representation'].isin(['log_shape_all18', 'device_gain_free'])][['physical_id', 'representation', 'distance_to_own_original_pct',
          'rank_of_own_original_among_1678', 'rank_of_own_original_within_master', 'best_match', 'best_match_distance_pct']].round(2).to_string(index=False))
    print(summ_cf.round(3).to_string(index=False))
    print(fs[['white', 'physical_id', 'y_true', 'nearest_centroid_original', 'nearest_centroid_remeasured', 'lda_shift_over_mean_within_master_spread',
              'shift_along_cp_to_cotton_axis', 'lda_p_true_original', 'lda_p_true_remeasured']].round(2).to_string(index=False))
    if len(pre):
        print(pre[['run_label', 'presumed_physical_id', 'same_actual_conditions_as_production', 'raw_level_change_pct', 'raw_shape_sd_pct', 'between_device_share',
                   'log_shape_all18__rank_of_presumed', 'device_gain_free__rank_of_presumed', 'device_gain_free__distance_to_presumed_pct']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
