"""E-018: Calibration 교란 심층 분석. 산출물: reports/calibration_v2/

7.1 Calibration 자체의 변화: DB의 Calibration 11개 전부(생성 시각, 비교 대상, 저장된 Drift)를 읽어 White·Dark 기준값의
    배치 간 차이, 채널별 평균·SD·CV, 센서 칩별 변화, 시간에 따른 Drift를 정리한다. 종료 PTFE Drift 1.117%를 DB 값에서 다시 계산한다.
7.2 Calibration과 소재의 연관: 배치 × 소재·MASTER 교차표, Cramér's V, 배치만 아는 기준 모델, 분광값으로 배치 맞히기.
7.3 PCA(표현 5종) × 색칠 7종.
7.4 배치를 통째로 빼는 평가(Leave-One-Batch-Out)가 가능한지의 표. 점수는 내지 않는다.

모델은 진단용 단순 모델(로지스틱 회귀, StandardScaler, C=1, 시드 0)만 쓴다. 튜닝·선택 없음.
재현성 재측정 10개와 의류는 어떤 적합에도 들어가지 않는다. 원본 DB는 open_readonly로만 연다.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from silsok import config, plotting
from silsok import preprocessing as pp
from silsok.dataset import load_samples
from silsok.experiment import git_commit
from silsok.source_verify import open_readonly, wal_state
from silsok.splits import load_folds, outer_splits

OUT = config.REPORTS_DIR / 'calibration_v2'
W = list(config.WAVELENGTHS)
DEVICE_OF = {w: d for d, ws in config.SENSOR_DEVICE.items() for w in ws}
DEVICES = list(config.SENSOR_DEVICE)
ROLE_KO = {'preliminary': '예비(본실험 전)', 'pre_batch': '배치 직전 1차 보정', 'measurement_batch': '측정 배치', 'closing_check': '종료 확인'}


# ----------------------------------------------------------------------------- 공통 계산

def drift_pct(white, dark, white_ref, dark_ref) -> np.ndarray:
    """계측 프로그램이 저장한 White Drift와 같은 정의: Dark를 뺀 White의 상대 변화(%)."""
    return ((np.asarray(white) - np.asarray(dark)) / (np.asarray(white_ref) - np.asarray(dark_ref)) - 1.0) * 100.0


def device_share(v: np.ndarray, n_perm: int = 5000, seed: int = 0) -> dict:
    """18채널 변화 벡터 v의 채널 간 분산 중 센서 칩 3개의 평균 차이가 차지하는 몫과, 채널-칩 배정을 섞은 귀무분포에서의 p.
    우연일 때의 기댓값은 (3−1)/(18−1) = 2/17 ≈ 0.118."""
    v = np.asarray(v, dtype=float)
    lab = np.array([DEVICES.index(DEVICE_OF[w]) for w in W])
    c = v - v.mean()
    total = float((c ** 2).sum())
    if total == 0:
        return {'between_device_share': np.nan, 'permutation_p': np.nan, **{f'offset_{d}_pct': np.nan for d in DEVICES}}

    def share(labels):
        return sum((labels == k).sum() * c[labels == k].mean() ** 2 for k in range(3)) / total
    obs = share(lab)
    rng = np.random.default_rng(seed)
    null = np.array([share(rng.permutation(lab)) for _ in range(n_perm)])
    return {'between_device_share': float(obs), 'permutation_p': float((1 + (null >= obs).sum()) / (1 + n_perm)),
            **{f'offset_{d}_pct': float(c[lab == k].mean()) for k, d in enumerate(DEVICES)}}


def cramers_v(table: pd.DataFrame) -> dict:
    """Cramér's V와 편향 보정값(Bergsma 2013). 표의 칸이 독립 표본의 개수일 때만 검정의 의미가 있다."""
    t = table.to_numpy(dtype=float)
    n = t.sum()
    exp = t.sum(1, keepdims=True) @ t.sum(0, keepdims=True) / n
    chi2 = float(((t - exp) ** 2 / exp).sum())
    r, k = t.shape
    phi2 = chi2 / n
    v = np.sqrt(phi2 / min(r - 1, k - 1))
    phi2c = max(0.0, phi2 - (r - 1) * (k - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return {'n': int(n), 'rows': r, 'cols': k, 'chi2': chi2, 'cramers_v': float(v), 'cramers_v_bias_corrected': float(np.sqrt(phi2c / min(rc - 1, kc - 1)))}


def conditional_entropy(table: pd.DataFrame) -> float:
    """H(열 | 행), 비트. 0이면 행(배치)을 알면 열(소재)이 정해진다."""
    t = table.to_numpy(dtype=float)
    p = t / t.sum()
    pr = p.sum(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(-np.nansum(np.where(p > 0, p * np.log2(p / pr), 0.0)))


# ----------------------------------------------------------------------------- 7.1

def load_calibrations() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """DB의 Calibration 전부. 반환: (Calibration당 1행, Calibration × 파장 긴 표, 기준 Run의 프레임별 Raw)."""
    db = config.source_file('v2', 'sqlite')
    assert wal_state(db)['wal_bytes'] == 0
    con = open_readonly(db)
    cal = pd.read_sql_query('SELECT id, created, dark_run_id, white_run_id, boot_id, optical_key, compared_to, snapshot FROM calibrations ORDER BY created', con)
    cal['compared_to'] = cal['compared_to'].astype(object).where(cal['compared_to'].notna(), None)
    used = pd.read_sql_query("""SELECT calibration_id, experiment_mode, status, valid, COUNT(*) AS runs, MIN(created) AS first_run, MAX(created) AS last_run
                                FROM runs WHERE kind='SAMPLE' AND calibration_id IS NOT NULL GROUP BY 1,2,3,4""", con)
    frames = {}
    for rid in pd.concat([cal['white_run_id'], cal['dark_run_id']]):
        rows = con.execute('SELECT number, created, payload FROM frames WHERE run_id=? ORDER BY number', [rid]).fetchall()
        frames[rid] = (np.array([json.loads(p)['raw'] for _, _, p in rows], dtype=float), [c for _, c, _ in rows])
    ptfe = pd.read_sql_query("""SELECT r.id, r.label, r.calibration_id, r.created, r.status, r.valid FROM runs r
                                WHERE r.kind='SAMPLE' AND r.label LIKE '%PTFE%' ORDER BY r.created""", con)
    ptfe_rows = []
    for r in ptfe.itertuples():
        refl = [json.loads(x[0]) for x in con.execute('SELECT raw FROM corrections WHERE run_id=? ORDER BY number', [r.id]) if x[0]]
        raw = [json.loads(x[0])['raw'] for x in con.execute('SELECT payload FROM frames WHERE run_id=? ORDER BY number', [r.id])]
        if refl:
            m, raw_m = np.mean(refl, axis=0), np.mean(raw, axis=0)
            ptfe_rows += [{'run_label': r.label, 'calibration_id': r.calibration_id, 'created_utc': r.created, 'status': r.status, 'valid': r.valid,
                           'n_frames': len(refl), 'wavelength': w, 'ptfe_relative_reflectance_pct': m[i], 'raw_mean': raw_m[i]} for i, w in enumerate(W)]
    con.close()

    batch_of = dict(load_samples('v1').drop_duplicates('calibration_id')[['calibration_id', 'calibration_batch_no']].itertuples(index=False, name=None))
    src = config.source_config('v2')
    batch_of[src['new_calibration_id']] = 5
    snap = {r.id: json.loads(r.snapshot) for r in cal.itertuples()}
    head, long = [], []
    for i, r in enumerate(cal.itertuples()):
        s = snap[r.id]
        role = ('measurement_batch' if r.id in batch_of else 'closing_check' if r.id == src['closing_calibration_id'] else 'preliminary' if i == 0 else 'pre_batch')
        u = used[used['calibration_id'] == r.id]
        prod = u[(u['experiment_mode'] == 'PRODUCTION') & (u['valid'] == 1)]
        stored = (s.get('drift') or {}).get('raw')
        recomputed = None if r.compared_to is None else drift_pct(s['white_raw'], s['dark_raw'], snap[r.compared_to]['white_raw'], snap[r.compared_to]['dark_raw'])
        wf, wt = frames[r.white_run_id]
        df_, _ = frames[r.dark_run_id]
        assert np.allclose(wf.mean(0), s['white_raw']) and np.allclose(df_.mean(0), s['dark_raw'])
        t = np.arange(len(wf))
        trend = np.array([np.polyfit(t, wf[:, j], 1)[0] * (len(wf) - 1) / wf[:, j].mean() * 100 if len(wf) > 2 else np.nan for j in range(18)])
        dt = None if r.compared_to is None else (pd.Timestamp(r.created) - pd.Timestamp(cal.set_index('id').loc[r.compared_to, 'created'])).total_seconds() / 60
        head.append({'order': i + 1, 'calibration_id': r.id, 'created_utc': r.created, 'created_kst': pd.Timestamp(r.created).tz_convert('Asia/Seoul').strftime('%m-%d %H:%M:%S'),
                     'role': role, 'batch_no': batch_of.get(r.id), 'boot_id': r.boot_id, 'compared_to': r.compared_to,
                     'same_boot_as_compared': (s.get('drift_status') or {}).get('same_boot'), 'minutes_since_compared': dt,
                     'quality_status': s['quality']['status'], 'white_frames': len(wf), 'dark_frames': len(df_),
                     'production_valid_sample_runs': int(prod['runs'].sum()), 'first_sample_run_utc': u['first_run'].min() if len(u) else None,
                     'last_sample_run_utc': u['last_run'].max() if len(u) else None,
                     'stored_drift_max_abs_pct': None if stored is None else float(np.max(np.abs(stored))),
                     'stored_drift_max_wavelength': None if stored is None else W[int(np.argmax(np.abs(stored)))],
                     'recomputed_drift_max_abs_pct': None if recomputed is None else float(np.max(np.abs(recomputed))),
                     'recompute_max_abs_diff_vs_stored': None if stored is None else float(np.max(np.abs(recomputed - np.array(stored)))),
                     'drift_rms_pct': None if recomputed is None else float(np.sqrt(np.mean(recomputed ** 2))),
                     **({} if recomputed is None else device_share(recomputed))})
        for j, w in enumerate(W):
            long.append({'order': i + 1, 'calibration_id': r.id, 'role': role, 'batch_no': batch_of.get(r.id), 'wavelength': w, 'device': DEVICE_OF[w],
                         'dark_raw': s['dark_raw'][j], 'white_raw': s['white_raw'][j], 'white_minus_dark': s['white_raw'][j] - s['dark_raw'][j],
                         'white_frame_sd': float(wf[:, j].std(ddof=1)), 'white_frame_cv_pct': float(wf[:, j].std(ddof=1) / wf[:, j].mean() * 100),
                         'white_trend_first_to_last_frame_pct': float(trend[j]), 'dark_frame_sd': float(df_[:, j].std(ddof=1)),
                         'stored_drift_vs_compared_pct': None if stored is None else stored[j],
                         'recomputed_drift_vs_compared_pct': None if recomputed is None else float(recomputed[j])})
    return pd.DataFrame(head), pd.DataFrame(long), {'ptfe_checks': pd.DataFrame(ptfe_rows), 'snapshots': snap, 'frames': frames, 'cal': cal}


def calibration_change(head: pd.DataFrame, long: pd.DataFrame) -> dict:
    out = {}
    wmd = long.pivot(index='order', columns='wavelength', values='white_minus_dark')[W]
    dark = long.pivot(index='order', columns='wavelength', values='dark_raw')[W]
    order_of_batch = {int(b): int(o) for o, b in zip(head['order'], head['batch_no']) if pd.notna(b)}
    closing = int(head.loc[head['role'] == 'closing_check', 'order'].iloc[0])
    names = {**{f'batch{b}': o for b, o in order_of_batch.items()}, 'closing_check': closing}
    B = pd.DataFrame({n: wmd.loc[o] for n, o in names.items()}).T          # 행 = 배치, 열 = 파장
    D = pd.DataFrame({n: dark.loc[o] for n, o in names.items()}).T
    b14 = [f'batch{b}' for b in (1, 2, 3, 4)]
    b15 = b14 + ['batch5']
    common = B.loc[b14].mean()
    # 채널별 통계
    stats = pd.DataFrame({'wavelength': W, 'device': [DEVICE_OF[w] for w in W],
                          'white_minus_dark_mean_b1to4': common.to_numpy(), 'white_minus_dark_sd_b1to4': B.loc[b14].std(ddof=1).to_numpy(),
                          'white_cv_pct_b1to4': (B.loc[b14].std(ddof=1) / common * 100).to_numpy(),
                          'white_cv_pct_b1to5': (B.loc[b15].std(ddof=1) / B.loc[b15].mean() * 100).to_numpy(),
                          'white_range_pct_b1to5': ((B.loc[b15].max() - B.loc[b15].min()) / B.loc[b15].mean() * 100).to_numpy(),
                          'white_cv_pct_all11': (wmd.std(ddof=1) / wmd.mean() * 100).to_numpy(),
                          'dark_mean_all11': dark.mean().to_numpy(), 'dark_sd_all11': dark.std(ddof=1).to_numpy(),
                          'dark_min_all11': dark.min().to_numpy(), 'dark_max_all11': dark.max().to_numpy(),
                          'dark_as_pct_of_white': (dark.mean() / wmd.mean() * 100).to_numpy(),
                          **{f'{n}_vs_common_pct': ((B.loc[n] / common - 1) * 100).to_numpy() for n in B.index},
                          **{f'{n}_vs_batch1_pct': ((B.loc[n] / B.loc['batch1'] - 1) * 100).to_numpy() for n in B.index if n != 'batch1'}})
    stats.to_csv(OUT / 'white_dark_by_channel.csv', index=False, encoding='utf-8-sig')
    # 배치 쌍별 차이와 칩 분해
    rows = []
    for a, b in itertools.combinations(list(B.index), 2):
        v = (B.loc[b] / B.loc[a] - 1).to_numpy() * 100
        rows.append({'from': a, 'to': b, 'max_abs_pct': float(np.abs(v).max()), 'wavelength_of_max': W[int(np.abs(v).argmax())],
                     'rms_pct': float(np.sqrt((v ** 2).mean())), 'mean_pct': float(v.mean()), 'shape_sd_pct': float(v.std(ddof=1)), **device_share(v)})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / 'white_batch_pair_differences.csv', index=False, encoding='utf-8-sig')
    # 칩별 평균(공통 White 대비)
    dev = pd.DataFrame([{'reference': n, 'device': d, 'mean_vs_common_pct': float(np.mean([(B.loc[n, w] / common[w] - 1) * 100 for w in ws])),
                         'sd_within_device_pct': float(np.std([(B.loc[n, w] / common[w] - 1) * 100 for w in ws], ddof=1))}
                        for n in B.index for d, ws in config.SENSOR_DEVICE.items()])
    dev.to_csv(OUT / 'white_by_device.csv', index=False, encoding='utf-8-sig')
    # 시간 Drift: 연속 Calibration 사이
    tr = head[head['compared_to'].notna()].copy()
    tr['kind'] = np.where(~tr['same_boot_as_compared'].astype(bool), 'different_boot',
                          np.where(tr['minutes_since_compared'] < 10, 'same_boot_within_10min', 'same_boot_over_30min'))
    tr.to_csv(OUT / 'drift_between_consecutive_calibrations.csv', index=False, encoding='utf-8-sig')
    by_kind = tr.groupby('kind').agg(n=('order', 'size'), minutes_min=('minutes_since_compared', 'min'), minutes_max=('minutes_since_compared', 'max'),
                                     max_abs_min=('recomputed_drift_max_abs_pct', 'min'), max_abs_max=('recomputed_drift_max_abs_pct', 'max'),
                                     rms_mean=('drift_rms_pct', 'mean'), device_share_mean=('between_device_share', 'mean')).reset_index()
    by_kind.to_csv(OUT / 'drift_by_transition_kind.csv', index=False, encoding='utf-8-sig')
    out.update({'B': B, 'D': D, 'common': common, 'stats': stats, 'pairs': pairs, 'dev': dev, 'transitions': tr, 'by_kind': by_kind})
    return out


# ----------------------------------------------------------------------------- 7.2

def representations(s: pd.DataFrame, wmd: pd.DataFrame, dark: pd.DataFrame) -> dict[str, np.ndarray]:
    """행 = 원단 시료. wmd·dark의 행 = 배치 번호. 공통 White 반사율 = Dark 차감 Raw ÷ (1~4차 평균 White) × 100."""
    b = s['calibration_batch_no'].to_numpy()
    raw = s[[f'raw_{w}' for w in W]].to_numpy(float)
    refl = s[[f'refl_{w}' for w in W]].to_numpy(float)
    raw_dc = raw - dark.loc[b].to_numpy()
    common = raw_dc / wmd.loc[[1, 2, 3, 4]].to_numpy().mean(0) * 100
    assert np.allclose(refl, raw_dc / wmd.loc[b].to_numpy() * 100, rtol=1e-6, atol=1e-6), '반사율 = Dark 차감 Raw ÷ 배치 White 관계가 맞지 않음'
    return {'raw': raw, 'raw_dark_corrected': raw_dc, 'refl_per_batch_white': refl, 'refl_common_white': common,
            'refl_per_batch_white_snv': pp.SNV().transform(refl), 'refl_common_white_snv': pp.SNV().transform(common)}


def association(s: pd.DataFrame) -> dict:
    m = s.drop_duplicates('group_id')
    out, rows = {}, []
    for unit, frame in (('sample', s), ('master', m)):
        for target in ('label_minor5', 'label_major3'):
            t = pd.crosstab(frame['calibration_batch_no'], frame[target])
            t.to_csv(OUT / f'crosstab_batch_x_{target[6:]}__{unit}.csv', encoding='utf-8-sig')
            rows.append({'unit': unit, 'target': target[6:], **cramers_v(t), 'H_material_given_batch_bits': conditional_entropy(t),
                         'H_batch_given_material_bits': conditional_entropy(t.T),
                         'accuracy_material_from_batch_majority': float(t.max(axis=1).sum() / t.to_numpy().sum()),
                         'accuracy_batch_from_material_majority': float(t.max(axis=0).sum() / t.to_numpy().sum())})
    bm = s.groupby(['group_id', 'label_minor5', 'calibration_batch_no']).size().rename('n_samples').reset_index()
    bm.to_csv(OUT / 'batch_x_master.csv', index=False, encoding='utf-8-sig')
    out['masters_in_multiple_batches'] = int((bm.groupby('group_id')['calibration_batch_no'].nunique() > 1).sum())
    out['masters_per_batch_and_class'] = pd.crosstab(m['calibration_batch_no'], m['label_minor5']).to_dict()
    assoc = pd.DataFrame(rows)
    assoc.to_csv(OUT / 'association_batch_material.csv', index=False, encoding='utf-8-sig')
    out['table'] = assoc
    # 세션·날짜
    sess = s.groupby(['calibration_batch_no', 'session_id', 'boot_id', 'measured_date_kst']).agg(
        n=('sample_id', 'size'), masters=('group_id', 'nunique'), classes=('label_minor5', lambda v: '|'.join(sorted(set(v)))),
        first_utc=('measured_at_utc', 'min'), last_utc=('measured_at_utc', 'max')).reset_index()
    sess.to_csv(OUT / 'batch_session_composition.csv', index=False, encoding='utf-8-sig')
    out['sessions'] = sess
    return out


def _cv_predict(X, y, groups, folds):
    pred = np.empty(len(y), dtype=object)
    for _, tr, te in outer_splits(groups, folds):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        pred[te] = clf.fit(X[tr], y[tr]).predict(X[te])
    return pred


def batch_prediction(s: pd.DataFrame, reps: dict) -> pd.DataFrame:
    """분광값으로 배치를 맞힐 수 있는가(MASTER 단위 외부 5-Fold, 진단용 로지스틱 회귀). 소재와 배치가 겹쳐 있으므로
    '소재만 알 때'와 '모델이 예측한 소재로 배치를 댈 때'의 값을 기준선으로 함께 낸다."""
    folds = load_folds('v1')
    g, batch, minor = s['split_group_id'].to_numpy(), s['calibration_batch_no'].to_numpy().astype(str), s['label_minor5'].to_numpy()
    rows = []
    # 기준선: 소재 라벨만으로 배치(학습 Fold의 다수 배치)
    pred = np.empty(len(batch), dtype=object)
    for _, tr, te in outer_splits(g, folds):
        maj = pd.Series(batch[tr]).groupby(minor[tr]).agg(lambda v: v.value_counts().idxmax())
        pred[te] = maj.loc[minor[te]].to_numpy()
    rows.append({'input': '(기준선) 정답 소분류만 알 때', 'accuracy': accuracy_score(batch, pred), 'balanced_accuracy': balanced_accuracy_score(batch, pred),
                 'macro_f1': f1_score(batch, pred, average='macro'), 'nylon_batch2_recall': float((pred[(minor == 'nylon') & (batch == '2')] == '2').mean()),
                 'nylon_batch3_recall': float((pred[(minor == 'nylon') & (batch == '3')] == '3').mean())})
    for name, X in reps.items():
        pb = _cv_predict(X, batch, g, folds)
        pm = _cv_predict(X, minor, g, folds)
        via = np.empty(len(batch), dtype=object)                              # 예측한 소재 → 배치(학습 Fold의 다수 배치)
        for _, tr, te in outer_splits(g, folds):
            maj = pd.Series(batch[tr]).groupby(minor[tr]).agg(lambda v: v.value_counts().idxmax())
            via[te] = maj.reindex(pm[te]).to_numpy()
        ny2, ny3 = (minor == 'nylon') & (batch == '2'), (minor == 'nylon') & (batch == '3')
        rows.append({'input': name, 'accuracy': accuracy_score(batch, pb), 'balanced_accuracy': balanced_accuracy_score(batch, pb),
                     'macro_f1': f1_score(batch, pb, average='macro'), 'nylon_batch2_recall': float((pb[ny2] == '2').mean()),
                     'nylon_batch3_recall': float((pb[ny3] == '3').mean()),
                     'material_minor5_accuracy_same_model': accuracy_score(minor, pm),
                     'batch_accuracy_via_predicted_material': accuracy_score(batch, via),
                     'batch_right_material_wrong': float(((pb == batch) & (pm != minor)).mean()),
                     'material_right_batch_wrong': float(((pb != batch) & (pm == minor)).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'batch_prediction_from_spectra.csv', index=False, encoding='utf-8-sig')
    return df


def nylon_batch_discrimination(s: pd.DataFrame, reps: dict) -> pd.DataFrame:
    """나일론 안에서 2차 대 3차(MASTER 단위 LOGO). 소재가 같은 유일한 배치 대조. 귀무분포: 나일론 MASTER 16개 중 3개를 '2차'로 표시하는
    560가지 전부(E-001과 같은 방법). 여기서는 표현(Raw, 배치별 White, 공통 White)별 값을 추가로 낸다."""
    ny = (s['label_minor5'] == 'nylon').to_numpy()
    g = s['split_group_id'].to_numpy()[ny]
    y = (s['calibration_batch_no'].to_numpy()[ny] == 2).astype(int)
    masters = np.unique(g)
    true_set = frozenset(np.unique(g[y == 1]))
    rows = []
    # raw_dark_corrected는 refl_common_white의 채널별 상수배라 표준화 뒤 같은 입력이다(한 번만 계산한다).
    for name in ('raw', 'refl_per_batch_white', 'refl_common_white', 'refl_per_batch_white_snv', 'refl_common_white_snv'):
        X = reps[name][ny]

        def ba(labels):
            pred = np.empty(len(labels), dtype=int)
            for m in masters:
                te = g == m
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced'))
                pred[te] = clf.fit(X[~te], labels[~te]).predict(X[te])
            return balanced_accuracy_score(labels, pred)
        obs = ba(y)
        null = np.array([ba(np.isin(g, combo).astype(int)) for combo in itertools.combinations(masters, 3)])
        rows.append({'representation': name, 'balanced_accuracy': obs, 'null_n': len(null), 'null_median': float(np.median(null)),
                     'null_p95': float(np.quantile(null, 0.95)), 'p_value': float((null >= obs - 1e-12).mean()),
                     'true_batch2_masters': '|'.join(sorted(true_set))})
        print(f'[nylon batch] {name}: BA {obs:.3f} p {rows[-1]["p_value"]:.3f}', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'nylon_batch_discrimination_by_representation.csv', index=False, encoding='utf-8-sig')
    return df


def white_share_of_class_contrast(s: pd.DataFrame, reps: dict, wmd: pd.DataFrame) -> pd.DataFrame:
    """배치가 다른 클래스 쌍의 평균 스펙트럼 모양 차이를 채널별로: 배치별 White 반사율에서의 차이 = 공통 White 반사율에서의 차이 − White 기준값의 차이.
    산술적 분해이며, 성능 가운데 배치 효과가 차지하는 비율이 아니다. 모양 = ln(반사율)에서 시료별 채널 평균을 뺀 값. MASTER 평균을 먼저 낸다."""
    g, minor, batch = s['split_group_id'].to_numpy(), s['label_minor5'].to_numpy(), s['calibration_batch_no'].to_numpy()

    def shape(X):
        L = np.log(np.clip(X, 1e-6, None))
        return L - L.mean(1, keepdims=True)
    sp, sc = shape(reps['refl_per_batch_white']), shape(reps['refl_common_white'])
    lw = np.log(wmd.to_numpy())
    lw = pd.DataFrame(lw - lw.mean(1, keepdims=True), index=wmd.index, columns=W)

    def master_means(S, mask):
        return pd.DataFrame(S[mask]).groupby(g[mask]).mean().to_numpy()
    rows = []
    pairs = [('cotton', 1, 'cotton_polyester', 4), ('cotton', 1, 'cotton_nylon', 4), ('cotton', 1, 'polyester', 2), ('polyester', 2, 'nylon', 3),
             ('nylon', 3, 'cotton_nylon', 4), ('nylon', 2, 'nylon', 3), ('polyester', 2, 'nylon', 2), ('cotton_nylon', 4, 'cotton_polyester', 4)]
    for ca, ba_, cb, bb in pairs:
        ma, mb = (minor == ca) & (batch == ba_), (minor == cb) & (batch == bb)
        Pa, Pb, Ca, Cb = master_means(sp, ma), master_means(sp, mb), master_means(sc, ma), master_means(sc, mb)
        dp, dc = (Pb.mean(0) - Pa.mean(0)) * 100, (Cb.mean(0) - Ca.mean(0)) * 100
        dw = (lw.loc[bb] - lw.loc[ba_]).to_numpy() * 100
        pooled_sd = np.sqrt((Ca.var(0, ddof=1) * (len(Ca) - 1) + Cb.var(0, ddof=1) * (len(Cb) - 1)) / max(len(Ca) + len(Cb) - 2, 1)) * 100
        for j, w in enumerate(W):
            rows.append({'class_a': ca, 'batch_a': ba_, 'class_b': cb, 'batch_b': bb, 'n_masters_a': len(Ca), 'n_masters_b': len(Cb), 'wavelength': w,
                         'shape_diff_per_batch_white_pct': dp[j], 'shape_diff_common_white_pct': dc[j], 'white_shape_diff_pct': dw[j],
                         'identity_residual_pct': dp[j] - (dc[j] - dw[j]), 'between_master_sd_within_class_pct': pooled_sd[j],
                         'white_diff_over_between_master_sd': abs(dw[j]) / pooled_sd[j] if pooled_sd[j] > 0 else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'class_contrast_vs_white_difference.csv', index=False, encoding='utf-8-sig')
    return df


# ----------------------------------------------------------------------------- 7.3

def pca_views(s: pd.DataFrame, reps: dict) -> pd.DataFrame:
    from matplotlib.lines import Line2D
    plotting.setup()
    import matplotlib.pyplot as plt
    views = ['raw_dark_corrected', 'refl_per_batch_white', 'refl_common_white', 'refl_per_batch_white_snv', 'refl_common_white_snv']
    ko = {'raw_dark_corrected': 'Dark 차감 Raw', 'refl_per_batch_white': '반사율(배치별 White)', 'refl_common_white': '반사율(공통 White)',
          'refl_per_batch_white_snv': '반사율(배치별 White) + SNV', 'refl_common_white_snv': '반사율(공통 White) + SNV'}
    bright = s[[f'refl_{w}' for w in config.VIS_WAVELENGTHS]].to_numpy(float).mean(1)
    sess_codes = {v: i for i, v in enumerate(s.sort_values('measured_at_utc')['session_id'].unique())}
    master_codes = {v: i for i, v in enumerate(sorted(s['group_id'].unique()))}
    coat_vals = sorted(s['meta_coating'].astype(str).unique())
    rows, scores_all = [], []
    rng = np.random.default_rng(0)
    order = rng.permutation(len(s))
    for name in views:
        Z = StandardScaler().fit_transform(reps[name])
        p = PCA(n_components=5, random_state=0).fit(Z)
        sc = p.transform(Z)
        scores_all.append(pd.DataFrame({'representation': name, 'sample_id': s['sample_id'], 'group_id': s['group_id'], 'label_major3': s['label_major3'],
                                        'label_minor5': s['label_minor5'], 'calibration_batch_no': s['calibration_batch_no'], 'session_id': s['session_id'],
                                        'meta_coating': s['meta_coating'], 'brightness_vis_mean_refl': bright, 'pc1': sc[:, 0], 'pc2': sc[:, 1], 'pc3': sc[:, 2]}))
        for k in range(3):
            v = sc[:, k]
            eta = lambda lab: float(sum(((v[lab == u].mean() - v.mean()) ** 2) * (lab == u).sum() for u in np.unique(lab)) / ((v - v.mean()) ** 2).sum())  # noqa: E731
            ny = (s['label_minor5'] == 'nylon').to_numpy()
            vn, bn = v[ny], s['calibration_batch_no'].to_numpy()[ny]
            rows.append({'representation': name, 'pc': k + 1, 'explained_variance_ratio': float(p.explained_variance_ratio_[k]),
                         'spearman_with_brightness': float(pd.Series(v).corr(pd.Series(bright), method='spearman')),
                         'eta2_major3': eta(s['label_major3'].to_numpy()), 'eta2_minor5': eta(s['label_minor5'].to_numpy()),
                         'eta2_batch': eta(s['calibration_batch_no'].to_numpy()), 'eta2_master': eta(s['group_id'].to_numpy()),
                         'eta2_session': eta(s['session_id'].to_numpy()), 'eta2_coating': eta(s['meta_coating'].astype(str).to_numpy()),
                         'eta2_batch_within_nylon': float(sum(((vn[bn == u].mean() - vn.mean()) ** 2) * (bn == u).sum() for u in (2, 3)) / ((vn - vn.mean()) ** 2).sum())})
        fig, axes = plotting.new_figure(13.5, 6.6, ncols=4, nrows=2)
        ax = axes.ravel()
        x, y = sc[order, 0], sc[order, 1]
        o = s.iloc[order]
        kw = dict(s=5, linewidths=0, alpha=0.75, rasterized=True)

        def cat(a, values, colors, labels, title, ncol=3):
            for v_, c_ in zip(values, colors):
                m = (a == v_)
                axes_ = ax_cur
                axes_.scatter(x[m], y[m], color=c_, **kw)
            ax_cur.legend(handles=[Line2D([], [], marker='o', ls='', color=c_, markersize=4, label=l_) for c_, l_ in zip(colors, labels)],
                          loc='lower left', bbox_to_anchor=(0, 1.0), ncol=ncol, fontsize=7, borderaxespad=0.2, columnspacing=0.8, handletextpad=0.2)
            ax_cur.set_title(title, fontsize=9.5, pad=8 + 11 * (-(-len(labels) // ncol)))
        ax_cur = ax[0]
        cat(o['label_major3'].to_numpy(), config.MAJOR3_CLASSES, [plotting.CLASS_COLOR[c] for c in config.MAJOR3_CLASSES],
            [plotting.CLASS_KO[c] for c in config.MAJOR3_CLASSES], '소재 대분류')
        ax_cur = ax[1]
        cat(o['label_minor5'].to_numpy(), config.MINOR5_CLASSES, [plotting.CLASS_COLOR[c] for c in config.MINOR5_CLASSES],
            [plotting.CLASS_KO[c] for c in config.MINOR5_CLASSES], '소재 소분류')
        ax_cur = ax[2]
        cat(o['calibration_batch_no'].to_numpy(), [1, 2, 3, 4], plotting.SERIES[4:8], ['1차', '2차', '3차', '4차'], 'Calibration 배치', ncol=4)
        ax_cur = ax[3]
        sv = list(sess_codes)
        cat(o['session_id'].to_numpy(), sv, [plt.get_cmap('tab10')(i) for i in range(len(sv))], [f'S{i + 1}' for i in range(len(sv))], '측정 Session(시간순)', ncol=3)
        ax[4].scatter(x, y, c=[plt.get_cmap('tab20')(master_codes[v_] % 20) for v_ in o['group_id']], **kw)
        ax[4].set_title('MASTER 52개(색은 20색 순환, 묶임만 본다)', fontsize=9.5)
        ax_cur = ax[5]
        cat(o['meta_coating'].astype(str).to_numpy(), coat_vals, plotting.SERIES[:len(coat_vals)], [f'코팅 표기 {v_}' for v_ in coat_vals], '코팅 표기(원단 Excel)')
        h = ax[6].scatter(x, y, c=bright[order], cmap=plotting.SEQ, vmin=0, vmax=np.quantile(bright, 0.99), **kw)
        fig.colorbar(h, ax=ax[6], shrink=0.8, label='VIS 평균 반사율(%)')
        ax[6].set_title('밝기', fontsize=9.5)
        ax[7].axis('off')
        ax[7].text(0.0, 0.95, f'{ko[name]}\n표준화 후 PCA\n\nPC1 {p.explained_variance_ratio_[0] * 100:.1f}%\nPC2 {p.explained_variance_ratio_[1] * 100:.1f}%\n\n'
                   f'시료 1,678개 / MASTER 52개', va='top', fontsize=9.5)
        for a in ax[:7]:
            a.set_xlabel('PC1'); a.set_ylabel('PC2')
        r1, r2 = rows[-3], rows[-2]
        plotting.caption(fig, f"같은 점 배치에 색만 바꿔 칠했다. PC1과 밝기(VIS 평균 반사율)의 Spearman 상관 {r1['spearman_with_brightness']:+.2f}. "
                              f"그룹 평균이 설명하는 분산의 몫(η²) — PC1: 소분류 {r1['eta2_minor5']:.2f}, 배치 {r1['eta2_batch']:.2f}, MASTER {r1['eta2_master']:.2f} / "
                              f"PC2: 소분류 {r2['eta2_minor5']:.2f}, 배치 {r2['eta2_batch']:.2f}, MASTER {r2['eta2_master']:.2f}.\n"
                              '소재와 배치가 겹쳐 있어(면=1차, 폴리=2차, 나일론=2·3차, 혼방=4차) 소재의 η²와 배치의 η²는 함께 움직인다. '
                              '이 그림만으로 배치와 소재를 가를 수 없다. 재현성 재측정·의류는 들어 있지 않다.')
        plotting.save_all(fig, OUT / f'fig_pca__{name}.png', data=scores_all[-1])
    var = pd.DataFrame(rows)
    var.to_csv(OUT / 'pca_variance_partition.csv', index=False, encoding='utf-8-sig')
    return var


def tsne_view(s: pd.DataFrame, reps: dict) -> None:
    """보조: t-SNE(반사율 배치별 White + SNV). 거리·군집 크기는 해석하지 않는다."""
    from matplotlib.lines import Line2D
    from sklearn.manifold import TSNE
    Z = StandardScaler().fit_transform(reps['refl_per_batch_white_snv'])
    emb = TSNE(n_components=2, perplexity=30, init='pca', random_state=0).fit_transform(Z)
    df = pd.DataFrame({'sample_id': s['sample_id'], 'label_minor5': s['label_minor5'], 'calibration_batch_no': s['calibration_batch_no'],
                       'group_id': s['group_id'], 'tsne1': emb[:, 0], 'tsne2': emb[:, 1]})
    fig, axes = plotting.new_figure(10.5, 4.6, ncols=2)
    kw = dict(s=5, linewidths=0, alpha=0.8, rasterized=True)
    for c in config.MINOR5_CLASSES:
        m = (s['label_minor5'] == c).to_numpy()
        axes[0].scatter(emb[m, 0], emb[m, 1], color=plotting.CLASS_COLOR[c], **kw)
    axes[0].legend(handles=[Line2D([], [], marker='o', ls='', color=plotting.CLASS_COLOR[c], markersize=4, label=plotting.CLASS_KO[c]) for c in config.MINOR5_CLASSES],
                   loc='lower left', bbox_to_anchor=(0, 1.0), ncol=5, fontsize=7.5, borderaxespad=0.2, columnspacing=0.8, handletextpad=0.2)
    axes[0].set_title('소재 소분류', pad=22)
    for b, col in zip((1, 2, 3, 4), plotting.SERIES[4:8]):
        m = (s['calibration_batch_no'] == b).to_numpy()
        axes[1].scatter(emb[m, 0], emb[m, 1], color=col, **kw)
    axes[1].legend(handles=[Line2D([], [], marker='o', ls='', color=col, markersize=4, label=f'{b}차') for b, col in zip((1, 2, 3, 4), plotting.SERIES[4:8])],
                   loc='lower left', bbox_to_anchor=(0, 1.0), ncol=4, fontsize=7.5, borderaxespad=0.2, columnspacing=0.8, handletextpad=0.2)
    axes[1].set_title('Calibration 배치', pad=22)
    for a in axes:
        a.set_xlabel('t-SNE 1'); a.set_ylabel('t-SNE 2')
    plotting.caption(fig, 't-SNE(perplexity 30, 시드 0), 입력은 반사율(배치별 White) + SNV의 표준화 값. 보조 그림이다. 군집 사이의 거리와 크기는 해석하지 않는다.\n'
                          '폴리(2차 배치)의 대부분이 따로 모이고 나머지 소재와 배치는 섞여 있다. 소재와 배치가 겹쳐 있어 이 그림으로 둘을 가를 수 없다.')
    plotting.save_all(fig, OUT / 'fig_tsne__refl_per_batch_white_snv.png', data=df)


# ----------------------------------------------------------------------------- 7.4

def lobo_feasibility(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    m = s.drop_duplicates('group_id')
    for b in sorted(s['calibration_batch_no'].unique()):
        te, tr = m[m['calibration_batch_no'] == b], m[m['calibration_batch_no'] != b]
        for target, classes in (('minor5', config.MINOR5_CLASSES), ('major3', config.MAJOR3_CLASSES)):
            col = f'label_{target}'
            held, left = set(te[col]), set(tr[col])
            rows.append({'held_out_batch': int(b), 'target': target, 'held_out_masters': len(te), 'held_out_samples': int((s['calibration_batch_no'] == b).sum()),
                         'classes_in_held_out': '|'.join(c for c in classes if c in held),
                         'held_out_classes_absent_from_training': '|'.join(c for c in classes if c in held and c not in left),
                         'held_out_classes_present_in_training': '|'.join(c for c in classes if c in held and c in left),
                         'masters_shared_between_train_and_test': len(set(te['group_id']) & set(tr['group_id'])),
                         'training_masters_of_shared_classes': {c: int((tr[col] == c).sum()) for c in classes if c in held and c in left},
                         'share_of_held_out_samples_whose_class_is_trainable': float(s.loc[s['calibration_batch_no'] == b, col].isin(left).mean()),
                         'scorable': bool(held <= left)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'leave_one_batch_out_feasibility.csv', index=False, encoding='utf-8-sig')
    return df


# ----------------------------------------------------------------------------- 그림

def figures(head, long, ch) -> None:
    plotting.setup()
    B, common = ch['B'], ch['common']
    x = np.arange(18)
    # 그림 1: 배치별 White(공통 대비 %)와 Dark
    fig, axes = plotting.new_figure(11.5, 4.6, ncols=2, gridspec_kw={'width_ratios': [1.55, 1]})
    ax = axes[0]
    data = []
    styles = {'batch1': (plotting.SERIES[4], '1차(면)'), 'batch2': (plotting.SERIES[5], '2차(폴리+나일론 일부)'), 'batch3': (plotting.SERIES[6], '3차(나일론)'),
              'batch4': (plotting.SERIES[7], '4차(혼방)'), 'batch5': (plotting.INK, '5차(의류·재측정)'), 'closing_check': (plotting.INK2, '종료 확인(5차 37분 뒤)')}
    for n, (col, lab) in styles.items():
        v = (B.loc[n] / common - 1).to_numpy() * 100
        ax.plot(x, v, marker='o', color=col, label=lab, lw=1.6, ls='--' if n == 'closing_check' else '-')
        data += [{'reference': n, 'wavelength': w, 'white_vs_common_pct': v[i]} for i, w in enumerate(W)]
    for i, w in enumerate(W):                                   # 칩 표시
        ax.text(i, ax.get_ylim()[0], {'AS72651': 'A', 'AS72652': 'B', 'AS72653': 'C'}[DEVICE_OF[w]], ha='center', va='bottom', fontsize=7, color=plotting.INK2)
    ax.axhline(0, color=plotting.AXIS, lw=0.8)
    ax.set_xticks(x, W, rotation=60, fontsize=7.5); ax.set_xlabel('파장 (nm)'); ax.set_ylabel('1~4차 평균 White 대비 (%)')
    plotting.top_legend(ax, 'White 기준값(White − Dark)의 배치 간 차이', ncol=3, fontsize=7.5)
    ax = axes[1]
    dk = long.pivot(index='order', columns='wavelength', values='dark_raw')[W]
    ax.bar(x, dk.mean().to_numpy(), color=plotting.SERIES[0], width=0.7)
    ax.errorbar(x, dk.mean().to_numpy(), yerr=[dk.mean().to_numpy() - dk.min().to_numpy(), dk.max().to_numpy() - dk.mean().to_numpy()], fmt='none', ecolor=plotting.INK, lw=1, capsize=2)
    ax.set_xticks(x, W, rotation=60, fontsize=7.5); ax.set_xlabel('파장 (nm)'); ax.set_ylabel('Dark Raw (카운트)')
    ax.set_title('Dark 기준값: Calibration 11개의 평균과 범위', fontsize=10)
    dmean = dk.mean()
    big = [f'{w} nm 약 {dmean[w]:.0f}' for w in dmean.sort_values(ascending=False).index[:2]]
    rest_max = float(dmean.sort_values(ascending=False).iloc[2:].max())
    plotting.caption(fig, '왼쪽: 아래 글자 A·B·C는 센서 칩(A=AS72651, B=AS72652, C=AS72653). 같은 칩의 채널이 함께 움직인다. 배치는 측정 시각순이며 소재와 겹친다.\n'
                          f'오른쪽: Dark는 {dk.min().min():.0f}~{dk.max().max():.0f}카운트({", ".join(big)}, 나머지 {rest_max:.0f} 이하)로 '
                          f'White의 {ch["stats"]["dark_as_pct_of_white"].max():.1f}% 이하다. 막대는 평균, 선은 최소~최대.')
    plotting.save_all(fig, OUT / 'fig_white_dark_by_batch.png', data=pd.DataFrame(data))

    # 그림 2: 연속 Calibration 사이의 Drift
    tr = ch['transitions'].reset_index(drop=True)
    fig, axes = plotting.new_figure(11.5, 4.4, ncols=2, gridspec_kw={'width_ratios': [1.25, 1]})
    ax = axes[0]
    col = {'same_boot_within_10min': plotting.SERIES[2], 'same_boot_over_30min': plotting.SERIES[3], 'different_boot': plotting.SERIES[7]}
    ko = {'same_boot_within_10min': '같은 부팅, 5분 이내', 'same_boot_over_30min': '같은 부팅, 30분 이상 뒤', 'different_boot': '다른 부팅(센서 재시작)'}
    seen = set()
    for i, r in tr.iterrows():
        ax.bar(i, r['recomputed_drift_max_abs_pct'], color=col[r['kind']], width=0.7, label=None if r['kind'] in seen else ko[r['kind']])
        seen.add(r['kind'])
        ax.text(i, r['recomputed_drift_max_abs_pct'] + 0.06, f"{int(r['stored_drift_max_wavelength'])}", ha='center', fontsize=7, color=plotting.INK2)
    ax.axhline(2.0, color=plotting.INK2, lw=0.8, ls=':')
    ax.text(0.45, 2.05, 'Drift 기준 2%', ha='left', va='bottom', fontsize=7, color=plotting.INK2)
    ax.set_xticks(range(len(tr)), [f"{int(o) - 1}→{int(o)}" for o in tr['order']], fontsize=8)
    ax.set_xlabel('Calibration 순번(시간순, 11개)'); ax.set_ylabel('최대 |White Drift| (%)')
    plotting.top_legend(ax, '직전 Calibration 대비 White Drift', ncol=3, fontsize=7.5)
    ax = axes[1]
    for i, r in tr.iterrows():
        ax.scatter(r['minutes_since_compared'], r['drift_rms_pct'], color=col[r['kind']], s=36, zorder=3)
    ax.set_xscale('log'); ax.set_xlabel('직전 Calibration으로부터의 시간 (분, 로그)'); ax.set_ylabel('Drift RMS (18채널, %)')
    ax.set_title('경과 시간과 Drift 크기', fontsize=10)
    plotting.caption(fig, '막대 위 숫자는 Drift가 가장 큰 파장(nm). 점선은 계측 프로그램의 Drift 기준 2%. Drift = (White − Dark)의 직전 Calibration 대비 상대 변화. DB에 저장된 값과 다시 계산한 값이 일치한다.\n'
                          + ' '.join(f"{ko[k]} {int(r_['n'])}번은 {r_['max_abs_min']:.1f}~{r_['max_abs_max']:.1f}%." for k in col
                                     for r_ in [ch['by_kind'].set_index('kind').loc[k]])
                          + ' 전환 10개뿐이며 부팅 변경과 경과 시간이 함께 움직여 둘을 가를 수 없다.')
    plotting.save_all(fig, OUT / 'fig_white_drift_over_time.png', data=tr.drop(columns=['boot_id']))


# ----------------------------------------------------------------------------- 실행

def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--reuse-nylon', action='store_true',
                    help='나일론 2차 대 3차 귀무분포(약 25분)를 다시 계산하지 않고 이미 저장된 nylon_batch_discrimination_by_representation.csv를 읽는다')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    head, long, extra = load_calibrations()
    head.to_csv(OUT / 'calibrations_all.csv', index=False, encoding='utf-8-sig')
    long.to_csv(OUT / 'calibrations_all_by_wavelength.csv', index=False, encoding='utf-8-sig')
    extra['ptfe_checks'].to_csv(OUT / 'ptfe_measured_as_sample.csv', index=False, encoding='utf-8-sig')
    ch = calibration_change(head, long)
    closing = head[head['role'] == 'closing_check'].iloc[0]
    cl = long[long['order'] == closing['order']].set_index('wavelength')
    ref = long[long['calibration_id'] == closing['compared_to']].set_index('wavelength')
    repro = pd.DataFrame({'wavelength': W, 'device': [DEVICE_OF[w] for w in W],
                          'white_raw_batch5': ref.loc[W, 'white_raw'].to_numpy(), 'dark_raw_batch5': ref.loc[W, 'dark_raw'].to_numpy(),
                          'white_raw_closing': cl.loc[W, 'white_raw'].to_numpy(), 'dark_raw_closing': cl.loc[W, 'dark_raw'].to_numpy(),
                          'recomputed_drift_pct': cl.loc[W, 'recomputed_drift_vs_compared_pct'].to_numpy(),
                          'stored_drift_pct': cl.loc[W, 'stored_drift_vs_compared_pct'].to_numpy(),
                          'white_only_ratio_pct': (cl.loc[W, 'white_raw'].to_numpy() / ref.loc[W, 'white_raw'].to_numpy() - 1) * 100,
                          'one_count_as_pct_of_white': 100 / ref.loc[W, 'white_minus_dark'].to_numpy(),
                          'closing_white_frame_cv_pct': cl.loc[W, 'white_frame_cv_pct'].to_numpy()})
    repro['drift_in_counts'] = (repro['white_raw_closing'] - repro['dark_raw_closing']) - (repro['white_raw_batch5'] - repro['dark_raw_batch5'])
    repro.to_csv(OUT / 'closing_ptfe_drift_reproduction.csv', index=False, encoding='utf-8-sig')

    s = load_samples('v1')
    wmd = long[long['batch_no'].notna()].assign(batch_no=lambda d: d['batch_no'].astype(int)).pivot(index='batch_no', columns='wavelength', values='white_minus_dark')[W]
    dark = long[long['batch_no'].notna()].assign(batch_no=lambda d: d['batch_no'].astype(int)).pivot(index='batch_no', columns='wavelength', values='dark_raw')[W]
    reps = representations(s, wmd, dark)
    # 공통 White 반사율은 Dark 차감 Raw의 채널별 상수배다 -> 표준화 뒤에는 같은 입력
    za, zb = StandardScaler().fit_transform(reps['raw_dark_corrected']), StandardScaler().fit_transform(reps['refl_common_white'])
    common_is_rescaled_raw = float(np.abs(za - zb).max())

    assoc = association(s)
    bp = batch_prediction(s, reps)
    contrast = white_share_of_class_contrast(s, reps, wmd.loc[[1, 2, 3, 4]])
    lobo = lobo_feasibility(s)
    var = pca_views(s, reps)
    tsne_view(s, reps)
    figures(head, long, ch)
    nyl_path = OUT / 'nylon_batch_discrimination_by_representation.csv'
    nyl = pd.read_csv(nyl_path) if args.reuse_nylon and nyl_path.exists() else nylon_batch_discrimination(s, reps)

    tr = ch['transitions']
    ptfe = extra['ptfe_checks']
    summary = {
        'experiment_id': 'E-018', 'git_commit': git_commit(), 'data_versions': {'fabric': 'v1', 'calibrations': 'v2 DB (11 calibrations)'},
        'n_calibrations': int(len(head)), 'calibration_roles': head['role'].value_counts().to_dict(),
        'drift_definition': '((White − Dark) / (White_ref − Dark_ref) − 1) × 100, 채널별. ref = compared_to Calibration',
        'stored_vs_recomputed_drift_max_abs_diff_pct': float(head['recompute_max_abs_diff_vs_stored'].max()),
        'closing_ptfe_drift': {'closing_calibration': closing['calibration_id'], 'compared_to': closing['compared_to'],
                               'minutes_after_batch5_calibration': float(closing['minutes_since_compared']), 'same_boot': bool(closing['same_boot_as_compared']),
                               'max_abs_pct': float(repro['recomputed_drift_pct'].abs().max()),
                               'wavelength_of_max': int(repro.loc[repro['recomputed_drift_pct'].abs().idxmax(), 'wavelength']),
                               'counts_change_at_max': float(repro.loc[repro['recomputed_drift_pct'].abs().idxmax(), 'drift_in_counts']),
                               'one_count_pct_at_max': float(repro.loc[repro['recomputed_drift_pct'].abs().idxmax(), 'one_count_as_pct_of_white']),
                               'rms_pct': float(np.sqrt((repro['recomputed_drift_pct'] ** 2).mean())), 'mean_pct': float(repro['recomputed_drift_pct'].mean()),
                               'between_device_share': float(closing['between_device_share']), 'device_permutation_p': float(closing['permutation_p']),
                               'sample_runs_between': '의류 70 + 재현성 재측정 10 (12:04~12:41 UTC)'},
        'drift_by_transition_kind': ch['by_kind'].to_dict(orient='records'),
        'transitions_device_share': tr[['order', 'kind', 'recomputed_drift_max_abs_pct', 'between_device_share', 'permutation_p']].to_dict(orient='records'),
        'white_cv_pct_b1to4_max': {'value': float(ch['stats']['white_cv_pct_b1to4'].max()), 'wavelength': int(ch['stats'].loc[ch['stats']['white_cv_pct_b1to4'].idxmax(), 'wavelength'])},
        'white_cv_pct_b1to5_max': {'value': float(ch['stats']['white_cv_pct_b1to5'].max()), 'wavelength': int(ch['stats'].loc[ch['stats']['white_cv_pct_b1to5'].idxmax(), 'wavelength'])},
        'white_range_pct_b1to5_max': float(ch['stats']['white_range_pct_b1to5'].max()),
        'dark_raw_range_all11': [float(long['dark_raw'].min()), float(long['dark_raw'].max())],
        'dark_as_pct_of_white_max': float(ch['stats']['dark_as_pct_of_white'].max()),
        'white_frame_cv_pct_max_over_measurement_batches': float(long.loc[long['role'] == 'measurement_batch', 'white_frame_cv_pct'].max()),
        'batch_pair_device_share': ch['pairs'][['from', 'to', 'max_abs_pct', 'wavelength_of_max', 'between_device_share', 'permutation_p']].to_dict(orient='records'),
        'between_device_share_expected_by_chance': 2 / 17,
        'ptfe_measured_as_sample': ({} if ptfe.empty else {lab: {'min_pct': float(d['ptfe_relative_reflectance_pct'].min()), 'max_pct': float(d['ptfe_relative_reflectance_pct'].max()),
                                                           'valid': int(d['valid'].iloc[0]), 'status': d['status'].iloc[0]} for lab, d in ptfe.groupby('run_label')}),
        'association': assoc['table'].to_dict(orient='records'), 'masters_in_multiple_batches': assoc['masters_in_multiple_batches'],
        'common_white_vs_dark_corrected_raw_max_abs_diff_after_standardization': common_is_rescaled_raw,
        'batch_prediction_from_spectra': bp.to_dict(orient='records'),
        'nylon_batch_discrimination': nyl.to_dict(orient='records'),
        'leave_one_batch_out': lobo.to_dict(orient='records'),
        'pca_pc1': var[var['pc'] == 1].to_dict(orient='records'),
        'limits': ['독립 단위는 MASTER 52개, 배치는 4개(원단)다. 시료 수준의 Cramér V·검정 통계는 기술용이다.',
                   '배치와 소재가 겹쳐 있어, 분광값으로 배치를 맞힌다는 사실만으로는 배치 효과와 소재 차이를 가를 수 없다.',
                   'Calibration 사이의 전환은 10개뿐이고 부팅 변경과 경과 시간이 함께 움직인다.',
                   '센서 칩 배정은 제조사 자료 기준의 일반 지식이다(D-042).'],
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    pd.set_option('display.width', 250)
    print(head[['order', 'created_kst', 'role', 'batch_no', 'same_boot_as_compared', 'minutes_since_compared', 'recomputed_drift_max_abs_pct',
                'stored_drift_max_wavelength', 'between_device_share', 'permutation_p']].round(3).to_string(index=False))
    print(assoc['table'].round(3).to_string(index=False))
    print(bp.round(3).to_string(index=False))
    print(lobo[['held_out_batch', 'target', 'held_out_classes_absent_from_training', 'scorable']].to_string(index=False))


if __name__ == '__main__':
    main()
