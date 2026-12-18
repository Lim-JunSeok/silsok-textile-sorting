"""E-009: 기존 원단 10개의 기존 측정과 신규 Calibration 재측정 비교. 산출물: reports/reproducibility_v2/

같은 실물을 다른 Calibration 배치에서 다시 잰 값이다. 학습에는 쓰지 않는다(역할 reproducibility_check).
1. 표현별 차이: Raw, Calibrated, 상대 반사율(배치별 White), 공통 White 반사율, SNV(반사율), SNV(Raw), L2(반사율).
   파장별 오차, RMSE, MAE, 상대 RMSE, Spectral Angle, 상관계수.
2. 차이의 크기를 가늠할 기준: 같은 Run 안의 반복 잡음, 같은 MASTER의 다른 색상·다른 MASTER·다른 소재까지의 거리,
   신규 스펙트럼에서 가장 가까운 기존 시료가 같은 실물인지(식별 순위).
3. White 기준값 분해: ln(신규/기존)을 파장별로 구해, Raw의 변화가 White 기준값의 변화를 따라가는지 본다.
     장비가 실제로 변했고 White가 그것을 옳게 따라갔다면   → Raw 로그비 ≈ 상수 + ln(W_new/W_old)  (기울기 1)
     장비는 그대로이고 White 측정값만 달랐다면             → Raw 로그비 ≈ 상수                    (기울기 0)
   시료 10개(MASTER 5개)뿐이라 이것으로 소재 신호와 배치 효과의 비율을 확정하지 않는다.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from silsok import config, plotting
from silsok import preprocessing as pp
from silsok.dataset import load_repeats, load_samples
from silsok.dataset_v2 import load_calibration_references, load_reproducibility, load_reproducibility_repeats
from silsok.source_verify import open_readonly

OUT = config.REPORTS_DIR / 'reproducibility_v2'
W = list(config.WAVELENGTHS)
KO = {'cotton': '면', 'polyester': '폴리', 'nylon': '나일론', 'cotton_nylon': '면·나일론', 'cotton_polyester': '면·폴리'}


def cols(b):
    return [f'{b}_{w}' for w in W]


def angle_deg(a, b):
    c = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def representations(raw, cal, refl, batch, wmd, dark, common):
    """행 = 시료. batch = 시료별 배치 번호. 공통 White 반사율은 원단 4개 배치의 평균 White로 나눈 값이다."""
    raw_ds = raw - dark.loc[batch].to_numpy()
    out = {'raw': raw, 'cal': cal, 'refl': refl, 'refl_common_white': raw_ds / common * 100}
    out['refl_snv'] = pp.SNV().transform(refl)
    out['raw_snv'] = pp.SNV().transform(raw)
    out['refl_l2'] = refl / np.linalg.norm(refl, axis=1, keepdims=True)
    out['refl_common_white_snv'] = pp.SNV().transform(out['refl_common_white'])
    return out, raw_ds


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fabric = load_samples('v1')
    rep = load_reproducibility('v2')
    refs = load_calibration_references('v2')
    refs = refs[refs['role'] == 'measurement_batch']
    wmd = refs.pivot(index='batch_no', columns='wavelength', values='white_minus_dark')[W]
    dark = refs.pivot(index='batch_no', columns='wavelength', values='dark_raw')[W]
    common = wmd.loc[[1, 2, 3, 4]].to_numpy().mean(axis=0)
    old = fabric.set_index('sample_id').loc[rep['sample_id']].reset_index()
    assert (old['physical_id'].to_numpy() == rep['physical_id'].to_numpy()).all()

    all_repr, _ = representations(fabric[cols('raw')].to_numpy(), fabric[cols('cal')].to_numpy(), fabric[cols('refl')].to_numpy(),
                                  fabric['calibration_batch_no'].to_numpy(), wmd, dark, common)
    idx_old = fabric.set_index('sample_id').index.get_indexer(rep['sample_id'])
    new_repr, new_ds = representations(rep[cols('raw')].to_numpy(), rep[cols('cal')].to_numpy(), rep[cols('refl')].to_numpy(),
                                       rep['calibration_batch_no'].to_numpy(), wmd, dark, common)
    old_batch = rep['original_calibration_batch_no'].to_numpy()
    old_ds = old[cols('raw')].to_numpy() - dark.loc[old_batch].to_numpy()
    assert np.allclose(old_ds / wmd.loc[old_batch].to_numpy() * 100, old[cols('refl')].to_numpy(), atol=1e-9)
    assert np.allclose(new_ds / wmd.loc[rep['calibration_batch_no']].to_numpy() * 100, rep[cols('refl')].to_numpy(), atol=1e-9)

    # 반복 잡음: Run 안에서 반복 프레임이 Run 평균에서 벗어난 정도(RMS)
    f_rep, r_rep = load_repeats('v1'), load_reproducibility_repeats('v2')
    def repeat_rms(frames, key, ids, b):
        out = []
        for i in ids:
            x = frames.loc[frames[key] == i, cols(b)].to_numpy()
            out.append(float(np.sqrt(((x - x.mean(axis=0)) ** 2).mean())))
        return np.array(out)

    ident = dict(zip(rep['physical_id'], zip(rep['label_minor5'], rep['db_label'])))
    metrics, per_wave = [], []
    for name, new in new_repr.items():
        o = all_repr[name][idx_old]
        d = new - o
        rel = 100 * d / np.where(np.abs(o) > 1e-12, o, np.nan)
        for i, pid in enumerate(rep['physical_id']):
            row = {'physical_id': pid, 'sample_id': rep['sample_id'][i], 'label_minor5': rep['label_minor5'][i],
                   'original_batch': int(old_batch[i]), 'representation': name,
                   'rmse': float(np.sqrt((d[i] ** 2).mean())), 'mae': float(np.abs(d[i]).mean()), 'max_abs_diff': float(np.abs(d[i]).max()),
                   'wavelength_of_max_abs_diff': W[int(np.abs(d[i]).argmax())],
                   'spectral_angle_deg': float(angle_deg(new[i], o[i])), 'pearson_r': float(np.corrcoef(new[i], o[i])[0, 1])}
            if name in ('raw', 'cal', 'refl', 'refl_common_white'):          # 양수 척도에서만 상대 오차가 뜻이 있다
                row.update({'mean_relative_diff_pct': float(np.nanmean(rel[i])), 'relative_rmse_pct': float(np.sqrt(np.nanmean(rel[i] ** 2))),
                            'relative_diff_sd_over_channels_pct': float(np.nanstd(rel[i]))})
            if name in ('raw', 'cal', 'refl'):
                row['repeat_rms_original'] = repeat_rms(f_rep, 'sample_id', [rep['sample_id'][i]], name)[0]
                row['repeat_rms_remeasured'] = repeat_rms(r_rep, 'physical_id', [pid], name)[0]
            metrics.append(row)
            for j, w in enumerate(W):
                per_wave.append({'physical_id': pid, 'representation': name, 'wavelength': w, 'original': float(o[i, j]),
                                 'remeasured': float(new[i, j]), 'diff': float(d[i, j]),
                                 'relative_diff_pct': float(rel[i, j]) if name in ('raw', 'cal', 'refl', 'refl_common_white') else np.nan})
    metrics, per_wave = pd.DataFrame(metrics), pd.DataFrame(per_wave)
    metrics.to_csv(OUT / 'per_sample_metrics.csv', index=False, encoding='utf-8-sig')
    per_wave.to_csv(OUT / 'per_wavelength.csv', index=False, encoding='utf-8-sig')

    # 식별 순위와 기준 거리
    rows = []
    group, minor = fabric['group_id'].to_numpy(), fabric['label_minor5'].to_numpy()
    for name in ('refl', 'refl_snv', 'refl_l2', 'refl_common_white_snv', 'raw_snv'):
        A = all_repr[name]
        for i, pid in enumerate(rep['physical_id']):
            dist = np.sqrt(((A - new_repr[name][i]) ** 2).mean(axis=1))
            order = np.argsort(dist)
            true = idx_old[i]
            same_master = (group == group[true]) & (np.arange(len(A)) != true)
            d_old = np.sqrt(((A - A[true]) ** 2).mean(axis=1))
            rows.append({'physical_id': pid, 'representation': name, 'rmse_to_own_original': float(dist[true]),
                         'rank_of_own_original_among_1678': int(np.where(order == true)[0][0]) + 1,
                         'nearest_original_physical_id': fabric['physical_id'][order[0]], 'nearest_same_master': bool(group[order[0]] == group[true]),
                         'nearest_label_minor5': minor[order[0]],
                         'top10_same_master': int((group[order[:10]] == group[true]).sum()),
                         'top10_same_class': int((minor[order[:10]] == minor[true]).sum()),
                         'median_rmse_original_to_same_master_other_colours': float(np.median(d_old[same_master])),
                         'median_rmse_original_to_same_class_other_masters': float(np.median(d_old[(minor == minor[true]) & (group != group[true])])),
                         'median_rmse_original_to_other_classes': float(np.median(d_old[minor != minor[true]])),
                         'share_of_same_master_colours_closer_than_remeasurement': float((d_old[same_master] < dist[true]).mean())})
    ident_df = pd.DataFrame(rows)
    ident_df.to_csv(OUT / 'identification.csv', index=False, encoding='utf-8-sig')

    # White 기준값 분해
    r_raw = np.log(new_ds / old_ds)
    r_refl = np.log(rep[cols('refl')].to_numpy() / old[cols('refl')].to_numpy())
    w = np.log(wmd.loc[rep['calibration_batch_no']].to_numpy() / wmd.loc[old_batch].to_numpy())
    assert np.allclose(r_refl, r_raw - w, atol=1e-9)
    dec = []
    for i, pid in enumerate(rep['physical_id']):
        x, y = w[i] - w[i].mean(), r_raw[i] - r_raw[i].mean()
        beta = float((x * y).sum() / (x * x).sum())
        resid = y - beta * x
        se = float(np.sqrt((resid ** 2).sum() / (len(x) - 2) / (x * x).sum()))
        dec.append({'physical_id': pid, 'label_minor5': rep['label_minor5'][i], 'original_batch': int(old_batch[i]),
                    'min_raw_count_original': float(old[cols('raw')].to_numpy()[i].min()), 'vis_mean_refl_original': float(old[cols('refl')].to_numpy()[i, :12].mean()),
                    'scale_raw_pct': float(100 * (np.exp(r_raw[i].mean()) - 1)), 'scale_refl_pct': float(100 * (np.exp(r_refl[i].mean()) - 1)),
                    'shape_sd_raw_pct': float(100 * r_raw[i].std()), 'shape_sd_refl_pct': float(100 * r_refl[i].std()),
                    'white_change_sd_pct': float(100 * w[i].std()), 'slope_raw_on_white_change': beta, 'slope_se': se,
                    'corr_raw_change_with_white_change': float(np.corrcoef(x, y)[0, 1]),
                    'vis_minus_nir_refl_pct': float(100 * (r_refl[i, :12].mean() - r_refl[i, 12:].mean()))})
    dec = pd.DataFrame(dec)
    dec.to_csv(OUT / 'white_decomposition.csv', index=False, encoding='utf-8-sig')
    ratio = pd.DataFrame([{'physical_id': pid, 'wavelength': wl, 'log_ratio_raw_pct': 100 * r_raw[i, j], 'log_ratio_refl_pct': 100 * r_refl[i, j],
                           'log_ratio_white_pct': 100 * w[i, j]} for i, pid in enumerate(rep['physical_id']) for j, wl in enumerate(W)])
    ratio.to_csv(OUT / 'log_ratio_by_wavelength.csv', index=False, encoding='utf-8-sig')
    # 배치별 합동 기울기(같은 배치의 시료는 같은 White 변화를 공유한다)
    pooled = []
    for b in sorted(set(old_batch)):
        m = old_batch == b
        x = (w[m] - w[m].mean(axis=1, keepdims=True)).ravel()
        y = (r_raw[m] - r_raw[m].mean(axis=1, keepdims=True)).ravel()
        pooled.append({'original_batch': int(b), 'n_samples': int(m.sum()), 'slope_raw_on_white_change': float((x * y).sum() / (x * x).sum()),
                       'white_change_sd_pct': float(100 * x.std()), 'mean_shape_sd_raw_pct': float(100 * r_raw[m].std(axis=1).mean()),
                       'mean_shape_sd_refl_pct': float(100 * r_refl[m].std(axis=1).mean())})
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(OUT / 'white_decomposition_by_batch.csv', index=False, encoding='utf-8-sig')

    # 센서 칩별 분해: 모양 변화 중 "칩 단위로 함께 움직인" 몫. 무작위로 6개씩 묶으면 기대값은 2/17이다.
    dev_idx = [[W.index(x) for x in v] for v in config.SENSOR_DEVICE.values()]
    rng = np.random.default_rng(0)
    perms = np.array([rng.permutation(18) for _ in range(20000)])

    def device_share(v):
        c = v - v.mean()
        return float(sum(len(ix) * c[ix].mean() ** 2 for ix in dev_idx) / (c ** 2).sum())

    def device_row(v):
        share = device_share(v)
        c = v - v.mean()
        null = (c[perms].reshape(len(perms), 3, 6).mean(axis=2) ** 2).sum(axis=1) * 6 / (c ** 2).sum()
        row = {'shape_sd_pct': float(100 * v.std()), 'between_device_share': share,
               'permutation_p': float(((null >= share - 1e-12).sum() + 1) / (len(perms) + 1)),
               'within_device_sd_pct': float(100 * np.sqrt(np.mean([v[ix].var() for ix in dev_idx])))}
        row.update({f'offset_{k}_pct': float(100 * (v[ix].mean() - v.mean())) for k, ix in zip(config.SENSOR_DEVICE, dev_idx)})
        return row

    dev = [{'kind': 'sample_raw_change', 'name': pid, 'original_batch': int(old_batch[i]), **device_row(r_raw[i])} for i, pid in enumerate(rep['physical_id'])]
    for b in (1, 2, 3, 4):
        dev.append({'kind': 'white_change_to_batch5', 'name': f'batch{b}', 'original_batch': b, **device_row(np.log(wmd.loc[5].to_numpy() / wmd.loc[b].to_numpy()))})
    # 같은 세션·같은 Calibration 안에서 두 번 잰 유효 Run(v1 원본, 읽기 전용). 세션 사이 차이와 견줄 기준이다.
    con = open_readonly(config.source_file('v1', 'sqlite'))      # immutable=1: 원본 옆에 -wal/-shm 파일을 만들지 않는다
    pairs = con.execute("""SELECT s.physical_id, t.representative_run_id, r.id FROM runs r JOIN tasks t ON t.id = r.task_id
        JOIN samples s ON s.sample_id = t.sample_id JOIN runs rr ON rr.id = t.representative_run_id
        WHERE r.kind = 'SAMPLE' AND r.experiment_mode = 'PRODUCTION' AND r.valid = 1 AND r.status = 'complete'
          AND r.id != t.representative_run_id AND r.calibration_id = rr.calibration_id ORDER BY r.created""").fetchall()

    def run_mean(rid):
        return np.array([json.loads(p)['raw'] for (p,) in con.execute('SELECT payload FROM frames WHERE run_id = ? ORDER BY number', (rid,))], float).mean(axis=0)

    for pid, rep_run, other in pairs:
        b = int(fabric.loc[fabric['physical_id'] == pid, 'calibration_batch_no'].iloc[0])
        v = np.log((run_mean(rep_run) - dark.loc[b].to_numpy()) / (run_mean(other) - dark.loc[b].to_numpy()))
        dev.append({'kind': 'same_session_duplicate_run', 'name': pid, 'original_batch': b, **device_row(v)})
    con.close()
    # 칩 단위 이득(놓는 자세)을 지운 뒤에도 남는 차이로 1,678개 기존 측정 중 가장 가까운 것을 찾는다.
    # 다른 견본과 바뀌어 측정됐다면 그 견본이 재현성 수준(약 0.5~3%)으로 맞아야 한다.
    log_old_all = np.log(fabric[cols('raw')].to_numpy() - dark.loc[fabric['calibration_batch_no']].to_numpy())
    match = []
    for i, pid in enumerate(rep['physical_id']):
        lr = np.log(new_ds[i]) - log_old_all
        within = 100 * np.sqrt(np.mean([lr[:, ix].var(axis=1) for ix in dev_idx], axis=0))
        order = np.argsort(within)
        match.append({'physical_id': pid, 'within_device_sd_to_own_original_pct': float(within[idx_old[i]]),
                      'rank_of_own_original_among_1678': int(np.where(order == idx_old[i])[0][0]) + 1,
                      'best_match_physical_id': fabric['physical_id'][order[0]], 'best_match_within_device_sd_pct': float(within[order[0]]),
                      'second_match_physical_id': fabric['physical_id'][order[1]], 'second_match_within_device_sd_pct': float(within[order[1]])})
    match = pd.DataFrame(match)
    match.to_csv(OUT / 'device_free_match.csv', index=False, encoding='utf-8-sig')
    dev = pd.DataFrame(dev)
    dev.to_csv(OUT / 'device_decomposition.csv', index=False, encoding='utf-8-sig')

    summary = {
        'n_samples': 10, 'n_masters': int(rep['group_id'].nunique()),
        'median_by_representation': metrics.groupby('representation')[['rmse', 'mae', 'spectral_angle_deg', 'pearson_r', 'relative_rmse_pct']].median().round(5).to_dict('index'),
        'identification_rank1_count': ident_df.groupby('representation')['rank_of_own_original_among_1678'].apply(lambda s: int((s == 1).sum())).to_dict(),
        'identification_nearest_same_master_count': ident_df.groupby('representation')['nearest_same_master'].sum().astype(int).to_dict(),
        'shape_sd_mean_pct': {'raw': float(dec['shape_sd_raw_pct'].mean()), 'refl': float(dec['shape_sd_refl_pct'].mean())},
        'samples_where_refl_shape_closer_than_raw': int((dec['shape_sd_refl_pct'] < dec['shape_sd_raw_pct']).sum()),
        'pooled_slopes': pooled.to_dict('records'),
        'same_session_duplicate_shape_sd_pct': dev.loc[dev.kind == 'same_session_duplicate_run', 'shape_sd_pct'].round(3).tolist(),
        'between_device_share_expected_by_chance': 2 / 17,
        'between_device_share': {f'{k}|{n}': round(float(v), 3) for k, n, v in zip(dev['kind'], dev['name'], dev['between_device_share'])},
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')

    # ---- 그림 1: 시료별 기존 대 재측정 반사율 ----
    plotting.setup()
    fig, axes = plotting.new_figure(11.5, 5.2, nrows=2, ncols=5, sharex=True)
    x = np.arange(18)
    for k, ax in enumerate(axes.ravel()):
        pid = rep['physical_id'][k]
        ax.plot(x, old[cols('refl')].to_numpy()[k], color=plotting.SERIES[0], lw=2, marker='o', ms=3, label=f'기존 측정 (1~4차 배치)')
        ax.plot(x, rep[cols('refl')].to_numpy()[k], color=plotting.SERIES[1], lw=2, marker='o', ms=3, label='재측정 (신규 5차 배치)')
        m = metrics[(metrics.physical_id == pid) & (metrics.representation == 'refl')].iloc[0]
        ax.set_title(f"{pid} · {KO[rep['label_minor5'][k]]} · 기존 {int(old_batch[k])}차\n평균 차이 {m['mean_relative_diff_pct']:+.1f}%, 각도 {m['spectral_angle_deg']:.1f}°",
                     fontsize=9, loc='left')
        ax.set_xticks(x[::3], [W[i] for i in range(0, 18, 3)], fontsize=7.5)
        ax.axvline(11.5, color=plotting.AXIS, lw=0.8, ls='--')
        ax.set_ylim(bottom=0)
        if k % 5 == 0:
            ax.set_ylabel('상대 반사율 (%)')
        if k >= 5:
            ax.set_xlabel('파장 (nm)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.0, 1.07), ncol=2, frameon=False, fontsize=9)
    plotting.caption(fig, '같은 실물 10개를 기존 배치와 신규 배치에서 잰 상대 반사율(각 배치의 White로 나눈 값). 점선 왼쪽 VIS, 오른쪽 NIR.\n'
                          '"평균 차이"는 18채널 상대 차이의 평균(밝기 변화), "각도"는 Spectral Angle(모양 변화)이다.')
    plotting.save(fig, OUT / 'fig_original_vs_remeasured.png')

    # ---- 그림 2: 로그비의 파장별 모양(시료 평균을 뺀 것)과 White 변화 ----
    fig, axes = plotting.new_figure(11.0, 3.3, ncols=4)
    for ax, b in zip(axes, (1, 2, 3, 4)):
        m = old_batch == b
        c = lambda a: 100 * (a[m] - a[m].mean(axis=1, keepdims=True)).mean(axis=0)  # noqa: E731
        ax.plot(x, c(r_raw), color=plotting.SERIES[0], lw=2, marker='o', ms=3, label='Raw(Dark 차감)의 변화')
        ax.plot(x, c(r_refl), color=plotting.SERIES[1], lw=2, marker='o', ms=3, label='상대 반사율의 변화')
        ax.plot(x, c(w), color=plotting.INK2, lw=1.4, ls='--', label='White 기준값의 변화')
        ax.axhline(0, color=plotting.AXIS, lw=1)
        ax.set_xticks(x[::3], [W[i] for i in range(0, 18, 3)], fontsize=8)
        ax.set_xlabel('파장 (nm)')
        ax.set_ylim((-27, 27) if b == 2 else (-5, 5))
        ax.set_title(f"기존 {b}차 ({', '.join(rep['physical_id'][m])})" + ('\n세로 눈금이 다름(±27%)' if b == 2 else '\n'), fontsize=9)
    axes[0].set_ylabel('ln(신규/기존) − 시료 평균 (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.0, 1.1), ncol=3, frameon=False, fontsize=9)
    plotting.caption(fig, '파장별 로그비에서 시료별 평균(밝기 변화)을 뺀 모양을 배치 안에서 평균했다. 반사율의 변화 = Raw의 변화 − White의 변화.\n'
                          'Raw 선이 White 점선을 따라가면 장비가 실제로 변한 것이고(반사율 선은 0 근처), Raw 선이 0 근처면 White 측정값만 달랐던 것이다.\n'
                          '2차 배치(폴리 2개)는 변화가 커서 세로 눈금을 따로 잡았다. 시료 10개·MASTER 5개의 결과다.')
    plotting.save(fig, OUT / 'fig_log_ratio_vs_white_change.png')

    # ---- 그림 3: 폴리 두 시료의 Raw 변화를 센서 칩별로 ----
    fig, axes = plotting.new_figure(9.0, 3.2, ncols=2)
    dev_of = {wl: k for k, v in config.SENSOR_DEVICE.items() for wl in v}
    dev_color = dict(zip(config.SENSOR_DEVICE, plotting.SERIES[:3]))
    for ax, pid in zip(axes, ('22-28', '22-32')):
        i = list(rep['physical_id']).index(pid)
        v = 100 * r_raw[i]
        for k in config.SENSOR_DEVICE:
            ix = [j for j, wl in enumerate(W) if dev_of[wl] == k]
            ax.bar(ix, v[ix], width=0.72, color=dev_color[k], label=f'{k} ({min(config.SENSOR_DEVICE[k])}~{max(config.SENSOR_DEVICE[k])}nm 중 6채널)')
        ax.axhline(0, color=plotting.AXIS, lw=1)
        ax.set_xticks(x, W, fontsize=6.5, rotation=90)
        ax.set_xlabel('파장 (nm)')
        d = dev[(dev.kind == 'sample_raw_change') & (dev.name == pid)].iloc[0]
        ax.set_title(f"{pid}: 칩 사이 몫 {100 * d['between_device_share']:.0f}% (우연 기대 12%, {'p<0.001' if d['permutation_p'] < 0.001 else 'p=%.3f' % d['permutation_p']})", fontsize=9)
    axes[0].set_ylabel('Raw 변화 ln(신규/기존) (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.0, 1.1), ncol=3, frameon=False, fontsize=8.5)
    plotting.caption(fig, '재측정에서 Raw(Dark 차감)가 채널별로 얼마나 달라졌는지. 색은 그 채널을 맡은 센서 칩이다(칩 배정은 제조사 자료 기준).\n'
                          '"칩 사이 몫"은 채널 간 변화의 분산 중 칩 평균의 차이로 설명되는 비율이다. 두 그림의 세로 눈금은 서로 다르다.')
    plotting.save(fig, OUT / 'fig_polyester_change_by_device.png')

    pd.set_option('display.width', 250)
    show = metrics[metrics.representation.isin(['raw', 'cal', 'refl', 'refl_common_white'])]
    print(show.pivot_table(index=['physical_id', 'label_minor5', 'original_batch'], columns='representation',
                           values=['mean_relative_diff_pct', 'relative_rmse_pct', 'spectral_angle_deg'], sort=False).round(2).to_string())
    print(metrics.pivot_table(index='physical_id', columns='representation', values='rmse', sort=False).round(4).to_string())
    print(metrics.pivot_table(index='physical_id', columns='representation', values='pearson_r', sort=False).round(5).to_string())
    print(dev.round(3).to_string(index=False))
    print(match.round(2).to_string(index=False))
    print(metrics[metrics.representation == 'refl'][['physical_id', 'rmse', 'mae', 'max_abs_diff', 'wavelength_of_max_abs_diff', 'repeat_rms_original', 'repeat_rms_remeasured']].round(3).to_string(index=False))
    print(ident_df.drop(columns=['median_rmse_original_to_same_class_other_masters', 'median_rmse_original_to_other_classes']).round(3).to_string(index=False))
    print(dec.round(2).to_string(index=False))
    print(pooled.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != 'median_by_representation'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
