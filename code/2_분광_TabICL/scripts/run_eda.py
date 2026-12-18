"""1단계: 탐색 분석과 Calibration 교란 진단.

산출물: reports/eda_v1/ (eda_summary.json, 표 CSV, 그림 PNG). 진단용 단순 모델(로지스틱 회귀, 랜덤 포레스트)만 쓴다.
모든 교차검증은 MASTER 단위이며, 전처리는 Pipeline 안에서 학습 행에만 적합한다.
"""
from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from silsok import config, plotting
from silsok.dataset import load_qc, load_samples
from silsok.metrics import compute_metrics, per_fold_summary
from silsok.source_verify import open_readonly
from silsok.splits import cross_val_predict_grouped, load_folds, outer_splits

W = config.WAVELENGTHS
OUT = config.REPORTS_DIR / 'eda_v1'
LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))  # noqa: E731
LR_BAL = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced'))  # noqa: E731
RF = lambda: RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=4)  # noqa: E731


def cols(basis, region='all18'):
    return config.feature_columns(basis, region)


def calibration_references(samples: pd.DataFrame) -> pd.DataFrame:
    """대표 Run이 쓴 Calibration 4개의 Dark·White 기준값(Raw 카운트)."""
    con = open_readonly(config.source_file('v1', 'sqlite'))
    used = samples.drop_duplicates('calibration_id').set_index('calibration_id')['calibration_batch_no'].to_dict()
    rows = []
    for cid, created, snapshot in con.execute('SELECT id, created, snapshot FROM calibrations'):
        if cid in used:
            s = json.loads(snapshot)
            for i, w in enumerate(W):
                rows.append({'batch_no': used[cid], 'calibration_id': cid, 'created_utc': created, 'wavelength': w,
                             'dark_raw': s['dark_raw'][i], 'white_raw': s['white_raw'][i]})
    con.close()
    df = pd.DataFrame(rows).sort_values(['batch_no', 'wavelength']).reset_index(drop=True)
    base = df[df['batch_no'] == 1].set_index('wavelength')['white_raw']
    df['white_minus_dark'] = df['white_raw'] - df['dark_raw']
    df['white_vs_batch1_pct'] = 100 * (df['white_raw'] / df['wavelength'].map(base) - 1)
    return df


def baselines(samples, folds) -> list[dict]:
    """밝기만 쓰는 기준선과 단순 모델. 외부 5-Fold(MASTER 단위)."""
    groups = samples['split_group_id'].to_numpy()
    fold_of = dict(zip(folds['group_id'], folds['outer_fold']))
    fold = np.array([fold_of[g] for g in groups])
    vis = samples[cols('refl', 'vis12')].mean(axis=1).to_numpy()
    nir = samples[cols('refl', 'nir6')].mean(axis=1).to_numpy()
    feature_sets = {
        'dummy_most_frequent': (np.zeros((len(samples), 1)), lambda: DummyClassifier(strategy='most_frequent')),
        'brightness_1feat(VIS mean refl)+LR': (vis[:, None], LR),
        'brightness_2feat(VIS,NIR mean refl)+LR': (np.column_stack([vis, nir]), LR),
        'refl18+LR': (samples[cols('refl')].to_numpy(), LR),
        'raw18+LR': (samples[cols('raw')].to_numpy(), LR),
        'refl18+RF': (samples[cols('refl')].to_numpy(), RF),
        'raw18+RF': (samples[cols('raw')].to_numpy(), RF),
    }
    rows = []
    for target, classes in config.TARGETS.items():
        y = samples[f'label_{target}'].to_numpy()
        for name, (X, make) in feature_sets.items():
            pred = cross_val_predict_grouped(make(), X, y, groups, folds)
            m = compute_metrics(y, pred, classes, groups)
            pf = per_fold_summary(y, pred, fold, classes)
            rows.append({'target': target, 'model': name, 'macro_f1': m['macro_f1'], 'macro_f1_fold_mean': pf['macro_f1_mean'],
                         'macro_f1_fold_sd': pf['macro_f1_sd'], 'balanced_accuracy': m['balanced_accuracy'],
                         'accuracy': m['accuracy'], 'master_weighted_macro_f1': m['master_weighted_macro_f1'],
                         **{f'recall_{c}': m['recall'][c] for c in classes}})
        # 배치 번호만 아는 가상의 분류기: 학습 분할에서 그 배치의 최빈 클래스를 답한다.
        batch = samples['calibration_batch_no'].to_numpy()
        pred = np.empty(len(y), dtype=object)
        for _, tr, te in outer_splits(groups, folds):
            table = pd.crosstab(batch[tr], y[tr])
            pred[te] = [table.loc[b].idxmax() for b in batch[te]]
        m = compute_metrics(y, pred, classes, groups)
        pf = per_fold_summary(y, pred, fold, classes)
        rows.append({'target': target, 'model': 'batch_id_only(oracle of calibration batch)', 'macro_f1': m['macro_f1'],
                     'macro_f1_fold_mean': pf['macro_f1_mean'], 'macro_f1_fold_sd': pf['macro_f1_sd'],
                     'balanced_accuracy': m['balanced_accuracy'], 'accuracy': m['accuracy'],
                     'master_weighted_macro_f1': m['master_weighted_macro_f1'], **{f'recall_{c}': m['recall'][c] for c in classes}})
    return rows


def _logo_balanced_accuracy(X, groups, group_list, positive_groups) -> float:
    y = np.isin(groups, positive_groups).astype(int)
    pred = np.empty(len(y), dtype=int)
    for g in group_list:
        te = groups == g
        pred[te] = LR_BAL().fit(X[~te], y[~te]).predict(X[te])
    return float(balanced_accuracy_score(y, pred))


def nylon_batch_discrimination(samples) -> dict:
    """나일론 안에서 배치(2차 대 3차)를 맞힐 수 있는가. MASTER 하나씩 빼고 학습(LOGO).

    귀무 분포: 16개 MASTER 중 임의의 3개를 '2차'라고 불렀을 때의 같은 통계량(560가지 전부, 정확 검정).
    3개 MASTER가 단지 서로 다른 제품이라서 구분되는 정도를 이 분포가 보여 준다.
    """
    ny = samples[samples['label_minor5'] == 'nylon'].reset_index(drop=True)
    groups = ny['group_id'].to_numpy()
    group_list = sorted(set(groups))
    actual = sorted(ny.loc[ny['calibration_batch_no'] == 2, 'group_id'].unique())
    out = {'n_samples': int(len(ny)), 'n_masters': len(group_list), 'batch2_masters': actual}
    for basis in ('raw', 'refl'):
        X = ny[cols(basis)].to_numpy()
        combos = list(itertools.combinations(group_list, 3))
        null = np.array(Parallel(n_jobs=8)(delayed(_logo_balanced_accuracy)(X, groups, group_list, list(c)) for c in combos))
        observed = float(null[combos.index(tuple(actual))])
        # MASTER는 번호 순서로 측정·정렬되어 인접 번호끼리 비슷한 제품일 수 있다. 인접한 3개 묶음(14가지)만의 귀무 분포도 본다.
        contiguous = np.array([null[combos.index(tuple(group_list[i:i + 3]))] for i in range(len(group_list) - 2)])
        out[basis] = {'observed_balanced_accuracy': observed, 'null_median': float(np.median(null)),
                      'null_p95': float(np.quantile(null, 0.95)), 'null_max': float(null.max()),
                      'n_assignments': len(combos), 'p_value_exact': float((null >= observed - 1e-12).mean()),
                      'rank_of_observed': int((null > observed + 1e-12).sum()) + 1,
                      'contiguous_triples': {'n': int(len(contiguous)), 'median': float(np.median(contiguous)),
                                             'max': float(contiguous.max()),
                                             'rank_of_observed': int((contiguous > observed + 1e-12).sum()) + 1,
                                             'values': [round(float(v), 3) for v in contiguous]}}
    return out


def nylon_cross_batch(samples, folds) -> list[dict]:
    """나일론의 배치 간 일반화. 비나일론은 항상 전부 학습에 넣고 나일론의 재현율만 본다."""
    s = samples.reset_index(drop=True)
    is_nylon = (s['label_minor5'] == 'nylon').to_numpy()
    batch = s['calibration_batch_no'].to_numpy()
    groups = s['group_id'].to_numpy()
    fold_of = dict(zip(folds['group_id'], folds['outer_fold']))
    fold = np.array([fold_of[g] for g in groups])
    b2, b3 = is_nylon & (batch == 2), is_nylon & (batch == 3)
    rows = []
    for basis, (mname, make), target in itertools.product(('raw', 'refl'), (('LR', LR), ('RF', RF)), ('minor5', 'major3')):
        X, y = s[cols(basis)].to_numpy(), s[f'label_{target}'].to_numpy()
        truth = 'nylon' if target == 'minor5' else 'synthetic'

        def run(train_mask, test_mask):
            return make().fit(X[train_mask], y[train_mask]).predict(X[test_mask])

        scenarios = {}
        scenarios['cross: 3차 나일론으로 학습 -> 2차 나일론 평가'] = run(~is_nylon | b3, b2)
        scenarios['cross: 2차 나일론으로 학습 -> 3차 나일론 평가'] = run(~is_nylon | b2, b3)
        within3 = np.concatenate([run(~is_nylon | (b3 & (fold != k)), b3 & (fold == k)) for k in sorted(set(fold[b3]))])
        scenarios['within: 3차 나일론(다른 MASTER)으로 학습 -> 3차 나일론 평가'] = within3
        within2 = np.concatenate([run(~is_nylon | (b2 & (groups != g)), b2 & (groups == g)) for g in sorted(set(groups[b2]))])
        scenarios['within: 2차 나일론(다른 MASTER)으로 학습 -> 2차 나일론 평가'] = within2
        for name, pred in scenarios.items():
            dist = pd.Series(pred).value_counts(normalize=True).round(4).to_dict()
            rows.append({'basis': basis, 'model': mname, 'target': target, 'scenario': name, 'n_test': int(len(pred)),
                         'recall_of_true_class': float((pred == truth).mean()), 'prediction_distribution': json.dumps(dist, ensure_ascii=False)})
    return rows


def figures(samples, refs, pca_xy, explained) -> None:
    plotting.setup()
    x = np.arange(len(W))

    fig, ax = plotting.new_figure(7.2, 3.8)
    for c in config.MINOR5_CLASSES:
        med = samples.loc[samples['label_minor5'] == c, cols('refl')].median().to_numpy()
        ax.plot(x, med, marker='o', color=plotting.CLASS_COLOR[c], label=f"{plotting.CLASS_KO[c]} (n={int((samples['label_minor5'] == c).sum())})")
    ax.axvline(11.5, color=plotting.AXIS, lw=0.8, ls='--')
    ax.text(11.4, ax.get_ylim()[1], 'VIS ', ha='right', va='top', fontsize=8, color=plotting.INK2)
    ax.text(11.6, ax.get_ylim()[1], ' NIR', ha='left', va='top', fontsize=8, color=plotting.INK2)
    ax.set_xticks(x, W, rotation=45)
    ax.set_xlabel('파장 (nm)'); ax.set_ylabel('PTFE 상대 반사율 중앙값 (%)')
    plotting.top_legend(ax, '소재별 상대 반사율 스펙트럼 (중앙값)', ncol=5)
    plotting.caption(fig, '주의: 소재마다 측정 배치(Calibration)가 다르다. 소재 간 차이에는 배치 차이와 색상 분포 차이가 섞여 있다.')
    plotting.save(fig, OUT / 'fig_median_spectra_by_material.png')

    fig, ax = plotting.new_figure(7.2, 3.6)
    for i, b in enumerate((2, 3, 4)):
        d = refs[refs['batch_no'] == b]
        ax.plot(x, d['white_vs_batch1_pct'].to_numpy(), marker='o', color=plotting.SERIES[i], label=f'{b}차 배치')
    ax.axhline(0, color=plotting.AXIS, lw=1)
    ax.set_xticks(x, W, rotation=45)
    ax.set_xlabel('파장 (nm)'); ax.set_ylabel('1차 배치 대비 White 기준값 차이 (%)')
    plotting.top_legend(ax, 'Calibration 배치별 White 기준판 Raw 값 (1차 배치 대비)')
    plotting.caption(fig, 'Raw·Calibrated 신호는 이 차이를 그대로 담는다. 상대 반사율은 배치별 기준값으로 나누어 이를 보정한다.')
    plotting.save(fig, OUT / 'fig_white_reference_by_batch.png')

    ny = samples[samples['label_minor5'] == 'nylon']
    fig, axes = plotting.new_figure(9.2, 3.6, ncols=2)
    for ax, basis, ylabel in zip(axes, ('raw', 'refl'), ('Raw 카운트 중앙값', '상대 반사율 중앙값 (%)')):
        for i, b in enumerate((2, 3)):
            d = ny[ny['calibration_batch_no'] == b]
            med = d[cols(basis)].median().to_numpy()
            ax.plot(x, med, marker='o', color=plotting.SERIES[i], label=f'{b}차 배치 (MASTER {d["group_id"].nunique()}개, n={len(d)})')
        ax.set_xticks(x, W, rotation=60); ax.set_xlabel('파장 (nm)'); ax.set_ylabel(ylabel)
        plotting.top_legend(ax, f'나일론: 배치별 스펙트럼 ({"Raw" if basis == "raw" else "상대 반사율"})', ncol=2) if basis == 'raw' else ax.set_title('나일론: 배치별 스펙트럼 (상대 반사율)', pad=26)
    plotting.caption(fig, '두 배치의 나일론은 서로 다른 제품(MASTER)이다. 차이에는 배치 효과와 제품·색상 차이가 섞여 있다.')
    plotting.save(fig, OUT / 'fig_nylon_by_batch.png')

    fig, ax = plotting.new_figure(6.4, 4.8)
    for c in config.MINOR5_CLASSES:
        m = (samples['label_minor5'] == c).to_numpy()
        ax.scatter(pca_xy[m, 0], pca_xy[m, 1], s=9, color=plotting.CLASS_COLOR[c], edgecolors='white', linewidths=0.3,
                   label=plotting.CLASS_KO[c], alpha=0.9)
    ax.set_xlabel(f'PC1 (분산 {explained[0]:.0%})'); ax.set_ylabel(f'PC2 (분산 {explained[1]:.0%})')
    plotting.top_legend(ax, '상대 반사율 18채널의 주성분 (표준화 후)', ncol=5, markerscale=1.8, handletextpad=0.2)
    plotting.caption(fig, '탐색용 그림(전체 데이터로 적합). 모델 평가에는 쓰지 않는다.')
    plotting.save(fig, OUT / 'fig_pca_refl.png')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    samples, qc, folds = load_samples('v1'), load_qc('v1'), load_folds('v1')
    summary: dict = {'created_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'data_version': 'v1'}

    vis = samples[cols('refl', 'vis12')].mean(axis=1)
    bright = samples.assign(vis_mean=vis).groupby('label_minor5')['vis_mean'].describe(percentiles=[.1, .5, .9]).round(2)
    bright.to_csv(OUT / 'brightness_by_material.csv', encoding='utf-8-sig')
    summary['brightness_vis_mean_refl_by_material'] = bright[['min', '10%', '50%', '90%', 'max']].to_dict(orient='index')

    refs = calibration_references(samples)
    refs.to_csv(OUT / 'calibration_references.csv', index=False, encoding='utf-8-sig')
    summary['white_reference_vs_batch1_pct'] = {
        str(b): {'min': float(d['white_vs_batch1_pct'].min()), 'max': float(d['white_vs_batch1_pct'].max()),
                 'mean_abs': float(d['white_vs_batch1_pct'].abs().mean())}
        for b, d in refs[refs['batch_no'] > 1].groupby('batch_no')}
    summary['dark_raw_range'] = {'min': float(refs['dark_raw'].min()), 'max': float(refs['dark_raw'].max())}

    drift = qc[[f'white_drift_percent_{w}' for w in W]].abs().max(axis=1)
    summary['white_drift_abs_max_by_batch_pct'] = drift.groupby(samples['calibration_batch_no']).agg(['median', 'max']).round(3).to_dict(orient='index')

    decile = pd.qcut(vis, 10, labels=False)
    summary['snr_unevaluated_channels_by_brightness_decile'] = qc['n_snr_unevaluated_raw'].groupby(decile).mean().round(2).to_dict()
    low = samples[cols('raw')].min(axis=1)
    summary['min_raw_count_quantiles'] = low.quantile([0, .01, .1, .5]).round(1).to_dict()

    base = pd.DataFrame(baselines(samples, folds))
    base.to_csv(OUT / 'baselines.csv', index=False, encoding='utf-8-sig')
    summary['baselines'] = base[['target', 'model', 'macro_f1', 'macro_f1_fold_mean', 'macro_f1_fold_sd', 'balanced_accuracy', 'accuracy']].round(4).to_dict(orient='records')

    summary['nylon_batch_discrimination'] = nylon_batch_discrimination(samples)
    cross = pd.DataFrame(nylon_cross_batch(samples, folds))
    cross.to_csv(OUT / 'nylon_cross_batch.csv', index=False, encoding='utf-8-sig')
    summary['nylon_cross_batch'] = cross.round(4).to_dict(orient='records')

    Xs = StandardScaler().fit_transform(samples[cols('refl')].to_numpy())
    pca = PCA(n_components=5).fit(Xs)
    summary['pca_refl_explained_variance'] = [float(v) for v in pca.explained_variance_ratio_]
    summary['pc1_spearman_with_vis_mean'] = float(pd.Series(pca.transform(Xs)[:, 0]).corr(vis, method='spearman'))
    figures(samples, refs, pca.transform(Xs), pca.explained_variance_ratio_)

    (OUT / 'eda_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    print(base[['target', 'model', 'macro_f1', 'macro_f1_fold_sd', 'accuracy']].round(3).to_string(index=False))
    print(json.dumps(summary['nylon_batch_discrimination'], ensure_ascii=False, indent=1))
    print(cross[['basis', 'model', 'target', 'scenario', 'n_test', 'recall_of_true_class', 'prediction_distribution']].to_string(index=False, max_colwidth=70))
    print(json.dumps({k: summary[k] for k in ('white_reference_vs_batch1_pct', 'dark_raw_range', 'white_drift_abs_max_by_batch_pct',
                                              'snr_unevaluated_channels_by_brightness_decile', 'pca_refl_explained_variance',
                                              'pc1_spearman_with_vis_mean')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
