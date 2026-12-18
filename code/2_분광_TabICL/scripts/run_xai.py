"""E-024 설명 가능한 AI 분석. 산출물: reports/xai_v1/

대상 모델은 E-005와 같은 3종(로지스틱 회귀, LightGBM, TabICL; D-029에서 결과를 보기 전에 정함)이다.
배치별 White 모델(reports/nested_v1)과 공통 White 모델(reports/nested_v1_commonwhite)을 같은 방법으로 다룬다.

단계
  --stage predict   외부 Fold 모델을 다시 적합해(설정은 Nested CV 기록 그대로) 평가 행에서
                    채널·칩·영역 묶음 Permutation, 이득 섭동 민감도, 밝기 바꿔치기, 재현성 원단 사례 분해,
                    로지스틱 계수·기여, LightGBM TreeSHAP 을 계산한다.
  --stage refit     칩 하나 제거 / 칩 하나만으로 다시 학습.
  --stage summarize 표와 그림.

이미 있는 결과(E-005의 채널 Permutation·채널 제거·SHAP 평균)는 다시 만들지 않고 대조에만 쓴다.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from scipy.stats import spearmanr

from silsok import config, external, plotting, xai
from silsok.dataset import load_samples
from silsok.experiment import git_commit
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'xai_v1'
CACHE = OUT / 'cache'
MODEL_KEYS = ('logreg', 'lightgbm', 'tabicl')
TARGETS = ('major3', 'minor5')
WHITES = ('per_batch', 'common')
W = list(config.WAVELENGTHS)
WHITE_KO = {'per_batch': '배치별 White', 'common': '공통 White'}
TARGET_KO = {'major3': '대분류 3종', 'minor5': '소분류 5종'}


def run_predict(model_key: str, target: str, white: str, device: str) -> dict:
    rep = external.load_reproducibility_checked()
    X_rep = external.new_batch_inputs(rep, white)
    rng = np.random.default_rng(20261211)
    n_perm = 5 if MODELS[model_key].gpu else 10
    perturb, subs, contribs, coefs, class_contrib = [], [], [], [], []
    shap_store = None
    t0 = time.time()
    for fm in xai.fold_models(model_key, target, white, device):
        data, test, train = fm['data'], fm['test'], fm['train']
        basis = fm['signal'][0]
        perturb += xai.evaluate_fold(fm, rng, n_perm)
        s, c = xai.case_rows(fm, model_key, rep, X_rep)
        subs += s; contribs += c
        Zte = np.asarray(fm['pre'].transform(data.X[basis][test]), dtype=float)
        if model_key == 'logreg':
            Ztr = np.asarray(fm['pre'].transform(data.X[basis][train]), dtype=float)
            coef, sd = np.asarray(fm['model'].coef_, dtype=float), Ztr.std(axis=0, ddof=1)
            if coef.shape[0] == len(data.classes):
                for ci, cname in enumerate(data.classes):
                    for j, w in enumerate(W):
                        coefs.append({'outer_fold': fm['k'], 'signal': xai.pp.signal_name(fm['signal']), 'class': cname, 'wavelength': w,
                                      'coef': float(coef[ci, j]), 'logit_per_train_sd': float(coef[ci, j] * sd[j])})
                v = xai.linear_contributions(fm['model'], Zte, Ztr.mean(axis=0))       # (n, 채널, 클래스)
                for ti, tname in enumerate(data.classes):
                    m = data.y[test] == ti
                    if m.any():
                        class_contrib.append({'outer_fold': fm['k'], 'true_class': tname, 'n': int(m.sum()), 'sum': v[m].sum(axis=0).tolist()})
        if model_key == 'lightgbm':
            v, _ = xai.tree_shap_values(fm['model'], Zte)
            if shap_store is None:
                shap_store = {'shap': np.full((len(data.y), len(W), v.shape[2]), np.nan), 'z': np.full((len(data.y), len(W)), np.nan),
                              'z_rank': np.full((len(data.y), len(W)), np.nan)}
            shap_store['shap'][test], shap_store['z'][test] = v, Zte
            shap_store['z_rank'][test] = (pd.DataFrame(Zte).rank(pct=True)).to_numpy()
        print(f"  [{model_key} {target} {white}] fold {fm['k']} {xai.pp.signal_name(fm['signal'])} {time.time() - t0:.0f}s", flush=True)
    if shap_store is not None:
        np.savez_compressed(OUT / f'shap_values__lightgbm__{target}__{white}.npz', **shap_store, wavelengths=np.array(W),
                            classes=np.array(config.TARGETS[target]), sample_id=external.fabric_data(target, white).sample_id)
    return {'model': model_key, 'target': target, 'white': white, 'n_perm': n_perm, 'perturbations': perturb, 'case_substitution': subs,
            'case_contributions': contribs, 'logreg_coefficients': coefs, 'logreg_class_contributions': class_contrib,
            'seconds': round(time.time() - t0, 1), 'git_commit': git_commit()}


def _load(prefix: str) -> list[dict]:
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(CACHE.glob(f'{prefix}__*.json'))]


def _tag(df: pd.DataFrame, r: dict) -> pd.DataFrame:
    for i, k in enumerate(('model', 'target', 'white')):
        df.insert(i, k, r[k])
    return df


def white_difference_magnitude() -> pd.DataFrame:
    """배치 사이 White 기준값(White − Dark)의 채널별 상대 차이. 섭동 크기의 눈금으로 쓴다."""
    wmd = external.white_minus_dark_v2()
    rows = []
    for a in wmd.index:
        for b in wmd.index:
            if a < b:
                d = (wmd.loc[b] / wmd.loc[a] - 1).to_numpy() * 100
                rows.append({'batch_a': int(a), 'batch_b': int(b), 'rms_pct': float(np.sqrt((d ** 2).mean())), 'max_abs_pct': float(np.abs(d).max()),
                             'wavelength_of_max': int(W[int(np.abs(d).argmax())]), 'sd_across_channels_pct': float(d.std(ddof=1)),
                             'mean_pct': float(d.mean())})
    return pd.DataFrame(rows)


def summarize() -> None:
    plotting.setup()
    recs = _load('pred')
    if not recs:
        print('predict 캐시가 없다'); return
    key = ['model', 'target', 'white']
    pert = pd.concat([_tag(pd.DataFrame(r['perturbations']), r) for r in recs], ignore_index=True)
    pert['macro_f1_drop'] = pert['base_macro_f1'] - pert['macro_f1']
    pert['accuracy_drop'] = pert['base_accuracy'] - pert['accuracy']
    pert.to_csv(OUT / 'perturbation_by_fold.csv', index=False, encoding='utf-8-sig')

    # ---- 1. 묶음 Permutation(채널·칩·영역) ----
    perm = pert[pert['kind'].str.startswith('permute_')]
    by_fold = perm.groupby(key + ['kind', 'group', 'outer_fold'], sort=False)[['macro_f1_drop', 'base_macro_f1']].mean().reset_index()
    imp = by_fold.groupby(key + ['kind', 'group'], sort=False).agg(drop_mean=('macro_f1_drop', 'mean'), drop_sd_over_folds=('macro_f1_drop', lambda v: v.std(ddof=1)),
                                                                   baseline_macro_f1_fold_mean=('base_macro_f1', 'mean')).reset_index()
    imp['kind'] = imp['kind'].str.replace('permute_', '')
    imp.to_csv(OUT / 'permutation_importance.csv', index=False, encoding='utf-8-sig')

    ch = imp[imp['kind'] == 'channel'].assign(wavelength=lambda d: d['group'].astype(int))
    wide = ch.pivot_table(index=['model', 'target', 'wavelength'], columns='white', values='drop_mean').reset_index()
    cmp_rows = []
    for (m, t), d in wide.groupby(['model', 'target'], sort=False):
        d = d.sort_values('wavelength')
        row = {'model': m, 'target': t}
        if {'per_batch', 'common'} <= set(d.columns) and d[['per_batch', 'common']].notna().all().all():
            row['spearman_per_batch_vs_common'] = float(spearmanr(d['per_batch'], d['common'])[0])
            for wh in WHITES:
                top = d.sort_values(wh, ascending=False)['wavelength'].head(4).tolist()
                row[f'top4_{wh}'] = ' '.join(map(str, top))
                row[f'rank_860_{wh}'] = int(d[wh].rank(ascending=False)[d['wavelength'] == 860].iloc[0])
                row[f'rank_900_{wh}'] = int(d[wh].rank(ascending=False)[d['wavelength'] == 900].iloc[0])
                row[f'nir_share_of_total_drop_{wh}'] = float(d.loc[d['wavelength'] >= 730, wh].clip(lower=0).sum() / d[wh].clip(lower=0).sum())
        e005 = config.REPORTS_DIR / 'interpretation_v1' / f'permutation__{m}__{t}.json'
        if e005.exists() and 'per_batch' in d.columns and d['per_batch'].notna().all():                    # 방법 대조: E-005의 채널 Permutation과 순위가 같은가
            row['spearman_with_E005_per_batch'] = float(spearmanr(d['per_batch'], json.loads(e005.read_text(encoding='utf-8'))['drop_mean'])[0])
        cmp_rows.append(row)
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(OUT / 'channel_importance_per_batch_vs_common.csv', index=False, encoding='utf-8-sig')

    # ---- 2. 이득(Calibration) 민감도와 밝기 바꿔치기 ----
    gain = pert[~pert['kind'].str.startswith('permute_')].copy()
    gain['refl_basis'] = gain['signal'].str.startswith('refl')
    wavg = lambda d, c: float(np.average(d[c], weights=d['n']))  # noqa: E731
    g_rows = []
    for k, d in gain.groupby(key + ['kind', 'group', 'pct'], sort=False, dropna=False):
        white_only = d['flip_rate'].where(d['refl_basis'], 0.0)           # White 기준값만 틀린 경우: Raw·Calibrated 기반 Fold는 영향 없음
        g_rows.append({**dict(zip(key + ['kind', 'group', 'pct'], k)), 'n_folds': d['outer_fold'].nunique(), 'folds_with_refl_basis': int(d.groupby('outer_fold')['refl_basis'].first().sum()),
                       'flip_rate_input_gain': wavg(d, 'flip_rate'), 'flip_rate_white_error_only': float(np.average(white_only, weights=d['n'])),
                       'flip_rate_max_over_draws': float(d.groupby(d['rep'].fillna(0) if 'rep' in d else 0)['flip_rate'].mean().max()),
                       'accuracy_drop': wavg(d, 'accuracy_drop'), 'macro_f1_drop': float(d['macro_f1_drop'].mean())})
    gs = pd.DataFrame(g_rows)
    gs.to_csv(OUT / 'gain_sensitivity.csv', index=False, encoding='utf-8-sig')
    wd = white_difference_magnitude()
    wd.to_csv(OUT / 'white_difference_magnitude.csv', index=False, encoding='utf-8-sig')

    # ---- 3. 칩 제거 / 칩 단독 재학습 ----
    refit = _load('refit')
    chip = None
    if refit:
        rf = pd.concat([_tag(pd.DataFrame(r['rows']), r) for r in refit], ignore_index=True)
        rf.to_csv(OUT / 'chip_refit_by_fold.csv', index=False, encoding='utf-8-sig')
        base = rf[rf['kind'] == 'all18'].set_index(key + ['outer_fold'])['macro_f1']
        rf['macro_f1_change_vs_all18'] = rf['macro_f1'] - base.reindex(pd.MultiIndex.from_frame(rf[key + ['outer_fold']])).to_numpy()
        chip = rf.groupby(key + ['kind', 'group'], sort=False).agg(n_channels=('n_channels', 'first'), macro_f1_fold_mean=('macro_f1', 'mean'),
                                                                   macro_f1_fold_sd=('macro_f1', lambda v: v.std(ddof=1)),
                                                                   change_vs_all18=('macro_f1_change_vs_all18', 'mean')).reset_index()
        chip.to_csv(OUT / 'chip_refit.csv', index=False, encoding='utf-8-sig')

    # ---- 4. 로지스틱 회귀 계수와 클래스별 기여 ----
    coef = pd.concat([_tag(pd.DataFrame(r['logreg_coefficients']), r) for r in recs if r['logreg_coefficients']], ignore_index=True)
    coef.to_csv(OUT / 'logreg_coefficients_by_fold.csv', index=False, encoding='utf-8-sig')
    cm = coef.groupby(key + ['class', 'wavelength'], sort=False).agg(logit_per_train_sd_mean=('logit_per_train_sd', 'mean'),
                                                                    sign_agreement_over_folds=('logit_per_train_sd', lambda v: float(max((v > 0).mean(), (v < 0).mean()))),
                                                                    signals=('signal', lambda v: ', '.join(sorted(set(v))))).reset_index()
    cm.to_csv(OUT / 'logreg_coefficients.csv', index=False, encoding='utf-8-sig')
    cc_rows = []
    for r in recs:
        acc = {}
        for c in r['logreg_class_contributions']:
            s, n = acc.get(c['true_class'], (0, 0))
            acc[c['true_class']] = (s + np.array(c['sum']), n + c['n'])
        classes = list(config.TARGETS[r['target']])
        for tname, (s, n) in acc.items():
            mean = s / n                                                         # (채널, 클래스)
            for j, w in enumerate(W):
                for ci, cname in enumerate(classes):
                    cc_rows.append({'model': r['model'], 'target': r['target'], 'white': r['white'], 'true_class': tname, 'logit_class': cname,
                                    'wavelength': w, 'mean_contribution': float(mean[j, ci]), 'n_rows': int(n)})
    cc = pd.DataFrame(cc_rows)
    cc.to_csv(OUT / 'logreg_class_contributions.csv', index=False, encoding='utf-8-sig')

    # ---- 5. LightGBM SHAP: 클래스별 크기·방향, 밝기와의 관계 ----
    fabric = load_samples('v1')
    vis_mean = fabric[[f'refl_{w}' for w in config.VIS_WAVELENGTHS]].to_numpy(dtype=float).mean(axis=1)
    bright = pd.qcut(pd.Series(vis_mean).rank(method='first'), 3, labels=['어두움', '중간', '밝음']).astype(str).to_numpy()
    shap_rows, sb_rows = [], []
    for target in TARGETS:
        for white in WHITES:
            path = OUT / f'shap_values__lightgbm__{target}__{white}.npz'
            if not path.exists():
                continue
            z = np.load(path, allow_pickle=True)
            v, rank = z['shap'], z['z_rank']
            classes = list(z['classes'])
            y = fabric[f'label_{target}'].to_numpy()
            assert (z['sample_id'] == fabric['sample_id'].to_numpy()).all()
            for ci, cname in enumerate(classes):
                own = y == cname
                for j, w in enumerate(W):
                    shap_rows.append({'target': target, 'white': white, 'class': cname, 'wavelength': w,
                                      'mean_abs_shap': float(np.abs(v[:, j, ci]).mean()), 'mean_shap_on_true_class_rows': float(v[own, j, ci].mean()),
                                      'spearman_feature_vs_shap': float(spearmanr(rank[:, j], v[:, j, ci])[0]),
                                      'spearman_brightness_vs_shap': float(spearmanr(vis_mean, v[:, j, ci])[0])})
                total = np.abs(v[:, :, ci]).sum(axis=1)
                for b in ('어두움', '중간', '밝음'):
                    sb_rows.append({'target': target, 'white': white, 'class': cname, 'brightness': b, 'n': int((bright == b).sum()),
                                    'mean_total_abs_shap': float(total[bright == b].mean()),
                                    'vis_share_of_abs_shap': float(np.abs(v[bright == b][:, :12, ci]).sum() / np.abs(v[bright == b][:, :, ci]).sum())})
    sh = pd.DataFrame(shap_rows)
    sh.to_csv(OUT / 'lightgbm_shap_by_class.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(sb_rows).to_csv(OUT / 'lightgbm_shap_by_brightness.csv', index=False, encoding='utf-8-sig')

    # ---- 6. 사례: 재현성 원단의 기존 측정 대 재측정 ----
    subs = pd.concat([_tag(pd.DataFrame(r['case_substitution']), r) for r in recs if r['case_substitution']], ignore_index=True)
    base = subs[subs['input'] == 'original'].set_index(key + ['physical_id'])['p_true']
    new = subs[subs['input'] == 'remeasured'].set_index(key + ['physical_id'])['p_true']
    idx = pd.MultiIndex.from_frame(subs[key + ['physical_id']])
    subs['p_true_original'], subs['p_true_remeasured'] = base.reindex(idx).to_numpy(), new.reindex(idx).to_numpy()
    # 기존 스펙트럼에 재측정 값을 한 묶음만 넣었을 때 정답 확률이 얼마나 움직이는가(+이면 그 묶음의 변화가 정답 쪽으로 밀었다)
    subs['delta_p_true'] = np.where(subs['input'].str.startswith('original_with'), subs['p_true'] - subs['p_true_original'],
                                    np.where(subs['input'].str.startswith('remeasured_with'), subs['p_true'] - subs['p_true_remeasured'], np.nan))
    subs.to_csv(OUT / 'case_substitution.csv', index=False, encoding='utf-8-sig')
    contrib = pd.concat([_tag(pd.DataFrame(r['case_contributions']), r) for r in recs if r['case_contributions']], ignore_index=True)
    contrib['contribution_change'] = contrib['contribution_remeasured'] - contrib['contribution_original']
    contrib.to_csv(OUT / 'case_contributions.csv', index=False, encoding='utf-8-sig')
    case_pred = subs[subs['input'].isin(['original', 'remeasured'])].pivot_table(index=key + ['physical_id', 'y_true'], columns='input', values='pred', aggfunc='first').reset_index()
    case_pred.to_csv(OUT / 'case_predictions.csv', index=False, encoding='utf-8-sig')

    # ---- 7. 채널 간 상관 ----
    R = fabric[[f'refl_{w}' for w in W]].to_numpy(dtype=float)
    snv = (R - R.mean(axis=1, keepdims=True)) / R.std(axis=1, ddof=1, keepdims=True)
    corr = {'refl': np.corrcoef(R.T), 'refl_snv': np.corrcoef(snv.T)}
    crow = [{'representation': name, 'wavelength_a': W[i], 'wavelength_b': W[j], 'pearson_r': float(c[i, j])} for name, c in corr.items()
            for i in range(18) for j in range(18)]
    pd.DataFrame(crow).to_csv(OUT / 'channel_correlation.csv', index=False, encoding='utf-8-sig')

    figures(imp, cmp, gs, wd, chip, cm, sh, subs, contrib, corr)

    adjacent = [float(corr['refl'][i, i + 1]) for i in range(17)]
    off = corr['refl'][np.triu_indices(18, 1)]
    rnd = gs[gs['kind'] == 'gain_random_all_channels']
    summary = {
        'experiment_id': 'E-024', 'git_commit': git_commit(), 'models': list(MODEL_KEYS), 'targets': list(TARGETS), 'whites': list(WHITES),
        'n_predict_records': len(recs), 'n_refit_records': len(refit),
        'channel_correlation_refl': {'adjacent_min': min(adjacent), 'adjacent_median': float(np.median(adjacent)), 'all_pairs_min': float(off.min()),
                                     'all_pairs_median': float(np.median(off)), 'pairs_above_0.95': int((off > 0.95).sum()), 'n_pairs': int(len(off))},
        'white_difference_between_batches_pct': {'rms_min': float(wd['rms_pct'].min()), 'rms_max': float(wd['rms_pct'].max()), 'max_abs': float(wd['max_abs_pct'].max())},
        'flip_rate_random_gain': {f"{r.model}|{r.target}|{r.white}|sd{r.pct}%": round(r.flip_rate_input_gain, 4) for r in rnd.itertuples()},
        'limits': ['채널 간 상관이 높아 단일 채널의 중요도는 이웃 채널이 대신할 수 있다. 값은 모델의 의존도이지 물리적 중요도가 아니다.',
                   'AS7265x(410~940 nm, 18개 넓은 대역)로는 섬유의 화학 결합 흡수 피크를 직접 볼 수 없다. 피크 귀속 해석을 하지 않았다.',
                   '소재와 Calibration 배치가 겹쳐 있어, 중요한 채널이 소재 신호인지 배치 지문인지 이 분석만으로 가를 수 없다.',
                   'TabICL은 한 번에 넣는 행 수에 따라 확률이 조금 달라져, 섭동 사본은 같은 호출 안의 원본 예측과 비교했다.',
                   '사례 분해는 재현성 원단 10개(MASTER 5개)뿐이다.'],
    }
    external.write_json(OUT / 'summary.json', summary)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    print(cmp.round(3).to_string(index=False))
    print(imp[imp['kind'] != 'channel'].round(3).to_string(index=False))
    print(rnd[key + ['pct', 'folds_with_refl_basis', 'flip_rate_input_gain', 'flip_rate_white_error_only', 'accuracy_drop']].round(3).to_string(index=False))
    print(gs[gs['kind'] == 'brightness_swap'][key + ['flip_rate_input_gain', 'accuracy_drop', 'macro_f1_drop']].round(3).to_string(index=False))
    if chip is not None:
        print(chip.round(3).to_string(index=False))
    print(wd.round(2).to_string(index=False))


def figures(imp, cmp, gs, wd, chip, cm, sh, subs, contrib, corr) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    names = {m: MODELS[m].name for m in MODEL_KEYS}
    DIV = LinearSegmentedColormap.from_list('div', ['#1b64be', '#84b9f3', '#d9d9d9', '#f9b28c', '#c9481a'])
    x = np.arange(len(W))

    # 그림 1: 채널 Permutation — 배치별 White 대 공통 White
    ch = imp[imp['kind'] == 'channel'].assign(wavelength=lambda d: d['group'].astype(int))
    for target in TARGETS:
        fig, axes = plotting.new_figure(9.6, 7.0, nrows=3, sharex=True)
        for ax, m in zip(axes, MODEL_KEYS):
            for i, white in enumerate(WHITES):
                d = ch[(ch['model'] == m) & (ch['target'] == target) & (ch['white'] == white)].set_index('wavelength').reindex(W)
                if d['drop_mean'].isna().all():
                    continue
                ax.bar(x + (i - 0.5) * 0.4, d['drop_mean'], width=0.38, color=plotting.SERIES[i],
                       label=f"{WHITE_KO[white]} 모델 (기준 Macro F1 {d['baseline_macro_f1_fold_mean'].iloc[0]:.2f})")
                ax.errorbar(x + (i - 0.5) * 0.4, d['drop_mean'], yerr=d['drop_sd_over_folds'], fmt='none', ecolor=plotting.INK2, elinewidth=0.8)
            ax.axhline(0, color=plotting.AXIS, lw=1); ax.axvline(11.5, color=plotting.AXIS, lw=0.8, ls='--')
            ax.set_ylabel('Macro F1 감소'); ax.grid(axis='x', visible=False)
            plotting.top_legend(ax, names[m], ncol=2)
        axes[-1].set_xticks(x, W); axes[-1].set_xlabel('파장 (nm) — 점선 왼쪽 VIS, 오른쪽 NIR')
        plotting.caption(fig, f'{TARGET_KO[target]}. 채널 하나의 값을 평가 행 안에서 섞었을 때의 Macro F1 감소(외부 5-Fold 평균, 오차 막대는 Fold 간 표준편차).\n'
                              '인접 채널의 상관이 높아 값은 모델의 의존도이지 물리적 중요도가 아니다. 소재와 측정 배치가 겹쳐 있어 중요한 채널이 배치 지문일 수 있다.')
        plotting.save_all(fig, OUT / f'fig_channel_permutation_white_comparison_{target}.png',
                          ch[ch['target'] == target][['model', 'white', 'wavelength', 'drop_mean', 'drop_sd_over_folds', 'baseline_macro_f1_fold_mean']])

    # 그림 2: 칩·영역 묶음 Permutation
    grp = imp[imp['kind'].isin(['chip', 'region'])]
    order = list(xai.CHIP_GROUPS) + list(xai.REGION_GROUPS)
    label = {'AS72651': 'AS72651\n610·680·730\n760·810·860', 'AS72652': 'AS72652\n560·585·645\n705·900·940', 'AS72653': 'AS72653\n410~535',
             'VIS': 'VIS 12채널\n410~705', 'NIR': 'NIR 6채널\n730~940'}
    fig, axes = plotting.new_figure(11.0, 6.4, nrows=2, ncols=2, sharey=True)
    for i, white in enumerate(WHITES):
        for j, target in enumerate(TARGETS):
            ax = axes[i, j]
            for k, m in enumerate(MODEL_KEYS):
                d = grp[(grp['model'] == m) & (grp['target'] == target) & (grp['white'] == white)].set_index('group').reindex(order)
                if d['drop_mean'].isna().all():
                    continue
                ax.bar(np.arange(5) + (k - 1) * 0.27, d['drop_mean'], width=0.25, color=plotting.SERIES[k], label=names[m])
                ax.errorbar(np.arange(5) + (k - 1) * 0.27, d['drop_mean'], yerr=d['drop_sd_over_folds'], fmt='none', ecolor=plotting.INK2, elinewidth=0.8)
            ax.axvline(2.5, color=plotting.AXIS, lw=0.8, ls='--'); ax.grid(axis='x', visible=False)
            ax.set_xticks(range(5), [label[g] for g in order], fontsize=7.5)
            title = f'{TARGET_KO[target]} · {WHITE_KO[white]} 모델'
            if i == 0 and j == 0:
                plotting.top_legend(ax, title, ncol=3)
            else:
                ax.set_title(title, pad=26 if i == 0 else None)     # 윗줄은 범례가 있는 칸과 제목 높이를 맞춘다
            if j == 0:
                ax.set_ylabel('Macro F1 감소')
    plotting.caption(fig, '묶음의 채널들을 한 덩어리로 다른 시료의 값과 바꿨을 때의 Macro F1 감소(외부 5-Fold 평균, 오차 막대는 Fold 간 표준편차). 점선 왼쪽은 센서 칩 3개, 오른쪽은 파장 영역.\n'
                          '칩과 채널의 대응은 제조사 자료 기준의 일반 지식이다(D-042). 칩마다 채널 수는 같지만(6개) 영역은 12개 대 6개라 직접 견줄 수 없다.')
    plotting.save_all(fig, OUT / 'fig_chip_region_permutation.png', grp)

    # 그림 3: 이득 섭동 민감도(모든 채널에 무작위 배율)
    rnd = gs[gs['kind'] == 'gain_random_all_channels']
    fig, axes = plotting.new_figure(10.0, 4.3, ncols=2, sharey=True)
    for ax, target in zip(axes, TARGETS):
        for k, m in enumerate(MODEL_KEYS):
            for white, ls, mk in (('per_batch', '-', 'o'), ('common', '--', 's')):
                d = rnd[(rnd['model'] == m) & (rnd['target'] == target) & (rnd['white'] == white)].sort_values('pct')
                if len(d):
                    ax.plot(d['pct'], d['flip_rate_input_gain'] * 100, color=plotting.SERIES[k], ls=ls, marker=mk, ms=5.5,
                            label=f'{names[m]} · {WHITE_KO[white]}')
        ax.axvspan(wd['sd_across_channels_pct'].min(), wd['sd_across_channels_pct'].max(), color=plotting.GRID, alpha=0.7, lw=0)
        ax.set_xscale('log'); ax.set_xticks([0.5, 1, 2, 4], ['0.5', '1', '2', '4']); ax.set_xlabel('채널별 배율의 표준편차 (%)')
        ax.xaxis.set_minor_formatter(NullFormatter())
        if target == 'major3':
            plotting.top_legend(ax, TARGET_KO[target], ncol=2, fontsize=7.5); ax.set_ylabel('예측이 바뀐 평가 시료 (%)')
            pad = 10 + 16 * max(1, -(-len(ax.get_legend_handles_labels()[0]) // 2))
        else:
            ax.set_title(TARGET_KO[target], pad=pad)
    plotting.caption(fig, '모든 평가 시료의 18채널에 같은 무작위 배율(평균 1, 가로축의 표준편차)을 곱했을 때 예측이 바뀐 비율. 배율 10벌의 평균, 외부 5-Fold.\n'
                          f"회색 띠는 실제 배치 쌍 사이 White 기준값 차이의 채널 간 표준편차 범위({wd['sd_across_channels_pct'].min():.1f}~{wd['sd_across_channels_pct'].max():.1f}%, 1~5차). "
                          '실선 = 배치별 White 모델, 파선 = 공통 White 모델.')
    plotting.save_all(fig, OUT / 'fig_gain_sensitivity.png', rnd)

    # 그림 4: SHAP Summary (LightGBM, 클래스별)
    rng = np.random.default_rng(0)
    for target in TARGETS:
        for white in WHITES:
            path = OUT / f'shap_values__lightgbm__{target}__{white}.npz'
            if not path.exists():
                continue
            z = np.load(path, allow_pickle=True)
            v, rank = z['shap'], z['z_rank']
            classes = list(z['classes'])
            fig, axes = plotting.new_figure(3.3 * len(classes) + 0.6, 5.6, ncols=len(classes), sharey=True)
            rows = []
            lim = float(np.quantile(np.abs(v), 0.999))
            for ax, (ci, cname) in zip(axes, enumerate(classes)):
                for j in range(len(W)):
                    pick = rng.choice(len(v), 500, replace=False)
                    xs, cs = v[pick, j, ci], rank[pick, j]
                    ax.scatter(xs, j + rng.uniform(-0.32, 0.32, len(pick)), c=cs, cmap=DIV, vmin=0, vmax=1, s=4, lw=0, rasterized=True)
                    rows.append(pd.DataFrame({'class': cname, 'wavelength': W[j], 'shap': np.round(xs, 4), 'feature_percentile_in_fold': np.round(cs, 3)}))
                ax.axvline(0, color=plotting.AXIS, lw=1); ax.set_xlim(-lim, lim); ax.set_ylim(-0.7, 17.7)
                ax.axhline(11.5, color=plotting.AXIS, lw=0.8, ls='--')
                ax.set_title(plotting.CLASS_KO[cname], fontsize=10); ax.set_xlabel('SHAP (로짓)')
                ax.grid(axis='y', visible=False)
            axes[0].set_yticks(range(len(W)), W); axes[0].set_ylabel('파장 (nm)')
            sm = __import__('matplotlib').cm.ScalarMappable(cmap=DIV)
            sm.set_array([0, 1])
            cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.01, ticks=[0, 1]); cb.ax.set_yticklabels(['낮음', '높음']); cb.set_label('채널 값(Fold 안 순위)', fontsize=8)
            plotting.caption(fig, f'LightGBM · {TARGET_KO[target]} · {WHITE_KO[white]} 모델. 점 하나 = 외부 Fold 평가 시료 하나(채널당 500개 표본), 가로 = 그 채널이 해당 클래스 로짓에 준 기여.\n'
                                  '채널 값은 Fold가 고른 전처리(SNV 또는 MSC) 뒤의 값이다. 채널 간 상관이 높아 기여는 이웃 채널 사이에서 나뉘거나 옮겨질 수 있다. 점선 위가 NIR.')
            plotting.save_all(fig, OUT / f'fig_shap_summary_lightgbm_{target}_{white}.png', pd.concat(rows, ignore_index=True))

    # 그림 5: 사례 — 51-5, 51-12, 22-28: 재측정 값을 채널 하나씩 넣었을 때 정답 확률 변화
    cases = [('51-5', 'minor5'), ('51-12', 'minor5'), ('22-28', 'minor5')]
    d0 = subs[(subs['input'] == 'original_with_remeasured_channel') & (subs['white'] == 'per_batch')]
    fig, axes = plotting.new_figure(10.5, 7.0, nrows=3, sharex=True)
    data = []
    for ax, (pid, target) in zip(axes, cases):
        for k, m in enumerate(MODEL_KEYS):
            d = d0[(d0['physical_id'] == pid) & (d0['target'] == target) & (d0['model'] == m)].assign(w=lambda t: t['group'].astype(int)).set_index('w').reindex(W)
            if d['delta_p_true'].isna().all():
                continue
            ax.bar(x + (k - 1) * 0.27, d['delta_p_true'], width=0.25, color=plotting.SERIES[k],
                   label=f"{names[m]} (정답 확률 {d['p_true_original'].iloc[0]:.2f} → {d['p_true_remeasured'].iloc[0]:.2f})")
            data.append(d.reset_index()[['model', 'target', 'white', 'physical_id', 'y_true', 'w', 'delta_p_true', 'p_true_original', 'p_true_remeasured']])
        ax.axhline(0, color=plotting.AXIS, lw=1); ax.axvline(11.5, color=plotting.AXIS, lw=0.8, ls='--'); ax.grid(axis='x', visible=False)
        ax.set_ylabel('정답 확률의 변화')
        truth = d0[(d0['physical_id'] == pid) & (d0['target'] == target)]['y_true'].iloc[0]
        plotting.top_legend(ax, f'{pid} (정답 {plotting.CLASS_KO[truth]})', ncol=3, fontsize=7.5)
    axes[-1].set_xticks(x, W); axes[-1].set_xlabel('재측정 값으로 바꿔 넣은 채널 (nm)')
    plotting.caption(fig, '기존 측정 스펙트럼에서 채널 하나만 재측정 값으로 바꿨을 때 정답 클래스 확률이 얼마나 움직이는가(소분류, 배치별 White 모델, 그 MASTER가 학습에 없던 외부 Fold 모델).\n'
                          '범례의 화살표는 18채널을 모두 바꿨을 때(= 재측정 스펙트럼)의 정답 확률. 채널별 변화의 합은 전체 변화와 같지 않다(전처리와 모델이 비선형). 시료 3개의 사례다.')
    if data:
        plotting.save_all(fig, OUT / 'fig_case_channel_substitution.png', pd.concat(data, ignore_index=True))

    # 그림 6: 채널 상관
    fig, axes = plotting.new_figure(10.0, 4.6, ncols=2)
    for ax, (name, c) in zip(axes, corr.items()):
        im = ax.imshow(c, cmap=DIV, vmin=-1, vmax=1)
        ax.set_xticks(range(18), W, rotation=90, fontsize=7); ax.set_yticks(range(18), W, fontsize=7); ax.grid(False)
        ax.set_title('상대 반사율' if name == 'refl' else '상대 반사율 + SNV', fontsize=10)
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label='Pearson r')
    plotting.caption(fig, '원단 1,678개의 채널 간 상관. 왼쪽: 밝기가 모든 채널을 함께 움직여 거의 모든 쌍이 강하게 상관된다. 오른쪽: 시료별 평균·표준편차를 뺀 뒤(SNV)의 모양 상관.\n'
                          '상관이 높은 채널끼리는 SHAP·Permutation 중요도가 서로 대신할 수 있다.')
    plotting.save_all(fig, OUT / 'fig_channel_correlation.png', pd.DataFrame(
        [{'representation': n, 'wavelength_a': W[i], 'wavelength_b': W[j], 'pearson_r': c[i, j]} for n, c in corr.items() for i in range(18) for j in range(18)]))

    # 그림 7: 로지스틱 회귀 표준화 계수(클래스 × 채널)
    for target in TARGETS:
        classes = list(config.TARGETS[target])
        fig, axes = plotting.new_figure(10.5, 0.55 * len(classes) + 2.2, ncols=2, sharey=True)
        d0 = cm[(cm['model'] == 'logreg') & (cm['target'] == target)]
        if d0.empty:
            continue
        lim = float(d0['logit_per_train_sd_mean'].abs().quantile(0.98))
        for ax, white in zip(axes, WHITES):
            d = d0[d0['white'] == white]
            if d.empty:
                continue
            M = d.pivot(index='class', columns='wavelength', values='logit_per_train_sd_mean').loc[classes, W].to_numpy()
            im = ax.imshow(M, cmap=DIV, vmin=-lim, vmax=lim, aspect='auto')
            ax.set_xticks(range(18), W, rotation=90, fontsize=7.5); ax.set_yticks(range(len(classes)), [plotting.CLASS_KO[c] for c in classes]); ax.grid(False)
            ax.set_title(f"{WHITE_KO[white]} 모델 ({d['signals'].iloc[0]})", fontsize=9.5)
        fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label='로짓 변화 / 채널 1 표준편차')
        plotting.caption(fig, f'로지스틱 회귀 · {TARGET_KO[target]}. 계수 × 학습 행의 채널 표준편차(외부 5-Fold 평균). 붉을수록 그 채널 값이 클 때 그 클래스 쪽으로, 푸를수록 반대로.\n'
                              'Fold마다 고른 전처리가 다르면(제목의 괄호) 서로 다른 특징 공간의 계수가 평균됐다. 상관된 채널의 계수는 부호가 엇갈려 상쇄될 수 있다.')
        plotting.save_all(fig, OUT / f'fig_logreg_coefficients_{target}.png', d0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['predict', 'refit', 'summarize'], required=True)
    ap.add_argument('--models', nargs='*', default=list(MODEL_KEYS))
    ap.add_argument('--targets', nargs='*', default=list(TARGETS))
    ap.add_argument('--whites', nargs='*', default=list(WHITES))
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage == 'summarize':
        summarize(); return
    for m in args.models:
        for white in args.whites:
            for target in args.targets:
                prefix = 'pred' if args.stage == 'predict' else 'refit'
                path = CACHE / f'{prefix}__{m}__{target}__{white}.json'
                if path.exists():
                    continue
                t0 = time.time()
                if args.stage == 'predict':
                    rec = run_predict(m, target, white, args.device)
                else:
                    rec = {'model': m, 'target': target, 'white': white, 'rows': xai.group_refit(m, target, white, args.device),
                           'git_commit': git_commit()}
                external.write_json(path, rec)
                print(f'[완료] {args.stage} {m} {target} {white} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
