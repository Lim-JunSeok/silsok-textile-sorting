"""3단계 결과 집계: Nested CV 비교표, 선별 요약, 영역 비교, 그림. 산출물: reports/summary_v1/"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from silsok import config, plotting
from silsok.metrics import compute_metrics, group_bootstrap_ci, per_fold_summary
from silsok.models import MODELS

NESTED = config.REPORTS_DIR / 'nested_v1'
COMMON = config.REPORTS_DIR / 'nested_v1_commonwhite'
SCREEN = config.REPORTS_DIR / 'screening_v1'
OUT = config.REPORTS_DIR / 'summary_v1'


def load_nested(nested_dir=None) -> tuple[pd.DataFrame, dict]:
    rows, raw = [], {}
    for path in sorted((nested_dir or NESTED).glob('*.json')):
        r = json.loads(path.read_text(encoding='utf-8'))
        m = r['metrics']
        raw[(r['model'], r['target'], r['region'])] = r
        signals = pd.Series([f['signal'] for f in r['folds']]).value_counts()
        rows.append({
            'model': r['model'], 'model_name': r['model_name'], 'target': r['target'], 'region': r['region'],
            'macro_f1': m['macro_f1'], 'ci_low': m['bootstrap']['macro_f1_ci_low'], 'ci_high': m['bootstrap']['macro_f1_ci_high'],
            'fold_mean': m['per_fold']['macro_f1_mean'], 'fold_sd': m['per_fold']['macro_f1_sd'],
            'balanced_accuracy': m['balanced_accuracy'], 'accuracy': m['accuracy'],
            'master_weighted_macro_f1': m['master_weighted_macro_f1'], 'master_weighted_accuracy': m['master_weighted_accuracy'],
            'master_accuracy_min': m['master_accuracy_min'], 'masters_below_50pct': m['masters_below_50pct'],
            'inner_macro_f1_mean': r['inner_macro_f1_mean'],
            'nylon_recall_batch2': m['nylon_recall_by_batch']['2'], 'nylon_recall_batch3': m['nylon_recall_by_batch']['3'],
            **{f'recall_{c}': v for c, v in m['recall'].items()},
            'selected_signals': '; '.join(f'{k}×{v}' for k, v in signals.items()), 'minutes': r['seconds'] / 60,
        })
    return pd.DataFrame(rows), raw


def nested_model_selection(raw: dict, target: str, nested_dir=None) -> dict:
    """외부 Fold마다 내부 점수가 가장 높은 모델을 골라 그 모델의 외부 예측을 쓴다.
    '16종 중 최고 모델을 고르는 절차' 전체의 성능 추정이며, 표에서 최댓값을 고르는 것보다 덜 낙관적이다."""
    models = [m for (m, t, reg) in raw if t == target and reg == 'all18']
    preds = {m: pd.read_csv((nested_dir or NESTED) / f'{m}__{target}__all18__predictions.csv', dtype={'sample_id': str, 'group_id': str}) for m in models}
    ref = preds[models[0]]
    chosen, y_pred = {}, np.empty(len(ref), dtype=object)
    for k in sorted(ref['outer_fold'].unique()):
        best = max(models, key=lambda m: raw[(m, target, 'all18')]['folds'][k]['inner_macro_f1'])
        chosen[int(k)] = best
        mask = (ref['outer_fold'] == k).to_numpy()
        y_pred[mask] = preds[best]['y_pred'].to_numpy()[mask]
    classes = list(config.TARGETS[target])
    m = compute_metrics(ref['y_true'], y_pred, classes, ref['group_id'])
    m.pop('per_master_accuracy')
    return {'chosen_model_by_fold': chosen, 'macro_f1': m['macro_f1'], 'accuracy': m['accuracy'],
            'balanced_accuracy': m['balanced_accuracy'], 'master_weighted_macro_f1': m['master_weighted_macro_f1'],
            'per_fold': per_fold_summary(ref['y_true'], y_pred, ref['outer_fold'], classes),
            **group_bootstrap_ci(ref['y_true'], y_pred, ref['group_id'], classes, n_boot=1000)}


def blend_by_composition() -> pd.DataFrame:
    """혼방 MASTER별 면 함량과 예측 분포. 면 함량이 높은 혼방이 면으로 불리는지 본다(미리 정한 3개 모델).
    조성(%)은 평가 뒤 결과를 풀이하는 데만 쓴다. 학습 입력이 아니다."""
    from silsok.dataset import load_samples, training_pool
    s = training_pool(load_samples('v1'))
    meta = s[s['label_major3'] == 'blend'].groupby('split_group_id').agg(
        label_minor5=('label_minor5', 'first'), cotton_pct=('meta_cotton_pct', 'first'), n=('sample_id', 'size'))
    for model in ('logreg', 'lightgbm', 'tabicl'):
        for target, natural in (('major3', 'natural'), ('minor5', 'cotton')):
            pr = pd.read_csv(NESTED / f'{model}__{target}__all18__predictions.csv', dtype={'sample_id': str, 'group_id': str})
            pr = pr[pr['group_id'].isin(meta.index)]
            g = pr.groupby('group_id')
            meta[f'{model}_{target}_correct'] = g.apply(lambda d: float((d['y_true'] == d['y_pred']).mean()))
            meta[f'{model}_{target}_as_cotton'] = g.apply(lambda d: float((d['y_pred'] == natural).mean()))
    return meta.reset_index().sort_values('cotton_pct', ascending=False)


def white_reference_comparison(df: pd.DataFrame) -> pd.DataFrame | None:
    """배치별 White 반사율(본 결과)과 공통 White 반사율(교란 점검용)의 Nested CV 결과를 나란히 놓는다."""
    if not any(COMMON.glob('*.json')):
        return None
    cw, raw_cw = load_nested(COMMON)
    cw.to_csv(OUT / 'nested_results_commonwhite.csv', index=False, encoding='utf-8-sig')
    keep = ['model', 'model_name', 'target', 'macro_f1', 'ci_low', 'ci_high', 'fold_sd', 'accuracy', 'selected_signals']
    m = df[df['region'] == 'all18'][keep].merge(cw[keep], on=['model', 'model_name', 'target'], suffixes=('_per_batch', '_common'))
    m['macro_f1_change'] = m['macro_f1_common'] - m['macro_f1_per_batch']
    m.to_csv(OUT / 'white_reference_comparison.csv', index=False, encoding='utf-8-sig')
    selection = {t: nested_model_selection(raw_cw, t, COMMON) for t in ('major3', 'minor5') if (m['target'] == t).sum() == len(MODELS)}

    plotting.setup()
    order = m[m['target'] == 'major3'].sort_values('macro_f1_per_batch')['model'].tolist()
    fig, axes = plotting.new_figure(9.6, 5.4, ncols=2, sharey=True)
    for ax, target, title in zip(axes, ('major3', 'minor5'), ('대분류 3종', '소분류 5종')):
        d = m[m['target'] == target].set_index('model').reindex(order).dropna(subset=['macro_f1_common'])
        y = np.arange(len(d))
        ax.hlines(y, d['macro_f1_common'], d['macro_f1_per_batch'], color=plotting.AXIS, lw=2, zorder=1)
        ax.scatter(d['macro_f1_per_batch'], y, s=44, color=plotting.SERIES[0], zorder=3, edgecolors='white', linewidths=1,
                   label='배치별 White로 나눈 반사율(본 결과)')
        ax.scatter(d['macro_f1_common'], y, s=44, color=plotting.SERIES[1], zorder=3, edgecolors='white', linewidths=1,
                   label='공통 White로 나눈 반사율')
        for yi, v in zip(y, d['macro_f1_change']):
            ax.text(1.02, yi, f'{v:+.2f}', va='center', ha='left', fontsize=8.5, color=plotting.INK)
        ax.set_yticks(y, d['model_name']); ax.set_xlim(0, 1.0); ax.set_ylim(-0.6, len(d) - 0.4)
        ax.set_xlabel('Macro F1 (Nested Grouped CV)'); ax.grid(axis='y', visible=False)
        if target == 'major3':
            plotting.top_legend(ax, title, ncol=1)
        else:
            ax.set_title(title, pad=42)
    plotting.caption(fig, '같은 Raw 측정값에서 White 기준값만 바꿔 Nested CV를 처음부터 다시 수행했다. 오른쪽 숫자: 공통 White로 바꿨을 때의 변화.\n'
                          '배치별 White 기준값의 차이가 배치(=소재) 지문으로 쓰였다면 공통 White에서 점수가 떨어진다.')
    plotting.save(fig, OUT / 'fig_white_reference_comparison.png')
    return m, selection


def figures(df: pd.DataFrame, raw: dict, refs: dict, screen: pd.DataFrame) -> None:
    plotting.setup()
    main = df[df['region'] == 'all18']
    order = main[main['target'] == 'major3'].sort_values('macro_f1')['model'].tolist()

    fig, axes = plotting.new_figure(9.6, 5.2, ncols=2, sharey=True)
    for ax, target, title in zip(axes, ('major3', 'minor5'), ('대분류 3종', '소분류 5종')):
        d = main[main['target'] == target].set_index('model').loc[order]
        y = np.arange(len(d))
        ax.hlines(y, d['ci_low'], d['ci_high'], color=plotting.SERIES[0], lw=2, alpha=0.35)
        ax.scatter(d['macro_f1'], y, s=42, color=plotting.SERIES[0], zorder=3, edgecolors='white', linewidths=1)
        for yi, v in zip(y, d['macro_f1']):
            ax.text(1.02, yi, f'{v:.2f}', va='center', ha='left', fontsize=8.5, color=plotting.INK)
        for name, ls in (('batch_only', '--'), ('brightness', ':')):
            ax.axvline(refs[target][name], color=plotting.INK2, lw=1, ls=ls)
        ax.text(refs[target]['batch_only'], len(d) - 0.35, ' 배치 번호만', fontsize=7.5, color=plotting.INK2,
                ha='right' if refs[target]['batch_only'] > 0.9 else 'left', va='bottom')
        ax.text(refs[target]['brightness'], len(d) - 0.35, ' 밝기만', fontsize=7.5, color=plotting.INK2, ha='left', va='bottom')
        ax.set_yticks(y, d['model_name']); ax.set_xlim(0, 1.0); ax.set_ylim(-0.6, len(d) + 0.2)
        ax.set_xlabel('Macro F1 (외부 5-Fold 전체 예측)'); ax.set_title(title)
        ax.grid(axis='y', visible=False)
    plotting.caption(fig, '점: Nested Grouped CV의 Macro F1. 선: MASTER 단위 부트스트랩 95% 구간. 점선: 측정 배치 번호만 아는 분류기와 밝기만 쓰는 기준선.\n'
                          '주의: 소재와 측정 배치가 겹쳐 있어 이 점수는 소재 구분 능력의 상한 추정이 아니다. 표에서 최고 모델을 고르면 낙관적이다.')
    plotting.save(fig, OUT / 'fig_model_comparison.png')

    best = {t: main[(main['target'] == t) & (main['model'] != 'dummy')].sort_values('macro_f1').iloc[-1]['model'] for t in ('major3', 'minor5')}
    fig, axes = plotting.new_figure(9.6, 4.2, ncols=2, gridspec_kw={'width_ratios': [3, 5]})
    for ax, target in zip(axes, ('major3', 'minor5')):
        r = raw[(best[target], target, 'all18')]
        classes = list(config.TARGETS[target])
        cm = np.array(r['metrics']['confusion'], dtype=float)
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=plotting.SEQ, vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f'{share[i, j]:.0%}\n{int(cm[i, j])}', ha='center', va='center', fontsize=8,
                        color='white' if share[i, j] > 0.55 else plotting.INK)
        labels = [plotting.CLASS_KO[c] for c in classes]
        ax.set_xticks(range(len(classes)), labels, rotation=30, ha='right'); ax.set_yticks(range(len(classes)), labels)
        ax.set_xlabel('예측'); ax.set_ylabel('정답'); ax.grid(False)
        ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'}: {r['model_name']}")
    plotting.caption(fig, '칸: 정답 클래스 안에서의 비율과 시료 수(외부 5-Fold 전체 예측). 표에서 Macro F1이 가장 높은 모델을 골라 그린 것이라 낙관적일 수 있다.')
    plotting.save(fig, OUT / 'fig_confusion_best.png')

    reg = df[df['model'].isin(df[df['region'] != 'all18']['model'].unique())]
    if (reg['region'] != 'all18').any():
        fig, axes = plotting.new_figure(9.2, 3.6, ncols=2, sharey=True)
        names = {'all18': '전체 18채널', 'vis12': 'VIS 12채널', 'nir6': 'NIR 6채널'}
        for ax, target in zip(axes, ('major3', 'minor5')):
            d = reg[reg['target'] == target]
            models = sorted(d['model'].unique(), key=lambda m: list(MODELS).index(m))
            for i, region in enumerate(('all18', 'vis12', 'nir6')):
                v = d[d['region'] == region].set_index('model').reindex(models)
                x = np.arange(len(models)) + (i - 1) * 0.26
                ax.bar(x, v['macro_f1'], width=0.24, color=plotting.SERIES[i], label=names[region])
                ax.errorbar(x, v['macro_f1'], yerr=[v['macro_f1'] - v['ci_low'], v['ci_high'] - v['macro_f1']], fmt='none',
                            ecolor=plotting.INK2, elinewidth=0.9)
                for xi, val in zip(x, v['macro_f1']):
                    ax.text(xi, 0.02, f'{val:.2f}', ha='center', va='bottom', fontsize=7.5, color='white', rotation=90)
            ax.set_xticks(np.arange(len(models)), [MODELS[m].name for m in models]); ax.set_ylim(0, 1)
            ax.set_ylabel('Macro F1'); ax.grid(axis='x', visible=False)
            if target == 'major3':
                plotting.top_legend(ax, '대분류 3종: 파장 영역별', ncol=3)
            else:
                ax.set_title('소분류 5종: 파장 영역별', pad=26)
        plotting.caption(fig, '영역마다 Nested CV를 따로 수행했다. 오차 막대: MASTER 단위 부트스트랩 95% 구간.')
        plotting.save(fig, OUT / 'fig_region_comparison.png')

    s = screen[(screen['basis'] == 'refl') & (screen['target'] == 'major3') & (screen['model'] != 'dummy')]
    pivot = s.pivot_table(index='model', columns='preprocess', values='macro_f1').reindex(
        index=[m for m in order if m != 'dummy'][::-1], columns=[p for p in ('original', 'standard', 'minmax', 'snv', 'l2', 'msc', 'absorbance')])
    fig, ax = plotting.new_figure(7.4, 5.0)
    ax.imshow(pivot.to_numpy(dtype=float), cmap=plotting.SEQ, vmin=0.2, vmax=1.0, aspect='auto')
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.iat[i, j]
            ax.text(j, i, '–' if np.isnan(v) else f'{v:.2f}', ha='center', va='center', fontsize=8,
                    color=plotting.INK2 if np.isnan(v) else ('white' if v > 0.68 else plotting.INK))
    ax.set_xticks(range(pivot.shape[1]), ['Original', 'Standard', 'Min-Max', 'SNV', 'L2', 'MSC', 'Pseudo-Abs.'])
    ax.set_yticks(range(pivot.shape[0]), [MODELS[m].name for m in pivot.index]); ax.grid(False)
    ax.set_title('전처리별 Macro F1 (대분류 3종, 상대 반사율, 기본 설정)')
    plotting.caption(fig, '선별용 결과(튜닝 없음, 외부 5-Fold). "–": 실행하지 않은 조합. 그 모델에서 Original과 수학적으로 같거나,\n'
                          '학습 비용 때문에 미리 제외했다(RealMLP·TabM·1D-CNN). 이 표에서 최댓값을 고르면 낙관적이다.')
    plotting.save(fig, OUT / 'fig_screening_preprocess.png')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df, raw = load_nested()
    df.to_csv(OUT / 'nested_results.csv', index=False, encoding='utf-8-sig')
    screen = pd.concat([pd.read_csv(p) for p in sorted(SCREEN.glob('*.csv'))], ignore_index=True)
    screen.to_csv(OUT / 'screening_all.csv', index=False, encoding='utf-8-sig')

    base = pd.read_csv(config.REPORTS_DIR / 'eda_v1' / 'baselines.csv')
    refs = {t: {'batch_only': float(base[(base.target == t) & base.model.str.startswith('batch_id_only')]['macro_f1'].iloc[0]),
                'brightness': float(base[(base.target == t) & base.model.str.startswith('brightness_1feat')]['macro_f1'].iloc[0])}
            for t in ('major3', 'minor5')}

    # 신호 기준 비교: 세 기준이 모두 실행된 (모델, 전처리) 쌍만 평균
    piv = screen.pivot_table(index=['target', 'model', 'preprocess'], columns='basis', values='macro_f1').dropna()
    basis_cmp = piv.groupby(['target', 'preprocess']).agg(['mean', 'count']).round(3)
    basis_cmp.to_csv(OUT / 'screening_basis_comparison.csv', encoding='utf-8-sig')
    prep_cmp = screen[screen['basis'] == 'refl'].pivot_table(index='model', columns=['target', 'preprocess'], values='macro_f1').round(3)
    prep_cmp.to_csv(OUT / 'screening_preprocess_refl.csv', encoding='utf-8-sig')
    best_screen = screen.sort_values('macro_f1', ascending=False).groupby(['target', 'model']).head(1)

    selection = {t: nested_model_selection(raw, t) for t in ('major3', 'minor5')}
    blend = blend_by_composition()
    blend.to_csv(OUT / 'blend_by_cotton_pct.csv', index=False, encoding='utf-8-sig')
    summary = {'references': refs, 'nested_model_selection': selection,
               'n_nested_runs': int(len(df)), 'n_screening_rows': int(len(screen)),
               'total_compute_minutes': float(df['minutes'].sum())}
    wr = white_reference_comparison(df)
    if wr is not None:
        summary['nested_model_selection_commonwhite'] = wr[1]
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    figures(df, raw, refs, screen)

    cols = ['model_name', 'macro_f1', 'ci_low', 'ci_high', 'fold_sd', 'balanced_accuracy', 'accuracy', 'master_weighted_macro_f1',
            'masters_below_50pct', 'nylon_recall_batch2', 'nylon_recall_batch3', 'selected_signals']
    for t in ('major3', 'minor5'):
        d = df[(df.target == t) & (df.region == 'all18')].sort_values('macro_f1', ascending=False)
        print(f'\n== {t} (all18) ==  refs: {refs[t]}')
        print(d[cols].round(3).to_string(index=False, max_colwidth=46))
        print('recall:', d.set_index('model_name').filter(like='recall_').dropna(axis=1, how='all').round(2).head(4).to_string())
        print('nested model selection:', json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in selection[t].items()
                                                     if k != 'per_fold'}, ensure_ascii=False))
    print('\n== regions ==')
    print(df[df.model.isin(df[df.region != 'all18'].model.unique())].pivot_table(index=['target', 'model'], columns='region', values='macro_f1').round(3))
    print('\n== screening: basis comparison (mean over model×preprocess pairs run on all three) ==')
    print(basis_cmp.to_string())
    print('\n== screening: best signal per model ==')
    print(best_screen[['target', 'model', 'basis', 'preprocess', 'macro_f1']].round(3).sort_values(['target', 'macro_f1'], ascending=[True, False]).to_string(index=False))
    print('\n== blend MASTERs by cotton share (share of samples correct / called cotton) ==')
    print(blend.round(2).to_string(index=False))
    from scipy.stats import spearmanr
    for c in [c for c in blend.columns if c.endswith('_as_cotton')]:
        rho, pv = spearmanr(blend['cotton_pct'], blend[c])
        print(f'spearman(cotton_pct, {c}) = {rho:+.2f} (p={pv:.3f}, n={len(blend)} MASTERs)')
    if wr is not None:
        print('\n== white reference: per-batch vs common (nested CV) ==')
        print(wr[0][['target', 'model_name', 'macro_f1_per_batch', 'macro_f1_common', 'macro_f1_change', 'ci_low_common', 'ci_high_common',
                     'fold_sd_common', 'accuracy_common', 'selected_signals_common']].round(3).sort_values(
                         ['target', 'macro_f1_common'], ascending=[True, False]).to_string(index=False, max_colwidth=44))
        for t_, sel in wr[1].items():
            print('nested model selection (common white):', t_, json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                                             for k, v in sel.items() if k != 'per_fold'}, ensure_ascii=False))
    print(f"\ncompute: {summary['total_compute_minutes']:.0f} process-minutes over {len(df)} nested runs")


if __name__ == '__main__':
    main()
