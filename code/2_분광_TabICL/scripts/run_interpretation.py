"""4단계: 중요 파장 분석. 산출물: reports/interpretation_v1/

대상 모델은 결과를 보기 전에 정한 3종(로지스틱 회귀, LightGBM, TabICL)이다. --extra로 모델을 더할 수 있다.
방법: 채널별 Permutation Importance, 채널 제거 후 재학습, LightGBM의 SHAP.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from silsok import config, plotting
from silsok.interpret import channel_ablation, permutation_importance, tree_shap
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'interpretation_v1'
W = list(config.WAVELENGTHS)


def cached(name: str, fn):
    path = OUT / f'{name}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    result = fn()
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print('done', name, flush=True)
    return result


def figure(results: dict, target: str, models: list[str]) -> None:
    plotting.setup()
    fig, axes = plotting.new_figure(9.6, 2.5 * len(models), nrows=len(models), sharex=True)
    x = np.arange(len(W))
    for ax, m in zip(np.atleast_1d(axes), models):
        perm, abl = results[(m, target, 'permutation')], results[(m, target, 'ablation')]
        ax.bar(x - 0.2, perm['drop_mean'], width=0.38, color=plotting.SERIES[0], label='채널 값 섞기 (Permutation)')
        ax.bar(x + 0.2, abl['drop_mean'], width=0.38, color=plotting.SERIES[1], label='채널 제거 후 재학습 (Ablation)')
        ax.errorbar(x - 0.2, perm['drop_mean'], yerr=perm['drop_sd_over_folds'], fmt='none', ecolor=plotting.INK2, elinewidth=0.8)
        ax.errorbar(x + 0.2, abl['drop_mean'], yerr=abl['drop_sd_over_folds'], fmt='none', ecolor=plotting.INK2, elinewidth=0.8)
        ax.axhline(0, color=plotting.AXIS, lw=1)
        ax.axvline(11.5, color=plotting.AXIS, lw=0.8, ls='--')
        ax.set_ylabel('Macro F1 감소'); ax.grid(axis='x', visible=False)
        title = f"{MODELS[m].name} (기준 Macro F1 {perm['baseline_macro_f1_fold_mean']:.2f})"
        if m == models[0]:
            plotting.top_legend(ax, title, ncol=2)
        else:
            ax.set_title(title)
    np.atleast_1d(axes)[-1].set_xticks(x, W)
    np.atleast_1d(axes)[-1].set_xlabel('파장 (nm) — 점선 왼쪽 VIS, 오른쪽 NIR')
    plotting.caption(fig, f"{'대분류 3종' if target == 'major3' else '소분류 5종'}. 외부 5-Fold 평가 행에서 계산, 오차 막대는 Fold 간 표준편차.\n"
                          '인접 채널의 상관이 높아 한 채널의 기여는 이웃 채널이 대신할 수 있다. 중요 채널이 소재가 아니라 측정 배치를 구분하는 채널일 가능성도 있다.')
    plotting.save(fig, OUT / f'fig_channel_importance_{target}.png')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--extra', nargs='*', default=[])
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    models = ['logreg', 'lightgbm', 'tabicl'] + [m for m in a.extra if m not in ('logreg', 'lightgbm', 'tabicl')]
    results, rows = {}, []
    for target in ('major3', 'minor5'):
        for m in models:
            dev = a.device if MODELS[m].gpu else 'cpu'
            reps = 5 if MODELS[m].gpu else 10
            results[(m, target, 'permutation')] = cached(f'permutation__{m}__{target}', lambda: permutation_importance(m, target, reps, dev))
            results[(m, target, 'ablation')] = cached(f'ablation__{m}__{target}', lambda: channel_ablation(m, target, dev))
        results[('lightgbm', target, 'shap')] = cached(f'shap__lightgbm__{target}', lambda: tree_shap('lightgbm', target))
        figure(results, target, models)

    refs = pd.read_csv(config.REPORTS_DIR / 'eda_v1' / 'calibration_references.csv')
    batch_diff = refs[refs['batch_no'] > 1].groupby('wavelength')['white_vs_batch1_pct'].apply(lambda s: float(np.abs(s).max())).reindex(W)
    for (m, target, method), r in results.items():
        values = r['mean_abs_shap'] if method == 'shap' else r['drop_mean']
        rho, p = spearmanr(values, batch_diff.to_numpy())
        order = np.argsort(values)[::-1]
        for j, w in enumerate(W):
            rows.append({'model': m, 'target': target, 'method': method, 'wavelength': w, 'value': values[j],
                         'sd_over_folds': r.get('drop_sd_over_folds', [np.nan] * len(W))[j], 'rank': int(np.where(order == j)[0][0]) + 1})
        print(f"{m:<9} {target} {method:<11} top5: {[W[i] for i in order[:5]]}  vis_share: "
              f"{np.clip(values[:12], 0, None).sum() / max(np.clip(values, 0, None).sum(), 1e-12):.2f}  "
              f"spearman_with_white_batch_diff: {rho:+.2f} (p={p:.2f})")
    pd.DataFrame(rows).to_csv(OUT / 'channel_importance.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
