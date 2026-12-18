"""v2 실험의 종합표: 공통 White 적용 전후의 교차검증 성능과, 실제 새 Calibration(5차 배치)에서의 성능을 한 표에 놓는다.

입력은 이미 만들어진 결과 파일뿐이다(새 학습 없음).
  교차검증      reports/summary_v1/nested_results.csv, nested_results_commonwhite.csv   (E-003, E-008)
  재측정 원단   reports/reproducibility_models_v2/predictions.csv                        (E-010, 시료 10개)
  의류          reports/garment_external_v2/summary_by_model.csv                         (E-011, 확정 4벌 / 잠정 14벌)
산출물: reports/summary_v2/
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from silsok import config, plotting
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'summary_v2'
S1 = config.REPORTS_DIR / 'summary_v1'
WHITE_KO = {'per_batch': '배치별 White', 'common': '공통 White'}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cv = {'per_batch': pd.read_csv(S1 / 'nested_results.csv'), 'common': pd.read_csv(S1 / 'nested_results_commonwhite.csv')}
    rp = pd.read_csv(config.REPORTS_DIR / 'reproducibility_models_v2' / 'predictions.csv')
    gs = pd.read_csv(config.REPORTS_DIR / 'garment_external_v2' / 'summary_by_model.csv')
    order = [k for k in MODELS if k != 'dummy']
    rows = []
    for white, c in cv.items():
        c = c[(c['region'] == 'all18') & (c['model'] != 'dummy')]
        for _, r in c.iterrows():
            row = {'white': white, 'target': r['target'], 'model': r['model'], 'model_name': r['model_name'],
                   'cv_macro_f1': r['macro_f1'], 'cv_accuracy': r['accuracy'], 'cv_balanced_accuracy': r['balanced_accuracy']}
            d = rp[(rp.white == white) & (rp.target == r['target']) & (rp.model == r['model'])]
            if len(d):
                row.update({'repro_n': len(d), 'repro_correct_original': int(d['correct_original'].sum()),
                            'repro_correct_remeasured': int(d['correct_remeasured'].sum()),
                            'repro_prediction_changed': int(d['prediction_changed'].sum()),
                            'repro_mean_p_true_original': d['p_true_original'].mean(), 'repro_mean_p_true_remeasured': d['p_true_remeasured'].mean()})
            g = gs[(gs.white == white) & (gs.target == r['target']) & (gs.model == r['model'])].set_index('scope')
            if len(g):
                row.update({'garment_definitive_correct': int(g.loc['definitive_user_provided', 'garments_correct']),
                            'garment_definitive_n': int(g.loc['definitive_user_provided', 'n_garments']),
                            'garment_provisional_correct_of_14': int(g.loc['provisional_all_garments', 'garments_correct']),
                            'garment_provisional_piece_accuracy': g.loc['provisional_all_garments', 'piece_accuracy'],
                            'garment_provisional_balanced_accuracy': g.loc['provisional_all_garments', 'garment_balanced_accuracy']})
            rows.append(row)
    t = pd.DataFrame(rows)
    t['model'] = pd.Categorical(t['model'], order, ordered=True)
    t = t.sort_values(['target', 'white', 'model'], key=lambda s: s.map({'major3': 0, 'minor5': 1, 'per_batch': 0, 'common': 1}) if s.name in ('target', 'white') else s)
    t.to_csv(OUT / 'white_and_new_calibration.csv', index=False, encoding='utf-8-sig')

    agg = (t.groupby(['target', 'white'], sort=False, observed=True)
           .agg(n_models=('model', 'size'), cv_accuracy_median=('cv_accuracy', 'median'), cv_macro_f1_median=('cv_macro_f1', 'median'),
                repro_original_mean_correct_of_10=('repro_correct_original', 'mean'), repro_remeasured_mean_correct_of_10=('repro_correct_remeasured', 'mean'),
                repro_changed_mean_of_10=('repro_prediction_changed', 'mean'),
                garment_definitive_mean_correct_of_4=('garment_definitive_correct', 'mean'),
                garment_provisional_mean_correct_of_14=('garment_provisional_correct_of_14', 'mean')).reset_index())
    agg.to_csv(OUT / 'white_and_new_calibration_by_setting.csv', index=False, encoding='utf-8-sig')

    # 그림: 조건별 정확도(모델 15종의 분포). 세로축 하나(정확도), 색은 White 기준.
    plotting.setup()
    fig, axes = plotting.new_figure(10.5, 4.2, ncols=2, sharey=True)
    cond = [('cv_accuracy', '교차검증\n(원단 1,678개)', 1.0), ('_ro', '재측정 원단의\n기존 측정 (10개)', 10.0), ('_rr', '같은 원단의\n재측정 (10개)', 10.0),
            ('_gp', '의류 14벌\n(라벨 잠정)', 14.0)]
    t = t.assign(_ro=t['repro_correct_original'], _rr=t['repro_correct_remeasured'], _gp=t['garment_provisional_correct_of_14'])
    rng = np.random.default_rng(0)
    for ax, target in zip(axes, ('major3', 'minor5')):
        chance = 1 / (3 if target == 'major3' else 5)
        for k, white in enumerate(('per_batch', 'common')):
            d = t[(t.target == target) & (t.white == white)]
            for j, (col, _, denom) in enumerate(cond):
                v = d[col].to_numpy(dtype=float) / denom
                v = v[np.isfinite(v)]
                xs = j + (k - 0.5) * 0.34 + rng.uniform(-0.09, 0.09, len(v))
                ax.scatter(xs, v, s=16, color=plotting.SERIES[k], alpha=0.75, lw=0, label=WHITE_KO[white] + ' 모델' if j == 0 else None, zorder=3)
                if len(v):
                    ax.plot([j + (k - 0.5) * 0.34 - 0.13, j + (k - 0.5) * 0.34 + 0.13], [np.median(v)] * 2, color=plotting.INK, lw=1.6, zorder=4)
                    ax.text(j + (k - 0.5) * 0.34, np.median(v) + 0.035, f'{np.median(v):.2f}', ha='center', fontsize=7, color=plotting.INK2, zorder=5)
        ax.axhline(chance, color=plotting.AXIS, lw=1, ls='--')
        ax.text(-0.48, chance + 0.012, '균등 추측', fontsize=7, color=plotting.INK2, ha='left')
        ax.set_xticks(range(len(cond)), [c[1] for c in cond], fontsize=7.5)
        ax.set_ylim(0, 1.08)
        ax.set_title('대분류 3종' if target == 'major3' else '소분류 5종', fontsize=10)
    axes[0].set_ylabel('정확도')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.08), ncol=2, frameon=False, fontsize=9)
    plotting.caption(fig, '점 하나가 모델 하나(15종), 가로 막대와 숫자는 중앙값. 재측정 원단은 그 MASTER가 학습에 없던 Outer Fold 모델로 평가했다(같은 모델, 같은 실물, 측정만 다름).\n'
                          '재측정과 의류는 새 Calibration(5차 배치)에서 잰 것이다. 의류 14벌 중 10벌의 라벨은 가정값이라 그 정확도는 잠정이다. 표본이 10개·14벌로 작다.')
    plotting.save(fig, OUT / 'fig_white_and_new_calibration.png')

    pd.set_option('display.width', 250)
    print(agg.round(3).to_string(index=False))
    show = ['target', 'white', 'model', 'cv_macro_f1', 'cv_accuracy', 'repro_correct_original', 'repro_correct_remeasured', 'repro_prediction_changed',
            'garment_definitive_correct', 'garment_provisional_correct_of_14']
    print(t[show].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
