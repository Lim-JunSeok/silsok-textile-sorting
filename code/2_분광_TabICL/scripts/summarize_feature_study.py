"""E-020~E-022 결과 정리: 표, 그림, 견고한 후보 파이프라인 선택. 입력은 reports/feature_study_v1/cache 의 조합별 기록이다.

후보 선택 규칙(D-056, 격자 결과를 모으기 전에 이 파일에 고정)
  대상   E-020 격자(전체 18채널)의 (표현 × 모델) 조합. 주 목표인 대분류 3종 기준.
  자격   대분류 Outer 5-Fold Macro F1 이 격자 최고값 − 0.10 이상.
  기준   자격을 갖춘 조합 안에서 여섯 지표의 순위(1 = 가장 좋음)를 평균한다.
         C1 대분류 CV Macro F1 (높을수록)                       — 원단
         C2 3차 배치 나일론을 빼고 학습했을 때 나일론으로 부른 비율, 소분류 (높을수록) — 원단
         C3 칩 이득 섭동(sd 5%) 뒤 정확도 유지율, 대분류 (높을수록)   — 원단
         C4 다른 배치 White를 넣었을 때 예측이 바뀐 비율, 대분류 (낮을수록) — 원단
         C5 원단만으로 학습해 추가 학습용 의류 6벌에 준 정답 확률 평균, 대분류 (높을수록)
         C6 원단 + 5벌로 학습해 남은 1벌에 준 정답 확률 평균(LOGO-6), 대분류 (높을수록)
  선택   후보 1 = 평균 순위가 가장 좋은 조합(동률이면 C1이 높은 쪽).
         후보 2 = 후보 1이 TabICL이면 CPU 모델(로지스틱·LDA·LightGBM) 가운데, 아니면 TabICL 가운데 평균 순위가 가장 좋은 조합.
  쓰지 않는 것  재현성 원단 10개의 결과, 시험용 의류 8벌(읽지도 않는다).
  주의   C1은 외부 Fold 점수다. 이 규칙으로 고른 조합의 CV 점수는 선택에 쓰였으므로 낙관적으로 치우친다.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from silsok import config, plotting
from silsok import features as ft
from silsok.experiment import Data, git_commit

OUT = config.REPORTS_DIR / 'feature_study_v1'
CACHE = OUT / 'cache'
MODELS = ('logreg', 'lda', 'lightgbm', 'tabicl')
MODEL_NAME = {'logreg': '로지스틱 회귀', 'lda': 'LDA', 'lightgbm': 'LightGBM', 'tabicl': 'TabICL'}
BASE_KO = {'refl_batch': '배치별 White 반사율', 'refl_common': '공통 White 반사율', 'raw_dark': 'Dark 보정 Raw', 'raw': 'Raw', 'cal': 'Calibrated'}
ELIGIBLE_MARGIN = 0.10


def load() -> tuple[pd.DataFrame, dict, list]:
    rows, preds, failed = [], {}, []
    for p in sorted(CACHE.glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        if 'error' in r:
            failed.append({k: r[k] for k in ('feature', 'model', 'target', 'error')})
            continue
        spec = ft.parse_name(r['feature'])
        rep = pd.DataFrame(r['repro'])
        rows.append({
            'feature': r['feature'], 'base': spec.base, 'transform': spec.transform, 'subset': spec.subset, 'model': r['model'], 'target': r['target'],
            'n_features': r['n_features'], 'macro_f1': r['cv']['macro_f1'], 'macro_f1_fold_mean': r['cv']['macro_f1_fold_mean'],
            'macro_f1_fold_sd': r['cv']['macro_f1_fold_sd'], 'accuracy': r['cv']['accuracy'], 'balanced_accuracy': r['cv']['balanced_accuracy'],
            'master_weighted_macro_f1': r['cv']['master_weighted_macro_f1'], 'masters_below_50pct': r['cv']['masters_below_50pct'],
            **{f'recall_{c}': v for c, v in r['cv']['recall'].items()},
            'white_swap_changed': r['white_swap']['changed_rate_mean'], 'white_swap_accuracy_after': r['white_swap']['accuracy_after_mean'],
            'chip_stress_changed': r['chip_stress']['changed_rate'], 'chip_stress_accuracy_after': r['chip_stress']['accuracy_after'],
            'chip_stress_accuracy_retained': r['chip_stress']['accuracy_retained'],
            'nylon_holdout_b2_called_true': r['nylon_holdout']['2']['called_true_class'],
            'nylon_holdout_b3_called_true': r['nylon_holdout']['3']['called_true_class'],
            'repro_n': len(rep), 'repro_correct_original': int((rep['pred_original'] == rep['y_true']).sum()),
            'repro_correct_remeasured': int((rep['pred_remeasured'] == rep['y_true']).sum()),
            'repro_prediction_changed': int((rep['pred_original'] != rep['pred_remeasured']).sum()),
            'adapt_fabric_only_correct': r['adapt']['fabric_only']['garments_correct'], 'adapt_fabric_only_p_true': r['adapt']['fabric_only']['mean_p_true'],
            'adapt_fabric_only_piece_acc': r['adapt']['fabric_only']['piece_accuracy'],
            'adapt_logo6_correct': r['adapt']['fabric_plus_adapt_logo6']['garments_correct'],
            'adapt_logo6_p_true': r['adapt']['fabric_plus_adapt_logo6']['mean_p_true'],
            'adapt_logo6_piece_acc': r['adapt']['fabric_plus_adapt_logo6']['piece_accuracy'], 'seconds': r['seconds']})
        preds[(r['feature'], r['model'], r['target'])] = np.array(r['pred'])
    return pd.DataFrame(rows), preds, failed


def color_dependence(df: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """같은 MASTER 안의 색 변화에 예측이 얼마나 일관된가, 밝기 구간별 정확도는 어떤가(사후 분석. 밝기는 입력이 아니다)."""
    rows = []
    for target in ('major3', 'minor5'):
        data = Data(target)
        bright = data.X['refl'][:, :12].mean(axis=1)                       # 가시광 12채널 평균 반사율(배치별 White)
        tercile = np.digitize(bright, np.quantile(bright, [1 / 3, 2 / 3]))
        groups = data.groups
        for (feature, model, t), p in preds.items():
            if t != target:
                continue
            ok = p == data.y
            modal, within_corr = [], []
            for g in np.unique(groups):
                m = groups == g
                modal.append(np.bincount(p[m]).max() / m.sum())
                if 0 < ok[m].mean() < 1 and m.sum() >= 8:
                    within_corr.append(np.corrcoef(bright[m], ok[m])[0, 1])
            rows.append({'feature': feature, 'model': model, 'target': target, 'mean_modal_share_within_master': float(np.mean(modal)),
                         'masters_fully_consistent': int(sum(v == 1.0 for v in modal)), 'n_masters': len(modal),
                         'accuracy_dark_third': float(ok[tercile == 0].mean()), 'accuracy_mid_third': float(ok[tercile == 1].mean()),
                         'accuracy_bright_third': float(ok[tercile == 2].mean()),
                         'median_within_master_corr_brightness_correct': float(np.median(within_corr)) if within_corr else np.nan,
                         'n_masters_in_corr': len(within_corr)})
    return pd.DataFrame(rows)


def select_candidates(grid: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    a = grid[(grid['target'] == 'major3') & (grid['subset'] == 'all18')].set_index(['feature', 'model'])
    b = grid[(grid['target'] == 'minor5') & (grid['subset'] == 'all18')].set_index(['feature', 'model'])
    t = pd.DataFrame({'base': a['base'], 'transform': a['transform'], 'n_features': a['n_features'],
                      'C1_cv_macro_f1_major3': a['macro_f1'], 'C2_nylon_b3_called_nylon_minor5': b['nylon_holdout_b3_called_true'],
                      'C3_chip_stress_accuracy_retained': a['chip_stress_accuracy_retained'], 'C4_white_swap_changed': a['white_swap_changed'],
                      'C5_adapt_fabric_only_p_true': a['adapt_fabric_only_p_true'], 'C6_adapt_logo6_p_true': a['adapt_logo6_p_true'],
                      'cv_macro_f1_minor5': b['macro_f1'], 'adapt_fabric_only_correct_of6': a['adapt_fabric_only_correct'],
                      'adapt_logo6_correct_of6': a['adapt_logo6_correct']}).dropna(subset=['C1_cv_macro_f1_major3', 'C2_nylon_b3_called_nylon_minor5'])
    t['eligible'] = t['C1_cv_macro_f1_major3'] >= t['C1_cv_macro_f1_major3'].max() - ELIGIBLE_MARGIN
    e = t[t['eligible']]
    crit = {'C1_cv_macro_f1_major3': False, 'C2_nylon_b3_called_nylon_minor5': False, 'C3_chip_stress_accuracy_retained': False,
            'C4_white_swap_changed': True, 'C5_adapt_fabric_only_p_true': False, 'C6_adapt_logo6_p_true': False}
    ranks = pd.DataFrame({'rank_' + c.split('_')[0]: e[c].rank(ascending=asc, method='average') for c, asc in crit.items()})
    t = t.join(ranks)
    t['mean_rank'] = ranks.mean(axis=1)
    t = t.reset_index().sort_values(['eligible', 'mean_rank', 'C1_cv_macro_f1_major3'], ascending=[False, True, False]).reset_index(drop=True)
    first = t.iloc[0]
    rest = t[t['eligible'] & (t['model'].isin(['logreg', 'lda', 'lightgbm']) if first['model'] == 'tabicl' else t['model'].eq('tabicl'))]
    chosen = [first.to_dict()] + ([rest.iloc[0].to_dict()] if len(rest) else [])
    t['selected'] = ''
    for i, c in enumerate(chosen, 1):
        t.loc[(t['feature'] == c['feature']) & (t['model'] == c['model']), 'selected'] = f'candidate_{i}'
    return t, chosen


def write_candidates_toml(chosen: list[dict], ranking: pd.DataFrame, n_pool: int, n_eligible: int) -> None:
    hp = {'logreg': 'StandardScaler -> LogisticRegression(C=1.0, max_iter=3000)',
          'lda': "StandardScaler -> LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')",
          'lightgbm': 'LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=31, subsample_freq=1, random_state=0), CPU 1 thread',
          'tabicl': 'TabICLClassifier 기본값(공개 가중치 BSD-3, random_state=0), GPU 또는 CPU'}
    L = ['# E-022 견고한 후보 파이프라인 (2026-12-11 작성). 시험용 의류 8벌(G3,G4,G5,G7,G8,G10,G12,G14)의 어떤 결과도 보기 전에 고정했다.',
         '# 이 파일은 결과를 본 뒤 바꾸지 않는다. 바꿔야 하면 새 파일과 새 Experiment ID로 한다.',
         '# 선택 규칙과 근거: scripts/summarize_feature_study.py 머리말(D-056), reports/feature_study_v1/candidate_ranking.csv',
         '', 'experiment_id = "E-022"', f'selection_pool = "E-020 격자(전체 18채널) {n_pool}개 조합 중 자격 {n_eligible}개"',
         'selection_data = "기존 원단 1,678개(Outer 5-Fold 예측, 나일론 배치 제외, 섭동 시험) + 추가 학습용 의류 6벌(G1,G2,G6,G9,G11,G13)"',
         'not_used_for_selection = "재현성 원단 10개의 결과, 시험용 의류 8벌(읽지 않음)"',
         'selection_rule = "자격(대분류 CV Macro F1 >= 최고 - 0.10) 안에서 C1~C6 순위 평균이 가장 좋은 조합. 후보 2는 다른 계열(CPU 모델 대 TabICL)에서 같은 규칙"',
         'caveat = "C1은 외부 Fold 점수라 고른 조합의 CV 점수는 낙관적으로 치우친다. 추가 학습용 6벌은 모두 흰색·5차 배치 하나다."',
         '',
         '# 사용법 (silsok.robust_pipeline):',
         '#   from silsok import features as ft, robust_pipeline as rp',
         '#   from silsok.experiment import Data',
         '#   cand = rp.load_candidates()[i]',
         "#   data = Data(target)                                   # white='per_batch', region='all18' 그대로 (공통 White 변환은 features가 한다)",
         '#   src_fabric = ft.source_from_data(data)',
         '#   src_new = ft.source_from_frame(frame)                  # v2 의류·재측정 행. calibration_batch_no로 그 배치 White를 붙인다',
         '#   pipe = rp.RobustPipeline(cand, device).fit(src_fabric, data.y)',
         '#   proba = pipe.predict_proba(src_new, len(data.classes)) # 열 순서 = data.classes',
         '#   의류를 학습에 더할 때: rp.RobustPipeline(cand).fit(ft.concat_sources(src_fabric, src_adapt), np.concatenate([data.y, y_adapt]))',
         '#   Outer Fold 모델: src_fabric.take(train_rows), data.y[train_rows] 로 적합',
         '']
    for i, c in enumerate(chosen, 1):
        spec = ft.parse_name(c['feature'])
        white = {'refl_batch': 'per_batch', 'refl_common': 'common(1~4차 평균 White)', 'raw_dark': 'none(White 미사용)', 'raw': 'none(White 미사용)'}[spec.base]
        info = ft.TRANSFORM_INFO[spec.transform]
        L += ['[[candidates]]', f'name = "candidate_{i}"', f'feature = "{c["feature"]}"', f'base = "{spec.base}"', f'white = "{white}"',
              f'transform = "{spec.transform}"', f'subset = "{spec.subset}"', f'model = "{c["model"]}"', f'hyperparameters = "{hp[c["model"]]}"',
              f'n_features = {int(c["n_features"])}', f'transform_meaning = "{info["meaning"]}"', f'invariant_to = "{info["invariant_to"]}"',
              f'mean_rank = {c["mean_rank"]:.2f}',
              f'cv_macro_f1_major3 = {c["C1_cv_macro_f1_major3"]:.4f}', f'cv_macro_f1_minor5 = {c["cv_macro_f1_minor5"]:.4f}',
              f'nylon_batch3_holdout_called_nylon_minor5 = {c["C2_nylon_b3_called_nylon_minor5"]:.4f}',
              f'chip_stress_accuracy_retained = {c["C3_chip_stress_accuracy_retained"]:.4f}', f'white_swap_prediction_changed = {c["C4_white_swap_changed"]:.4f}',
              f'adapt_fabric_only_mean_p_true = {c["C5_adapt_fabric_only_p_true"]:.4f}', f'adapt_fabric_only_garments_correct_of_6 = {int(c["adapt_fabric_only_correct_of6"])}',
              f'adapt_logo6_mean_p_true = {c["C6_adapt_logo6_p_true"]:.4f}', f'adapt_logo6_garments_correct_of_6 = {int(c["adapt_logo6_correct_of6"])}', '']
    path = config.CONFIG_DIR / 'robust_pipeline_candidates.toml'
    if path.exists():
        raise SystemExit(f'{path} 가 이미 있다. 고정된 후보는 덮어쓰지 않는다.')
    path.write_text('\n'.join(L), encoding='utf-8')
    print(f'[고정] {path}', flush=True)


def _md(df: pd.DataFrame, digits: int = 3) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return '–' if not np.isfinite(v) else f'{v:.{digits}f}'
        return str(v)
    head = '| ' + ' | '.join(map(str, df.columns)) + ' |\n|' + '|'.join(['---'] + ['---:'] * (len(df.columns) - 1)) + '|\n'
    return head + '\n'.join('| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False)) + '\n'


def write_tables(df: pd.DataFrame, grid: pd.DataFrame) -> None:
    """문서에 옮길 표를 Markdown으로 써 둔다(reports/feature_study_v1/tables.md)."""
    parts = []
    for target in ('major3', 'minor5'):
        for metric, title in (('macro_f1', 'Outer 5-Fold Macro F1'), ('white_swap_changed', '다른 배치 White에 의한 예측 변화율'),
                              ('chip_stress_changed', '칩 이득 섭동(sd 5%)에 의한 예측 변화율'),
                              ('nylon_holdout_b3_called_true', '3차 배치 나일론 제외 학습 시 정답 클래스로 부른 비율'),
                              ('nylon_holdout_b2_called_true', '2차 배치 나일론 제외 학습 시 정답 클래스로 부른 비율')):
            d = grid[grid['target'] == target]
            t = d.pivot_table(index=['base', 'transform'], columns='model', values=metric, sort=False).reindex(columns=list(MODELS)).reset_index()
            parts.append(f'### {target} · {title}\n\n' + _md(t))
        d = grid[grid['target'] == target].copy()
        d['repro'] = d['repro_correct_original'].astype(str) + '→' + d['repro_correct_remeasured'].astype(str) + ' (바뀜 ' + d['repro_prediction_changed'].astype(str) + ')'
        t = d.pivot_table(index=['base', 'transform'], columns='model', values='repro', aggfunc='first', sort=False).reindex(columns=list(MODELS)).reset_index()
        parts.append(f'### {target} · 재현성 10개: 기존 측정 정답 수 → 재측정 정답 수 (예측이 바뀐 수) — 기술용\n\n' + _md(t))
        d['adapt'] = d['adapt_fabric_only_correct'].astype(str) + ' / ' + d['adapt_logo6_correct'].astype(str)
        t = d.pivot_table(index=['base', 'transform'], columns='model', values='adapt', aggfunc='first', sort=False).reindex(columns=list(MODELS)).reset_index()
        parts.append(f'### {target} · 추가 학습용 의류 6벌: 원단만 학습 시 맞힌 벌 수 / 한 벌씩 빼기(원단+5벌)에서 맞힌 벌 수\n\n' + _md(t))
        a = df[(df['target'] == target) & ((df['subset'] != 'all18') | df['transform'].eq('brightness') | (df['transform'].isin(['identity', 'l2']) & df['base'].isin(['refl_batch', 'refl_common'])))]
        t = a.pivot_table(index=['base', 'transform', 'subset'], columns='model', values='macro_f1', sort=False).reindex(columns=list(MODELS)).reset_index()
        parts.append(f'### {target} · 채널 부분집합별 Macro F1 (E-021)\n\n' + _md(t))
    (OUT / 'tables.md').write_text('\n'.join(parts), encoding='utf-8')


# ----------------------------------------------------------------------------- 그림

def fig_preprocessing(grid: pd.DataFrame) -> None:
    order = ['identity', 'log', 'absorbance', 'snv', 'msc', 'l1', 'l2', 'clr', 'diff', 'slope_norm', 'adj_logratio', 'pair_logratio',
             'region_slope', 'chip_norm', 'chip_norm_log', 'chip_ratio', 'chip_norm_log+chip_ratio']
    label = {'identity': '그대로', 'log': 'log', 'absorbance': '흡광도', 'snv': 'SNV', 'msc': 'MSC', 'l1': 'L1', 'l2': 'L2', 'clr': '로그 평균 제거(CLR)',
             'diff': '이웃 채널 차', 'slope_norm': '정규화 기울기', 'adj_logratio': '이웃 채널 로그비(17)', 'pair_logratio': '전체 쌍 로그비(153)',
             'region_slope': '구간 기울기(5)', 'chip_norm': '칩 정규화', 'chip_norm_log': '칩 정규화(log)', 'chip_ratio': '칩 간 수준비(3)',
             'chip_norm_log+chip_ratio': '칩 정규화(log)+칩 간 비'}
    d = grid[(grid['subset'] == 'all18') & grid['base'].isin(['refl_batch', 'refl_common'])]
    cols = [(b, m) for b in ('refl_batch', 'refl_common') for m in MODELS]
    fig, axes = plotting.new_figure(12.0, 6.6, ncols=2)
    for ax, target in zip(axes, ('major3', 'minor5')):
        M = np.full((len(order), len(cols)), np.nan)
        for i, t in enumerate(order):
            for j, (b, m) in enumerate(cols):
                v = d[(d['target'] == target) & (d['transform'] == t) & (d['base'] == b) & (d['model'] == m)]['macro_f1']
                if len(v):
                    M[i, j] = v.iloc[0]
        ax.imshow(M, cmap=plotting.SEQ, vmin=0.2, vmax=0.95, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f'{M[i, j]:.2f}'[1:], ha='center', va='center', fontsize=7.5, color='white' if M[i, j] > 0.68 else plotting.INK)
        ax.axvline(3.5, color='white', lw=3)
        ax.set_xticks(range(len(cols)), [MODEL_NAME[m] for _, m in cols], fontsize=7.5, rotation=30, ha='right')
        ax.set_yticks(range(len(order)), [label[t] for t in order] if target == 'major3' else [''] * len(order), fontsize=8)
        ax.grid(False)
        ax.set_title('대분류 3종' if target == 'major3' else '소분류 5종', fontsize=10.5, pad=22)
        ax.text(1.5, -0.9, '배치별 White 반사율', ha='center', fontsize=8.5, color=plotting.INK2)
        ax.text(5.5, -0.9, '공통 White 반사율', ha='center', fontsize=8.5, color=plotting.INK2)
    plotting.caption(fig, '칸의 숫자는 기존 Outer 5-Fold(MASTER 그룹) 전체 예측의 Macro F1. 모델은 고정 설정이고 선택·튜닝이 없다(기술용, 최댓값을 성능으로 읽지 않는다).\n'
                          '원단 1,678개·MASTER 52개. 소재와 Calibration 배치가 겹쳐 있어 배치별 White 쪽 점수에는 배치 지문이 섞여 있다(E-006, E-008). '
                          'Dark 보정 Raw는 공통 White 반사율의 채널별 상수배라 로그 영역 특징에서는 결과가 같다.')
    plotting.save_all(fig, OUT / 'fig_preprocessing_performance.png',
                      d[['target', 'base', 'transform', 'model', 'n_features', 'macro_f1', 'macro_f1_fold_mean', 'macro_f1_fold_sd', 'accuracy', 'balanced_accuracy']])


def fig_ablation(df: pd.DataFrame) -> None:
    subsets = ['all18', 'vis12', 'nir6', 'chip_AS72653', 'chip_AS72652', 'chip_AS72651', 'chips_AS72651+AS72652', 'chips_AS72651+AS72653', 'chips_AS72652+AS72653']
    lab = ['전체 18', 'VIS 12', 'NIR 6', '칩 53', '칩 52', '칩 51', '칩 51+52', '칩 51+53', '칩 52+53', '밝기만\n(VIS·NIR 평균)']
    d = df[df['transform'].isin(['identity', 'brightness'])]
    fig, axes = plotting.new_figure(12.0, 7.0, ncols=2, nrows=2, sharey=True)
    rows = []
    for i, target in enumerate(('major3', 'minor5')):
        for j, base in enumerate(('refl_batch', 'refl_common')):
            ax = axes[i, j]
            for k, m in enumerate(MODELS):
                v = []
                for s in subsets:
                    r = d[(d['target'] == target) & (d['base'] == base) & (d['model'] == m) & (d['subset'] == s) & (d['transform'] == 'identity')]['macro_f1']
                    v.append(r.iloc[0] if len(r) else np.nan)
                r = d[(d['target'] == target) & (d['base'] == base) & (d['model'] == m) & (d['subset'] == 'all18') & (d['transform'] == 'brightness')]['macro_f1']
                v.append(r.iloc[0] if len(r) else np.nan)
                ax.plot(np.arange(len(v)) + (k - 1.5) * 0.12, v, 'o', ms=6, color=plotting.SERIES[k], label=MODEL_NAME[m], mec='white', mew=0.8)
                rows += [{'target': target, 'base': base, 'model': m, 'subset': s, 'macro_f1': x} for s, x in zip(subsets + ['brightness_only'], v)]
            for x in (2.5, 5.5, 8.5):
                ax.axvline(x, color=plotting.AXIS, lw=0.8)
            ax.set_xticks(range(len(lab)), lab if i == 1 else [''] * len(lab), fontsize=7)
            ax.set_ylim(0.1, 1.0)
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'} · {BASE_KO[base]}", fontsize=10)
            if j == 0:
                ax.set_ylabel('Macro F1 (Outer 5-Fold)')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.05), ncol=4, frameon=False, fontsize=9)
    plotting.caption(fig, '입력 채널만 바꾸고 변환 없이(그대로) 고정 설정 모델을 Outer 5-Fold로 평가했다(선택 없음, 기술용). VIS/NIR 경계는 705 | 730 nm.\n'
                          '칩 51 = AS72651(610·680·730·760·810·860 nm), 칩 52 = AS72652(560·585·645·705·900·940 nm), 칩 53 = AS72653(410~535 nm)(칩별 채널 배정은 제조사 자료 기준의 일반 지식, D-042). '
                          '"밝기만"은 가시광 평균과 근적외 평균 두 값만 쓴 기준선이다.')
    plotting.save_all(fig, OUT / 'fig_channel_ablation.png', pd.DataFrame(rows))


def fig_robustness(grid: pd.DataFrame, ranking: pd.DataFrame) -> None:
    a = grid[(grid['subset'] == 'all18') & (grid['target'] == 'major3')].copy()
    b = grid[(grid['subset'] == 'all18') & (grid['target'] == 'minor5')].set_index(['feature', 'model'])['nylon_holdout_b3_called_true']
    a['nylon_b3_minor5'] = [b.get((f, m), np.nan) for f, m in zip(a['feature'], a['model'])]
    group = a['base'].map({'refl_batch': '배치별 White 반사율', 'refl_common': '공통 White 반사율', 'raw_dark': 'Dark 보정 Raw·Raw', 'raw': 'Dark 보정 Raw·Raw'})
    panels = [('white_swap_changed', '다른 배치 White를 넣으면\n예측이 바뀌는 비율 (낮을수록 좋음)'),
              ('chip_stress_changed', '칩 이득 섭동(sd 5%)에\n예측이 바뀌는 비율 (낮을수록 좋음)'),
              ('nylon_b3_minor5', '3차 배치 나일론을 빼고 학습했을 때\n나일론으로 부른 비율 (높을수록 좋음)'),
              ('adapt_logo6_p_true', '추가 학습용 의류 한 벌씩 빼기:\n정답 확률 평균 (높을수록 좋음)')]
    marker = {'logreg': 'o', 'lda': 's', 'lightgbm': '^', 'tabicl': 'D'}
    fig, axes = plotting.new_figure(12.0, 7.2, ncols=2, nrows=2)
    sel = ranking[ranking['selected'] != '']
    for ax, (col, title) in zip(axes.ravel(), panels):
        for gi, gname in enumerate(['배치별 White 반사율', '공통 White 반사율', 'Dark 보정 Raw·Raw']):
            for m, mk in marker.items():
                d = a[(group == gname) & (a['model'] == m)]
                ax.scatter(d['macro_f1'], d[col], s=26, marker=mk, color=plotting.SERIES[gi], alpha=0.75, edgecolor='white', linewidth=0.5)
        for _, s in sel.iterrows():
            r = a[(a['feature'] == s['feature']) & (a['model'] == s['model'])]
            if len(r):
                ax.scatter(r['macro_f1'], r[col], s=150, facecolor='none', edgecolor=plotting.INK, linewidth=1.4)
                ax.annotate(s['selected'].replace('candidate_', '후보 '), (r['macro_f1'].iloc[0], r[col].iloc[0]), textcoords='offset points', xytext=((8, 6) if s['selected'].endswith('1') else (8, -14)), fontsize=8)
        ax.set_xlabel('대분류 Macro F1 (Outer 5-Fold)')
        ax.set_title(title, fontsize=9.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', ls='', color=plotting.SERIES[i], label=n) for i, n in enumerate(['배치별 White 반사율', '공통 White 반사율', 'Dark 보정 Raw·Raw'])] \
        + [Line2D([], [], marker=mk, ls='', color=plotting.INK2, label=MODEL_NAME[m]) for m, mk in marker.items()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 1.05), ncol=7, frameon=False, fontsize=8.5)
    plotting.caption(fig, '점 하나는 (표현 × 모델) 조합 하나(전체 18채널, 대분류 기준). 가로축은 원단 Outer 5-Fold 점수이고 세로축은 견고성 지표다. 검은 원은 규칙(D-056)으로 고른 후보.\n'
                          '공통 White 반사율과 Dark 보정 Raw는 White 기준값을 쓰지 않으므로 왼쪽 위 그림에서 0이다(정의상). 칩 정규화 특징은 칩 이득에 불변이라 오른쪽 위에서 0이다(정의상).\n'
                          '아래 오른쪽은 의류 6벌(모두 흰색, 5차 배치)뿐이라 값의 차이를 크게 읽지 않는다. 시험용 의류 8벌과 재현성 원단은 이 그림에 없다.')
    plotting.save_all(fig, OUT / 'fig_robustness_vs_cv.png',
                      a[['feature', 'base', 'transform', 'model', 'macro_f1', 'white_swap_changed', 'chip_stress_changed', 'nylon_b3_minor5',
                         'adapt_fabric_only_p_true', 'adapt_logo6_p_true']])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', action='store_true', help='후보를 골라 configs/robust_pipeline_candidates.toml 로 고정한다(한 번만)')
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args()
    df, preds, failed = load()
    grid = df[df['subset'] == 'all18']
    grid = grid[~grid['transform'].eq('brightness')]
    abl = df[(df['subset'] != 'all18') | df['transform'].eq('brightness') | (df['transform'].isin(['identity', 'l2']) & df['base'].isin(['refl_batch', 'refl_common']))]
    df.to_csv(OUT / 'all_results.csv', index=False, encoding='utf-8-sig')
    grid.to_csv(OUT / 'grid_results.csv', index=False, encoding='utf-8-sig')
    abl.to_csv(OUT / 'ablation_results.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(failed).to_csv(OUT / 'failed.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([{'transform': k, **v} for k, v in ft.TRANSFORM_INFO.items()]).to_csv(OUT / 'transform_info.csv', index=False, encoding='utf-8-sig')
    color_dependence(df, preds).to_csv(OUT / 'color_dependence.csv', index=False, encoding='utf-8-sig')
    # Dark 보정 Raw 대 공통 White 반사율: 같은 변환·모델에서 Outer 예측이 얼마나 같은가
    eq = []
    for (f, m, t), p in preds.items():
        if f.startswith('raw_dark|') and (f.replace('raw_dark|', 'refl_common|'), m, t) in preds:
            eq.append({'transform': f.split('|')[1], 'model': m, 'target': t,
                       'prediction_agreement_raw_dark_vs_refl_common': float((p == preds[(f.replace('raw_dark|', 'refl_common|'), m, t)]).mean())})
    pd.DataFrame(eq).to_csv(OUT / 'raw_dark_vs_refl_common_agreement.csv', index=False, encoding='utf-8-sig')
    write_tables(df, grid)
    ranking, chosen = select_candidates(grid)
    path = config.CONFIG_DIR / 'robust_pipeline_candidates.toml'
    if a.select:
        ranking.to_csv(OUT / 'candidate_ranking.csv', index=False, encoding='utf-8-sig')
        write_candidates_toml(chosen, ranking, len(ranking), int(ranking['eligible'].sum()))
    elif path.exists() and (OUT / 'candidate_ranking.csv').exists():
        ranking = pd.read_csv(OUT / 'candidate_ranking.csv', keep_default_na=False, na_values=[''])
        ranking['selected'] = ranking['selected'].fillna('')
    (OUT / 'summary.json').write_text(json.dumps({
        'experiments': ['E-020', 'E-021', 'E-022'], 'n_records': len(df), 'n_failed': len(failed), 'n_grid': int(len(grid)), 'git_commit': git_commit(),
        'models': list(MODELS), 'descriptive_only': '고정 설정·선택 없음. 외부 Fold 점수를 그대로 보여 주는 기술용 결과',
        'test_garments_used': False, 'reproducibility_used_for_selection': False,
        'candidates_fixed': path.exists()}, ensure_ascii=False, indent=1), encoding='utf-8')
    if not a.no_figures:
        plotting.setup()
        fig_preprocessing(grid)
        if (abl['subset'] != 'all18').any():
            fig_ablation(df)
        fig_robustness(grid, ranking)
    pd.set_option('display.width', 250)
    print(f'records {len(df)} failed {len(failed)}')
    print(ranking.head(12)[['feature', 'model', 'C1_cv_macro_f1_major3', 'C2_nylon_b3_called_nylon_minor5', 'C3_chip_stress_accuracy_retained',
                            'C4_white_swap_changed', 'C5_adapt_fabric_only_p_true', 'C6_adapt_logo6_p_true', 'mean_rank', 'selected']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
