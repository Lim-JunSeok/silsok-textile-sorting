"""E-023 색상·밝기·코팅·두께·조직·혼용률에 따른 성능 층화(사후 분석). 산출물: reports/metadata_effects_v1/

새 모델을 학습하지 않는다. 이미 저장된 Nested CV의 외부 Fold 예측(OOF)을 메타데이터로 나눠 볼 뿐이다.
  배치별 White 모델: reports/nested_v1/<모델>__<목표>__all18__predictions.csv
  공통 White 모델  : reports/nested_v1_commonwhite/…

지켜야 할 해석 규칙
  - 메타데이터는 모델 입력으로 쓰지 않았고 여기서도 쓰지 않는다. 층화(사후 분석)에만 쓴다.
  - 두께·코팅·조직·혼용률은 원단 제품(MASTER) 단위 변수다. 독립 단위는 MASTER 52개이므로 검정·구간은 MASTER 단위로 한다.
  - 코팅 'X'는 "제품명에 코팅 표기가 없음"이지 비코팅이 확인된 것이 아니다(Excel `코팅 판정 근거`). 'O'도 표기(WR, CIRE 등)에 근거한 판정이다.
  - 코팅·두께는 소재·Calibration 배치와 겹친다. 차이를 그 요인의 효과로 단정하지 않는다.
  - GSM은 Excel에 열만 있고 52개 MASTER 모두 비어 있다. 분석하지 않았다.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from scipy.stats import spearmanr, wilcoxon

from silsok import config, plotting
from silsok.dataset import load_samples
from silsok.experiment import git_commit
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'metadata_effects_v1'
NESTED = {'per_batch': 'nested_v1', 'common': 'nested_v1_commonwhite'}
MODEL_KEYS = [k for k in MODELS if k != 'dummy']
TARGETS = ('major3', 'minor5')
W = list(config.WAVELENGTHS)
VIS = [f'refl_{w}' for w in config.VIS_WAVELENGTHS]
# 조직 표기의 철자 변형을 묶는다(분석자의 묶음이며 원본 값은 meta_weave에 그대로 있다).
WEAVE_GROUP = {'평직': '평직', '트윌': '능직(트윌)', '트월': '능직(트윌)', 'TWILL': '능직(트윌)', '고트윌': '능직(트윌)', '고트월': '능직(트윌)',
               '개버딘': '능직(트윌)', '데님': '능직(트윌)', '오트만': '오트만', 'AUTOMAN': '오트만', '옥스퍼드': '옥스퍼드', '미확인': '미확인'}
COATING_KO = {'X': '표기 없음(X)', 'O': '코팅 표기 있음(O)', '?': '판단 불가(?)'}
TERTILE = ['낮음', '중간', '높음']


def tertile(v: pd.Series, labels=TERTILE) -> pd.Series:
    return pd.qcut(v.rank(method='first'), 3, labels=labels).astype(str)


def sample_factors() -> pd.DataFrame:
    """시료 1,678개의 층화 변수. 분광에서 만든 밝기·채도는 배치별 White 반사율(refl_*)의 VIS 12채널로 계산한다."""
    s = load_samples('v1').reset_index(drop=True)
    vis = s[VIS].to_numpy(dtype=float)
    f = pd.DataFrame({'sample_id': s['sample_id'], 'group_id': s['group_id'], 'physical_id': s['physical_id'],
                      'product_name': s['product_name'], 'label_minor5': s['label_minor5'], 'label_major3': s['label_major3'],
                      'batch': s['calibration_batch_no'].astype(int)})
    f['vis_mean_refl'] = vis.mean(axis=1)
    f['nir_mean_refl'] = s[[f'refl_{w}' for w in config.NIR_WAVELENGTHS]].to_numpy(dtype=float).mean(axis=1)
    # 채도 대용: VIS 12채널 반사율의 변동계수(무채색이면 평평해서 작다). CIE 색좌표가 아니라 18채널 센서값으로 만든 근사 지표다.
    f['vis_cv'] = vis.std(axis=1, ddof=1) / vis.mean(axis=1)
    bands = {'청(410~485)': vis[:, :4].mean(axis=1), '녹(510~585)': vis[:, 4:8].mean(axis=1), '적(610~705)': vis[:, 8:].mean(axis=1)}
    dominant = np.array(list(bands))[np.vstack(list(bands.values())).argmax(axis=0)]
    f['brightness'] = tertile(f['vis_mean_refl'], ['어두움', '중간', '밝음'])
    f['photo_L'] = s['meta_photo_brightness_L'].astype(float)
    f['photo_brightness'] = tertile(f['photo_L'], ['어두움', '중간', '밝음'])
    f['chroma'] = tertile(f['vis_cv'], ['무채색에 가까움', '중간', '유채색'])
    f['color_family'] = np.where(f['chroma'] == '무채색에 가까움', '무채색에 가까움', dominant)
    f['coating'] = s['meta_coating'].map(COATING_KO)
    f['thickness_mm'] = s['meta_thickness_mm'].astype(float)
    per_master = f.groupby('group_id')['thickness_mm'].first()
    f['thickness'] = f['group_id'].map(tertile(per_master, ['얇음', '중간', '두꺼움']))
    f['purity'] = np.where(f['label_major3'] == 'blend', '혼방', '순수 소재')
    f['weave_raw'] = s['meta_weave']
    f['weave'] = s['meta_weave'].map(WEAVE_GROUP)
    f['cotton_pct'] = s['meta_cotton_pct'].astype(float)
    f['finish_label'] = s['meta_finish_label']
    f['batch_level'] = f['batch'].astype(str) + '차'
    assert f['weave'].notna().all() and f['coating'].notna().all()
    return f


def load_predictions(f: pd.DataFrame) -> pd.DataFrame:
    """(white, target, model) × 시료의 정오. 긴 표."""
    rows = []
    for white, d in NESTED.items():
        for target in TARGETS:
            for m in MODEL_KEYS:
                p = pd.read_csv(config.REPORTS_DIR / d / f'{m}__{target}__all18__predictions.csv', dtype={'sample_id': str, 'group_id': str})
                assert (p['sample_id'].to_numpy() == f['sample_id'].to_numpy()).all()
                assert (p['y_true'].to_numpy() == f[f'label_{target}'].to_numpy()).all()
                rows.append(pd.DataFrame({'white': white, 'target': target, 'model': m, 'row': np.arange(len(p)),
                                          'y_pred': p['y_pred'].to_numpy(), 'correct': (p['y_pred'] == p['y_true']).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


FACTORS = {'brightness': '밝기(VIS 평균 반사율 삼분위)', 'photo_brightness': '사진 밝기 L 삼분위', 'chroma': '채도 대용(VIS 변동계수 삼분위)',
           'color_family': '색 계열(근사)', 'coating': '코팅 표기', 'thickness': '두께(MASTER 삼분위)', 'purity': '순수/혼방',
           'weave': '조직', 'batch_level': 'Calibration 배치'}


def stratified(f: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """요인 수준별 정확도. accuracy = 시료 단위, master_mean_accuracy = MASTER별 정확도의 평균(MASTER 균등)."""
    out = []
    d = pred.merge(f.reset_index().rename(columns={'index': 'row'}), on='row')
    for factor in FACTORS:
        for by_class in (False, True):
            keys = ['white', 'target', 'model', factor] + (['label_minor5'] if by_class else [])
            g = d.groupby(keys, sort=False)
            a = g.agg(n_samples=('correct', 'size'), accuracy=('correct', 'mean'), n_masters=('group_id', 'nunique')).reset_index()
            mm = d.groupby(keys + ['group_id'], sort=False)['correct'].mean().groupby(keys, sort=False).mean().rename('master_mean_accuracy').reset_index()
            a = a.merge(mm, on=keys).rename(columns={factor: 'level'})
            a.insert(3, 'factor', factor)
            a['class'] = a.pop('label_minor5') if by_class else 'all'
            out.append(a)
    return pd.concat(out, ignore_index=True)


def master_table(f: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    d = pred.merge(f.reset_index().rename(columns={'index': 'row'})[['row', 'group_id']], on='row')
    pm = d.groupby(['white', 'target', 'model', 'group_id'], sort=False)['correct'].mean().reset_index()
    a = pm.groupby(['white', 'target', 'group_id'], sort=False)['correct'].agg(
        mean_accuracy='mean', min_accuracy='min', max_accuracy='max', models_below_50pct=lambda v: int((v < 0.5).sum())).reset_index()
    a['error_rate'] = 1 - a['mean_accuracy']
    meta = f.groupby('group_id').agg(product_name=('product_name', 'first'), label_minor5=('label_minor5', 'first'), batch=('batch', 'first'),
                                     n_samples=('sample_id', 'size'), coating=('coating', 'first'), thickness_mm=('thickness_mm', 'first'),
                                     weave=('weave_raw', 'first'), finish_label=('finish_label', 'first'), cotton_pct=('cotton_pct', 'first'),
                                     vis_mean_refl=('vis_mean_refl', 'mean'), photo_L=('photo_L', 'mean')).reset_index()
    return a.merge(meta, on='group_id'), pm


def master_statistics(mt: pd.DataFrame, f: pd.DataFrame, pred: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """MASTER를 단위로 한 통계. 표본이 작다(클래스당 5~16개). p값은 탐색용이며 다중 비교를 보정하지 않았다."""
    rng = np.random.default_rng(seed)
    rows = []
    for (white, target), d in mt.groupby(['white', 'target'], sort=False):
        base = {'white': white, 'target': target}
        # 두께와 MASTER 정확도(15종 평균)
        for cls in ['all'] + list(config.MINOR5_CLASSES) + ['nylon_batch3_only']:
            e = d if cls == 'all' else d[(d['label_minor5'] == 'nylon') & (d['batch'] == 3)] if cls == 'nylon_batch3_only' else d[d['label_minor5'] == cls]
            rho, p = spearmanr(e['thickness_mm'], e['mean_accuracy'])
            note = {'all': '클래스 전체는 소재·배치와 겹친다', 'nylon': '두꺼운 나일론 3개가 2차 배치다(두께와 배치가 겹침)',
                    'nylon_batch3_only': '3차 배치 나일론만(배치를 고정)'}.get(cls, '')
            rows.append({**base, 'test': 'thickness_vs_master_accuracy_spearman', 'subset': cls, 'n_masters': len(e),
                         'estimate': float(rho), 'p_value': float(p), 'note': note})
        # 코팅 표기 O 대 X: 둘 다 있는 소재 안에서 MASTER 평균 정확도 차이, 소재 안에서 MASTER 재배치
        e = d[d['coating'].isin([COATING_KO['O'], COATING_KO['X']])]
        both = [c for c, x in e.groupby('label_minor5') if x['coating'].nunique() == 2]
        e = e[e['label_minor5'].isin(both)]

        acc = e['mean_accuracy'].to_numpy()
        is_o = (e['coating'] == COATING_KO['O']).to_numpy()
        cls_idx = [np.flatnonzero((e['label_minor5'] == c).to_numpy()) for c in both]

        def stat(flag):
            return float(np.mean([acc[i][flag[i]].mean() - acc[i][~flag[i]].mean() for i in cls_idx]))
        obs = stat(is_o)
        null = []
        for _ in range(5000):                                  # 소재 안에서 MASTER의 코팅 표기를 재배치
            flag = is_o.copy()
            for i in cls_idx:
                flag[i] = rng.permutation(is_o[i])
            null.append(stat(flag))
        counts = e.groupby(['label_minor5', 'coating']).size().to_dict()
        rows.append({**base, 'test': 'coating_O_minus_X_master_accuracy_within_material', 'subset': '|'.join(both), 'n_masters': len(e),
                     'estimate': obs, 'p_value': float((np.abs(null) >= abs(obs) - 1e-12).mean()),
                     'note': 'MASTER 수 ' + ', '.join(f'{c}/{k[-2]}={n}' for (c, k), n in counts.items())})
    # 밝기·채도: 같은 MASTER 안에서 중앙값으로 나눈 두 절반의 정확도 차이(MASTER 간 차이를 지운 비교)
    d = pred.merge(f.reset_index().rename(columns={'index': 'row'})[['row', 'group_id', 'vis_mean_refl', 'vis_cv']], on='row')
    for var, name in (('vis_mean_refl', 'bright_half_minus_dark_half_within_master'), ('vis_cv', 'chromatic_half_minus_flat_half_within_master')):
        d['_hi'] = d[var] > d.groupby('group_id')[var].transform('median')
        pm = d.groupby(['white', 'target', 'group_id', '_hi'])['correct'].mean().unstack('_hi')
        for (white, target), x in pm.groupby(level=[0, 1]):
            diff = (x[True] - x[False]).dropna().to_numpy()
            boot = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
            try:
                p = float(wilcoxon(diff).pvalue)
            except ValueError:
                p = float('nan')
            rows.append({'white': white, 'target': target, 'test': name, 'subset': 'all', 'n_masters': len(diff), 'estimate': float(diff.mean()),
                         'ci_low': float(np.quantile(boot, 0.025)), 'ci_high': float(np.quantile(boot, 0.975)), 'p_value': p,
                         'note': f'양(+)인 MASTER {int((diff > 0).sum())}, 음(-) {int((diff < 0).sum())}, 0 {int((diff == 0).sum())}. 15종 평균 정확도'})
    return pd.DataFrame(rows)


def common_errors(f: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_models = len(MODEL_KEYS)
    wrong = pred.assign(wrong=~pred['correct']).groupby(['white', 'target', 'row'], sort=False)['wrong'].sum().rename('n_models_wrong').reset_index()
    mode = (pred[~pred['correct']].groupby(['white', 'target', 'row'])['y_pred'].agg(lambda v: v.value_counts().index[0]).rename('most_common_wrong_pred').reset_index())
    wrong = wrong.merge(mode, on=['white', 'target', 'row'], how='left')
    cols = ['sample_id', 'group_id', 'physical_id', 'product_name', 'label_minor5', 'batch', 'brightness', 'vis_mean_refl', 'photo_L', 'chroma',
            'color_family', 'coating', 'thickness_mm', 'weave_raw', 'cotton_pct']
    s = wrong.merge(f.reset_index().rename(columns={'index': 'row'})[['row'] + cols], on='row').drop(columns='row')
    s['majority_wrong'] = s['n_models_wrong'] >= (n_models // 2 + 1)
    s['nearly_all_wrong'] = s['n_models_wrong'] >= n_models - 3
    by_master = s.groupby(['white', 'target', 'group_id'], sort=False).agg(
        product_name=('product_name', 'first'), label_minor5=('label_minor5', 'first'), batch=('batch', 'first'), n_samples=('sample_id', 'size'),
        majority_wrong=('majority_wrong', 'sum'), nearly_all_wrong=('nearly_all_wrong', 'sum'),
        most_common_wrong_pred=('most_common_wrong_pred', lambda v: v.dropna().value_counts().index[0] if v.notna().any() else ''),
        coating=('coating', 'first'), thickness_mm=('thickness_mm', 'first'), weave=('weave_raw', 'first'), cotton_pct=('cotton_pct', 'first')).reset_index()
    by_master['share_majority_wrong'] = by_master['majority_wrong'] / by_master['n_samples']
    return s, by_master


def crosstabs(f: pd.DataFrame) -> pd.DataFrame:
    """요인끼리, 요인과 소재·배치가 어떻게 겹치는지. MASTER 수와 시료 수."""
    rows = []
    for a, b in (('coating', 'label_minor5'), ('coating', 'batch_level'), ('thickness', 'label_minor5'), ('weave', 'label_minor5'),
                 ('brightness', 'label_minor5'), ('chroma', 'label_minor5'), ('color_family', 'label_minor5'), ('thickness', 'coating'),
                 ('label_minor5', 'batch_level')):
        g = f.groupby([a, b]).agg(n_samples=('sample_id', 'size'), n_masters=('group_id', 'nunique')).reset_index()
        g.columns = ['level_a', 'level_b', 'n_samples', 'n_masters']
        g.insert(0, 'factor_b', b); g.insert(0, 'factor_a', a)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def figures(f, strat, mt, pm) -> None:
    plotting.setup()
    ko = plotting.CLASS_KO
    # 그림 1: 밝기 삼분위 × 소재별 정확도(15종 평균과 범위)
    levels = ['어두움', '중간', '밝음']
    d = strat[(strat['factor'] == 'brightness') & (strat['class'] != 'all') & (strat['target'] == 'minor5')]
    agg = d.groupby(['white', 'class', 'level'])['accuracy'].agg(['mean', 'min', 'max']).reset_index()
    n = d.groupby(['white', 'class', 'level'])[['n_samples', 'n_masters']].first().reset_index()
    agg = agg.merge(n, on=['white', 'class', 'level'])
    fig, axes = plotting.new_figure(10.0, 4.2, ncols=2, sharey=True)
    for ax, white in zip(axes, NESTED):
        for c in config.MINOR5_CLASSES:
            e = agg[(agg['white'] == white) & (agg['class'] == c)].set_index('level').reindex(levels)
            x = np.arange(3) + (list(config.MINOR5_CLASSES).index(c) - 2) * 0.07
            ax.vlines(x, e['min'], e['max'], color=plotting.CLASS_COLOR[c], lw=1.2, alpha=0.55)
            ax.plot(x, e['mean'], color=plotting.CLASS_COLOR[c], marker='o', ms=6, label=ko[c])
        ax.set_xticks(range(3), levels); ax.set_ylim(0, 1.02); ax.set_xlabel('밝기(VIS 평균 반사율의 전체 삼분위)')
        title = f"소분류 5종 · {'배치별 White' if white == 'per_batch' else '공통 White'} 모델"
        if white == 'per_batch':
            plotting.top_legend(ax, title, ncol=5); ax.set_ylabel('정확도(해당 소재의 재현율)')
        else:
            ax.set_title(title, pad=26)
    plotting.caption(fig, '점과 선은 모델 15종의 평균, 세로 막대는 15종의 최솟값~최댓값. Nested CV의 외부 Fold 예측을 밝기로 나눈 사후 분석이다(새 학습 없음).\n'
                          '밝기 구간마다 들어 있는 MASTER가 다르다. 같은 MASTER 안의 밝은 절반 대 어두운 절반 비교는 master_statistics.csv에 있다.')
    plotting.save_all(fig, OUT / 'fig_accuracy_by_brightness.png', agg)

    # 그림 2: MASTER 정확도 대 두께, 코팅 표기별 모양
    d = mt[mt['target'] == 'major3']
    fig, axes = plotting.new_figure(10.0, 4.4, ncols=2, sharey=True)
    marker = {COATING_KO['X']: 'o', COATING_KO['O']: 's', COATING_KO['?']: '^'}
    for ax, white in zip(axes, NESTED):
        e = d[d['white'] == white]
        for c in config.MINOR5_CLASSES:
            for coat, mk in marker.items():
                x = e[(e['label_minor5'] == c) & (e['coating'] == coat)]
                ax.scatter(x['thickness_mm'], x['mean_accuracy'], color=plotting.CLASS_COLOR[c], marker=mk, s=42, edgecolor='white', linewidth=1.0,
                           label=ko[c] if coat == COATING_KO['X'] else None, zorder=3)
        ax.set_xscale('log'); ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.8], ['0.05', '0.1', '0.2', '0.4', '0.8'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('대표 두께 (mm, 로그 눈금)'); ax.set_ylim(-0.03, 1.03)
        title = f"대분류 3종 · {'배치별 White' if white == 'per_batch' else '공통 White'} 모델"
        if white == 'per_batch':
            plotting.top_legend(ax, title, ncol=5); ax.set_ylabel('MASTER 정확도 (모델 15종 평균)')
        else:
            ax.set_title(title, pad=26)
    plotting.caption(fig, '점 하나가 원단 제품(MASTER) 하나, 52개. 모양: 동그라미 = 코팅 표기 없음(X), 네모 = 코팅 표기 있음(O), 세모 = 판단 불가(?).\n'
                          'X는 비코팅이 확인된 것이 아니라 제품명에 표기가 없다는 뜻이다. 두께·코팅은 소재·배치와 겹쳐 있어 이 그림만으로 원인을 가를 수 없다.')
    plotting.save_all(fig, OUT / 'fig_master_accuracy_by_thickness_coating.png',
                      d[['white', 'target', 'group_id', 'label_minor5', 'batch', 'coating', 'thickness_mm', 'mean_accuracy', 'min_accuracy', 'max_accuracy']])

    # 그림 3: MASTER × 모델 정확도
    order = mt[(mt['white'] == 'per_batch') & (mt['target'] == 'major3')].sort_values(['batch', 'label_minor5', 'group_id'])['group_id'].tolist()
    cls_of = f.groupby('group_id')['label_minor5'].first()
    fig, axes = plotting.new_figure(11.5, 9.0, ncols=2, sharey=True)
    data = []
    for ax, white in zip(axes, NESTED):
        e = pm[(pm['white'] == white) & (pm['target'] == 'major3')]
        M = e.pivot(index='group_id', columns='model', values='correct').loc[order, MODEL_KEYS]
        data.append(M.reset_index().assign(white=white))
        ax.imshow(M.to_numpy(), cmap=plotting.SEQ, vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(MODEL_KEYS)), [MODELS[m].name for m in MODEL_KEYS], rotation=60, ha='right', fontsize=7.5)
        ax.set_yticks(range(len(order)), [f'{g}' for g in order], fontsize=6.5)
        ax.tick_params(axis='y', pad=13)
        for i, g in enumerate(order):
            ax.plot([-0.9], [i], marker='s', ms=5, color=plotting.CLASS_COLOR[cls_of[g]], clip_on=False)
        ax.set_xlim(-0.5, len(MODEL_KEYS) - 0.5); ax.grid(False)
        ax.set_title(f"대분류 3종 · {'배치별 White' if white == 'per_batch' else '공통 White'}", fontsize=10)
    plotting.caption(fig, '칸 = 그 MASTER의 시료 중 맞힌 비율(진할수록 높음, 흰색 = 0). 행은 배치·소재 순. 왼쪽 네모의 색은 소재(파랑 면, 주황 폴리, 초록 나일론, 노랑 면·나일론, 분홍 면·폴리).\n'
                          '각 MASTER는 그 MASTER가 학습에 없던 외부 Fold 모델로 평가됐다.')
    plotting.save_all(fig, OUT / 'fig_master_by_model_accuracy.png', pd.concat(data, ignore_index=True))

    # 그림 4: 코팅 표기 × 소재의 MASTER 수
    ct = f.groupby(['label_minor5', 'coating'])['group_id'].nunique().unstack(fill_value=0).reindex(index=list(config.MINOR5_CLASSES), columns=list(COATING_KO.values()), fill_value=0)
    fig, ax = plotting.new_figure(6.4, 3.4)
    x = np.arange(len(ct)); bottom = np.zeros(len(ct))
    for i, col in enumerate(ct.columns):
        ax.bar(x, ct[col], bottom=bottom, color=plotting.SERIES[i], width=0.62, label=col, edgecolor='white', linewidth=1.5)
        for xi, (b, v) in enumerate(zip(bottom, ct[col])):
            if v:
                ax.text(xi, b + v / 2, str(int(v)), ha='center', va='center', fontsize=8.5, color='white', fontweight='bold')
        bottom += ct[col].to_numpy()
    ax.set_xticks(x, [ko[c] for c in ct.index]); ax.set_ylabel('MASTER 수'); ax.grid(axis='x', visible=False)
    plotting.top_legend(ax, '코팅 표기와 소재의 겹침 (MASTER 52개)', ncol=3)
    plotting.caption(fig, '면과 면·폴리에는 코팅 표기가 있는 제품이 없다. 코팅 여부에 따른 성능 차이는 소재·배치 차이와 분리되지 않는다.\n'
                          'X = 제품명에 코팅 표기 없음(비코팅 확인 아님), O = WR·CIRE 등 표기 있음, ? = 표기만으로 판단 불가.')
    plotting.save_all(fig, OUT / 'fig_coating_by_material.png', ct.reset_index())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = sample_factors()
    pred = load_predictions(f)
    strat = stratified(f, pred)
    strat.to_csv(OUT / 'stratified_accuracy_by_model.csv', index=False, encoding='utf-8-sig')
    agg = strat.groupby(['white', 'target', 'factor', 'level', 'class'], sort=False).agg(
        n_samples=('n_samples', 'first'), n_masters=('n_masters', 'first'), accuracy_mean=('accuracy', 'mean'), accuracy_min=('accuracy', 'min'),
        accuracy_max=('accuracy', 'max'), master_mean_accuracy=('master_mean_accuracy', 'mean')).reset_index()
    agg.insert(3, 'factor_ko', agg['factor'].map(FACTORS))
    agg.to_csv(OUT / 'stratified_accuracy.csv', index=False, encoding='utf-8-sig')
    mt, pm = master_table(f, pred)
    mt.sort_values(['white', 'target', 'error_rate'], ascending=[True, True, False]).to_csv(OUT / 'master_error_rates.csv', index=False, encoding='utf-8-sig')
    pm.rename(columns={'correct': 'accuracy'}).to_csv(OUT / 'master_accuracy_by_model.csv', index=False, encoding='utf-8-sig')
    stats = master_statistics(mt, f, pred)
    stats.to_csv(OUT / 'master_statistics.csv', index=False, encoding='utf-8-sig')
    s, bm = common_errors(f, pred)
    s[s['majority_wrong']].sort_values(['white', 'target', 'n_models_wrong'], ascending=[True, True, False]).to_csv(
        OUT / 'common_misclassified_samples.csv', index=False, encoding='utf-8-sig')
    bm.sort_values(['white', 'target', 'share_majority_wrong'], ascending=[True, True, False]).to_csv(
        OUT / 'common_misclassified_by_master.csv', index=False, encoding='utf-8-sig')
    ct = crosstabs(f)
    ct.to_csv(OUT / 'confound_crosstabs.csv', index=False, encoding='utf-8-sig')
    f.drop(columns=['batch_level']).to_csv(OUT / 'sample_factors.csv', index=False, encoding='utf-8-sig')

    # 혼용률: 혼방 MASTER의 면 함량과 MASTER 정확도(15종 평균)
    blend = mt[mt['label_minor5'].isin(['cotton_nylon', 'cotton_polyester'])]
    comp = []
    for (white, target), d in blend.groupby(['white', 'target'], sort=False):
        rho, p = spearmanr(d['cotton_pct'], d['mean_accuracy'])
        comp.append({'white': white, 'target': target, 'n_masters': len(d), 'spearman_cotton_pct_vs_accuracy': float(rho), 'p_value': float(p)})
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / 'blend_cotton_pct_vs_accuracy.csv', index=False, encoding='utf-8-sig')

    summary = {
        'experiment_id': 'E-023', 'git_commit': git_commit(), 'n_samples': int(len(f)), 'n_masters': int(f['group_id'].nunique()),
        'models': MODEL_KEYS, 'prediction_sources': {w: f'reports/{d}/<model>__<target>__all18__predictions.csv' for w, d in NESTED.items()},
        'new_training': False,
        'metadata_availability': {
            'coating': f['coating'].value_counts().to_dict(), 'coating_masters': f.groupby('coating')['group_id'].nunique().to_dict(),
            'coating_meaning': 'X = 제품명에 코팅 표기 없음(비코팅 확인 아님). O = WR/CIRE 등 표기 근거. ? = 표기만으로 판단 불가. 근거: 원본 Excel MASTER_ID 시트 `코팅 판정 근거`',
            'weave_unknown_samples': int((f['weave'] == '미확인').sum()), 'weave_unknown_masters': int(f[f['weave'] == '미확인']['group_id'].nunique()),
            'gsm': '원본 Excel에 `GSM (g/m²)` 열은 있으나 52개 MASTER 모두 비어 있다. 분석하지 않았다.',
            'thickness_mm_range': [float(f['thickness_mm'].min()), float(f['thickness_mm'].max())],
            'photo_L': '시료 사진에서 구한 밝기 L. 분광 VIS 평균 반사율과의 Spearman = '
                       f"{float(spearmanr(f['photo_L'], f['vis_mean_refl'])[0]):.3f}",
        },
        'majority_wrong_samples': {f'{k[0]}|{k[1]}': int(v) for k, v in s.groupby(['white', 'target'])['majority_wrong'].sum().items()},
        'nearly_all_wrong_samples': {f'{k[0]}|{k[1]}': int(v) for k, v in s.groupby(['white', 'target'])['nearly_all_wrong'].sum().items()},
        'limits': ['사후 층화이며 요인의 인과 효과가 아니다. 코팅·두께·조직은 소재·배치와 겹친다.',
                   'MASTER 단위 검정은 표본이 작고(클래스당 5~16개) 다중 비교를 보정하지 않았다. 탐색용이다.',
                   '색 계열·채도는 18채널 센서값으로 만든 근사 지표이며 CIE 색좌표가 아니다.'],
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    figures(f, strat, mt, pm)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    print(stats.round(3).to_string(index=False))
    print(comp.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
