"""발표·백서용 그림(PART K 22절). 저장된 결과 파일과 파생 데이터에서만 그린다. 새로 학습하지 않는다.

산출물: reports/figures_v2/  (그림마다 PNG 300dpi + PDF + `__data.csv`)
실행하지 못한 실험의 그림은 만들지 않는다(입력 파일이 없으면 건너뛰고 건너뛴 사실을 figure_index.csv에 적는다).
다른 스크립트가 만드는 그림(PCA, SHAP, Ablation, 전처리, Risk-Coverage 등)은 docs/FIGURE_INDEX.md에 경로로 연결한다.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from silsok import config, external, plotting
from silsok.dataset import load_samples
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'figures_v2'
R = config.REPORTS_DIR
W = list(config.WAVELENGTHS)
M5 = list(config.MINOR5_CLASSES)
KO, COL = plotting.CLASS_KO, plotting.CLASS_COLOR
INDEX: list[dict] = []


def done(name: str, title: str, sources: str, note: str = '') -> None:
    INDEX.append({'figure': f'reports/figures_v2/{name}.png', 'title': title, 'data_csv': f'reports/figures_v2/{name}__data.csv',
                  'source_files': sources, 'script': 'scripts/make_presentation_figures.py', 'status': 'ok', 'note': note})


def skipped(name: str, title: str, why: str) -> None:
    INDEX.append({'figure': name, 'title': title, 'data_csv': '', 'source_files': '', 'script': '', 'status': 'not_generated', 'note': why})


# ----------------------------------------------------------------------------------------- 데이터 수집
def fig_data_collection(s: pd.DataFrame, g: pd.DataFrame, rep: pd.DataFrame) -> None:
    by = s.groupby('label_minor5').agg(samples=('sample_id', 'size'), masters=('group_id', 'nunique')).loc[M5].reset_index()
    by['label_major3'] = by['label_minor5'].map(config.MAJOR3_FROM_MINOR5)
    fig, axes = plotting.new_figure(10.5, 3.6, ncols=3)
    for ax, col, title in ((axes[0], 'samples', '소분류별 시료 수 (COLOR_ID)'), (axes[1], 'masters', '소분류별 원단 제품 수 (MASTER_ID)')):
        bars = ax.bar([KO[c] for c in by['label_minor5']], by[col], color=[COL[c] for c in by['label_minor5']], width=0.7)
        for b, v in zip(bars, by[col]):
            ax.text(b.get_x() + b.get_width() / 2, v, f'{v:,}', ha='center', va='bottom', fontsize=8.5)
        ax.set_title(title, fontsize=10); ax.tick_params(axis='x', labelsize=8)
        ax.set_ylim(0, by[col].max() * 1.15)
    mj = s.groupby('label_major3').agg(samples=('sample_id', 'size'), masters=('group_id', 'nunique')).loc[list(config.MAJOR3_CLASSES)].reset_index()
    bars = axes[2].bar([KO[c] for c in mj['label_major3']], mj['samples'], color=[COL[c] for c in mj['label_major3']], width=0.6)
    for b, v, m in zip(bars, mj['samples'], mj['masters']):
        axes[2].text(b.get_x() + b.get_width() / 2, v, f'{v:,}\n(MASTER {m})', ha='center', va='bottom', fontsize=8)
    axes[2].set_title('대분류별 시료 수', fontsize=10); axes[2].set_ylim(0, mj['samples'].max() * 1.22)
    plotting.caption(fig, '기존 원단 1,678개 / 52 MASTER (데이터 버전 v1). 정답은 팀의 분류 표기이며 독립 시험으로 확인한 조성은 아니다. 색은 소분류·대분류가 서로 다른 팔레트다.')
    plotting.save_all(fig, OUT / 'F01_class_distribution.png', pd.concat([by.assign(level='minor5'), mj.assign(level='major3')], ignore_index=True))
    done('F01_class_distribution', '원단 종류별 데이터 개수, 대분류·소분류 분포', 'data/derived/v1/samples.parquet')

    pm = s.groupby('group_id').agg(n=('sample_id', 'size'), cls=('label_minor5', 'first'), batch=('calibration_batch_no', 'first')).reset_index()
    pm['o'] = pm['cls'].map(M5.index)
    pm = pm.sort_values(['o', 'n'], ascending=[True, False]).reset_index(drop=True)
    fig, ax = plotting.new_figure(11.0, 3.8)
    ax.bar(range(len(pm)), pm['n'], color=[COL[c] for c in pm['cls']], width=0.8)
    ax.set_xticks(range(len(pm)), pm['group_id'], rotation=90, fontsize=6)
    ax.set_ylabel('시료 수 (COLOR_ID)')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL[c], label=f'{KO[c]} ({(pm.cls == c).sum()} MASTER)') for c in M5], loc='lower left', bbox_to_anchor=(0, 1.0), ncol=5, borderaxespad=0.2)
    ax.set_title('MASTER_ID별 측정 수량', pad=26)
    plotting.caption(fig, f"MASTER 52개의 시료 수는 {pm['n'].min()}~{pm['n'].max()}개(중앙값 {int(pm['n'].median())})로 고르지 않다. 그래서 MASTER 균등 가중 지표를 함께 본다.")
    plotting.save_all(fig, OUT / 'F02_samples_per_master.png', pm.drop(columns='o'))
    done('F02_samples_per_master', 'MASTER_ID별 측정 수량', 'data/derived/v1/samples.parquet')

    # 코팅·두께 (MASTER 단위가 독립 단위)
    cm = s.groupby(['label_minor5', 'meta_coating']).agg(samples=('sample_id', 'size'), masters=('group_id', 'nunique')).reset_index()
    th = s.groupby('group_id').agg(thickness=('meta_thickness_mm', 'first'), cls=('label_minor5', 'first')).reset_index()
    fig, axes = plotting.new_figure(10.5, 3.8, ncols=2)
    ax = axes[0]
    bottom = np.zeros(len(M5))
    for k, (val, name) in enumerate((('X', "표기 'X'"), ('O', "표기 'O'"), ('?', "표기 '?'"))):
        v = np.array([cm[(cm.label_minor5 == c) & (cm.meta_coating == val)]['samples'].sum() for c in M5])
        ax.bar([KO[c] for c in M5], v, bottom=bottom, color=plotting.SERIES[[0, 1, 7][k]], label=name, width=0.7, edgecolor='white', linewidth=1.5)
        bottom += v
    ax.set_ylabel('시료 수'); ax.tick_params(axis='x', labelsize=8)
    plotting.top_legend(ax, '코팅 표기 분포 (소분류별)', ncol=3)
    ax = axes[1]
    rng = np.random.default_rng(0)
    for i, c in enumerate(M5):
        v = th[th.cls == c]['thickness'].to_numpy()
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=28, color=COL[c], edgecolor='white', linewidth=0.8, zorder=3)
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color=plotting.INK, lw=1.2, zorder=4)
    ax.set_xticks(range(len(M5)), [KO[c] for c in M5], fontsize=8); ax.set_ylabel('대표 두께 (mm)')
    ax.set_title('두께 분포 (점 = MASTER 1개, 선 = 중앙값)', fontsize=10)
    plotting.caption(fig, "코팅은 원본 Excel의 표기 그대로다. 'X'가 비코팅을 확인한 것인지 표기가 없는 것인지는 `METADATA_EFFECTS.md`를 본다. 면·면폴리는 전부 'X'라 코팅과 소재가 겹친다.\n"
                          '두께는 MASTER마다 값 하나다(독립 단위 52개).')
    plotting.save_all(fig, OUT / 'F03_coating_thickness.png', pd.concat([cm.assign(table='coating'), th.assign(table='thickness_by_master')], ignore_index=True))
    done('F03_coating_thickness', '코팅 여부 분포, 두께 분포', 'data/derived/v1/samples.parquet')

    # 배치 구성
    comp = s.groupby(['calibration_batch_no', 'label_minor5']).agg(samples=('sample_id', 'size'), masters=('group_id', 'nunique')).reset_index()
    g5 = g.groupby('label_minor5').agg(samples=('sample_id', 'size'), masters=('group_id', 'nunique')).reset_index().assign(calibration_batch_no=5, kind='garment')
    r5 = rep.groupby('label_minor5').agg(samples=('physical_id', 'size'), masters=('group_id', 'nunique')).reset_index().assign(calibration_batch_no=5, kind='remeasured_fabric')
    fig, axes = plotting.new_figure(10.5, 3.9, ncols=2)
    for ax, col, ylabel in ((axes[0], 'samples', '시료 수'), (axes[1], 'masters', 'MASTER(의류) 수')):
        xs = ['1차', '2차', '3차', '4차', '5차\n의류', '5차\n재측정']
        bottom = np.zeros(6)
        for c in M5:
            v = [comp[(comp.calibration_batch_no == b) & (comp.label_minor5 == c)][col].sum() for b in (1, 2, 3, 4)]
            v += [g5[g5.label_minor5 == c][col].sum(), r5[r5.label_minor5 == c][col].sum()]
            ax.bar(xs, v, bottom=bottom, color=COL[c], label=KO[c], width=0.7, edgecolor='white', linewidth=1.5)
            bottom += np.array(v)
        for x, t in zip(xs, bottom):
            ax.text(x, t, f'{int(t):,}', ha='center', va='bottom', fontsize=8)
        ax.set_ylabel(ylabel); ax.set_ylim(0, bottom.max() * 1.12)
    plotting.top_legend(axes[0], 'Calibration 배치별 데이터 구성', ncol=5)
    axes[1].set_title('같은 구성을 MASTER(의류) 수로', fontsize=10, pad=26)
    plotting.caption(fig, '1~4차는 기존 원단(학습 풀). 5차는 실제 의류 14벌(70조각)과 기존 원단 10개의 재측정이다. 모든 MASTER는 한 배치에만 있고, 두 배치에 걸친 소재는 나일론뿐이다.\n'
                          '배치 번호만 알아도 대분류를 100% 맞힐 수 있는 구조다(소재와 배치의 교란).')
    plotting.save_all(fig, OUT / 'F04_batch_composition.png', pd.concat([comp.assign(kind='fabric'), g5, r5], ignore_index=True))
    done('F04_batch_composition', 'Calibration Batch별 데이터 구성', 'data/derived/v1/samples.parquet; data/derived/v2/*.parquet')


# ----------------------------------------------------------------------------------------- 분광 특성
def fig_spectra(s: pd.DataFrame, g: pd.DataFrame, rep: pd.DataFrame) -> None:
    rc = [f'refl_{w}' for w in W]
    rows = []
    fig, axes = plotting.new_figure(12.0, 3.3, ncols=5, sharey=True)
    for ax, c in zip(axes, M5):
        X = s.loc[s.label_minor5 == c, rc].to_numpy()
        q = np.percentile(X, [10, 25, 50, 75, 90], axis=0)
        ax.fill_between(W, q[0], q[4], color=COL[c], alpha=0.15, lw=0)
        ax.fill_between(W, q[1], q[3], color=COL[c], alpha=0.30, lw=0)
        ax.plot(W, q[2], color=COL[c], marker='o', ms=3)
        ax.axvline(717.5, color=plotting.AXIS, lw=0.8, ls='--')
        ax.set_title(f'{KO[c]} (n={len(X)})', fontsize=9.5); ax.set_xlabel('파장 (nm)')
        rows += [{'class': c, 'wavelength': w, 'p10': q[0][i], 'p25': q[1][i], 'median': q[2][i], 'p75': q[3][i], 'p90': q[4][i]} for i, w in enumerate(W)]
    axes[0].set_ylabel('상대 반사율 (%)')
    plotting.caption(fig, '선 = 중앙값, 짙은 띠 = 25~75%, 옅은 띠 = 10~90%. 배치별 White로 나눈 상대 반사율. 점선은 VIS(410~705 nm) | NIR(730~940 nm) 경계.\n'
                          '소재 안의 변동(주로 색·밝기)이 소재 간 차이보다 크다. 18개 채널은 간격이 고르지 않은 이산 측정값이며 선은 보기 위한 연결이다.')
    plotting.save_all(fig, OUT / 'F05_spectra_by_material.png', pd.DataFrame(rows))
    done('F05_spectra_by_material', '소재별 평균 스펙트럼과 변동 범위', 'data/derived/v1/samples.parquet')

    # 대표 시료: 소재별로 밝기 10·50·90 백분위에 가장 가까운 시료
    vis = s[[f'refl_{w}' for w in config.VIS_WAVELENGTHS]].mean(axis=1)
    rows = []
    fig, axes = plotting.new_figure(12.0, 3.3, ncols=5, sharey=True)
    for ax, c in zip(axes, M5):
        idx = s.index[s.label_minor5 == c]
        for q, ls in ((90, '-'), (50, '--'), (10, ':')):
            i = (vis[idx] - np.percentile(vis[idx], q)).abs().idxmin()
            ax.plot(W, s.loc[i, rc].to_numpy(dtype=float), color=COL[c], ls=ls, marker='o', ms=2.5, label=f"{s.loc[i, 'physical_id']} (밝기 {q}%)")
            rows += [{'class': c, 'physical_id': s.loc[i, 'physical_id'], 'brightness_percentile': q, 'wavelength': w, 'refl': s.loc[i, f'refl_{w}']} for w in W]
        ax.legend(fontsize=6.5, loc='upper left'); ax.set_title(KO[c], fontsize=9.5); ax.set_xlabel('파장 (nm)')
    axes[0].set_ylabel('상대 반사율 (%)')
    plotting.caption(fig, '소재마다 VIS 평균 반사율의 90·50·10 백분위에 가장 가까운 시료 하나씩(수기번호). 같은 소재라도 색에 따라 VIS 모양이 크게 달라진다.')
    plotting.save_all(fig, OUT / 'F06_representative_spectra.png', pd.DataFrame(rows))
    done('F06_representative_spectra', '대표 시료 스펙트럼', 'data/derived/v1/samples.parquet')

    # Calibration 전후: Raw → 배치별 White 반사율 → 공통 White 반사율 (재현성 원단 4개의 기존 측정과 재측정)
    wmd = external.white_minus_dark_v2()
    common = wmd.loc[[1, 2, 3, 4]].mean(axis=0).to_numpy()
    ids = ['11-10', '39-2', '51-5', '43-4']
    orig = s.set_index('physical_id')
    rows = []
    fig, axes = plotting.new_figure(11.5, 6.6, nrows=3, ncols=4, sharex=True)
    for j, pid in enumerate(ids):
        r = rep[rep.physical_id == pid].iloc[0]
        o = orig.loc[pid]
        b_old = int(o['calibration_batch_no'])
        reps = {'Raw (카운트)': (o[[f'raw_{w}' for w in W]].to_numpy(float), r[[f'raw_{w}' for w in W]].to_numpy(float)),
                '배치별 White 반사율 (%)': (o[rc].to_numpy(float), r[rc].to_numpy(float)),
                '공통 White 반사율 (%)': (o[rc].to_numpy(float) * wmd.loc[b_old].to_numpy() / common, r[rc].to_numpy(float) * wmd.loc[5].to_numpy() / common)}
        for i, (name, (a, b)) in enumerate(reps.items()):
            ax = axes[i, j]
            ax.plot(W, a, color=plotting.SERIES[0], marker='o', ms=2.5, label='기존 측정(1~4차 중 해당 배치)')
            ax.plot(W, b, color=plotting.SERIES[1], marker='o', ms=2.5, ls='--', label='재측정(5차)')
            if i == 0:
                ax.set_title(f"{pid} · {KO[o['label_minor5']]}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel(name, fontsize=8)
            if i == 2:
                ax.set_xlabel('파장 (nm)')
            rows += [{'physical_id': pid, 'representation': name, 'wavelength': w, 'original': a[k], 'remeasured': b[k]} for k, w in enumerate(W)]
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.05), ncol=2, frameon=False, fontsize=9)
    plotting.caption(fig, '같은 실물 4개의 기존 측정과 새 Calibration(5차) 재측정을 세 표현으로 본 것. Raw는 센서 카운트, 반사율은 (Raw−Dark)/(White−Dark)×100.\n'
                          '공통 White는 1~4차 White의 평균으로 나눈 값이다(5차 White는 평균에 넣지 않음). 시료 10개 중 4개만 그렸다. 전체 수치는 REPRODUCIBILITY_ANALYSIS.md.')
    plotting.save_all(fig, OUT / 'F07_raw_vs_reflectance_calibration.png', pd.DataFrame(rows))
    done('F07_raw_vs_reflectance_calibration', 'Raw와 Reflectance 비교, Calibration 전후 비교, 기존 측정과 재측정 비교',
         'data/derived/v1/samples.parquet; data/derived/v2/reproducibility.parquet; data/derived/v2/calibration_references.csv')

    # Batch별 White
    rows = []
    fig, axes = plotting.new_figure(10.5, 3.8, ncols=2)
    for k, b in enumerate((1, 2, 3, 4, 5)):
        axes[0].plot(W, wmd.loc[b].to_numpy(), color=plotting.SERIES[k], marker='o', ms=2.5, label=f'{b}차')
        rel = (wmd.loc[b].to_numpy() / common - 1) * 100
        axes[1].plot(W, rel, color=plotting.SERIES[k], marker='o', ms=3, label=f'{b}차')
        rows += [{'batch': b, 'wavelength': w, 'white_minus_dark': wmd.loc[b, w], 'pct_vs_mean_of_batches_1_4': rel[i]} for i, w in enumerate(W)]
    axes[0].set_ylabel('White − Dark (카운트)'); axes[0].set_xlabel('파장 (nm)')
    axes[1].axhline(0, color=plotting.AXIS, lw=0.8); axes[1].set_ylabel('1~4차 평균 대비 차이 (%)'); axes[1].set_xlabel('파장 (nm)')
    plotting.top_legend(axes[0], 'Calibration 배치별 White 기준값', ncol=5)
    axes[1].set_title('배치 간 상대 차이', fontsize=10, pad=26)
    plotting.caption(fig, '배치마다 PTFE 기준판을 다시 재서 얻은 White − Dark. 왼쪽에서는 겹쳐 보이지만 오른쪽처럼 채널별로 수 % 다르고, 이 차이가 반사율에 배치의 흔적을 남긴다.')
    plotting.save_all(fig, OUT / 'F08_white_by_batch.png', pd.DataFrame(rows))
    done('F08_white_by_batch', 'Batch별 White 스펙트럼', 'data/derived/v2/calibration_references.csv')

    # 이상 사례 22-28, 22-32 / 혼방 오분류 사례 51-5, 51-12
    rows = []
    fig, axes = plotting.new_figure(11.5, 6.2, nrows=2, ncols=4)
    cot = s.loc[(s.label_minor5 == 'cotton'), rc].to_numpy()
    cp = s.loc[(s.label_minor5 == 'cotton_polyester'), rc].to_numpy()
    for j, pid in enumerate(['22-28', '22-32', '51-5', '51-12']):
        r = rep[rep.physical_id == pid].iloc[0]
        o = orig.loc[pid]
        a, b = o[rc].to_numpy(float), r[rc].to_numpy(float)
        ax = axes[0, j]
        ax.plot(W, a, color=plotting.SERIES[0], marker='o', ms=2.5, label='기존 측정')
        ax.plot(W, b, color=plotting.SERIES[1], marker='o', ms=2.5, ls='--', label='재측정(5차)')
        ax.set_title(f"{pid} · {KO[o['label_minor5']]}", fontsize=9.5)
        ax2 = axes[1, j]
        ratio = (b / a - 1) * 100
        dev_color = {w: plotting.SERIES[k + 2] for k, (d, ws) in enumerate(config.SENSOR_DEVICE.items()) for w in ws}
        ax2.bar(range(18), ratio, color=[dev_color[w] for w in W], width=0.75)
        ax2.axhline(0, color=plotting.AXIS, lw=0.8)
        ax2.set_xticks(range(18), W, rotation=90, fontsize=6.5); ax2.set_xlabel('파장 (nm)')
        if j == 0:
            ax.set_ylabel('상대 반사율 (%)'); ax2.set_ylabel('재측정 / 기존 − 1 (%)')
        rows += [{'physical_id': pid, 'wavelength': w, 'original_refl': a[k], 'remeasured_refl': b[k], 'change_pct': ratio[k],
                  'sensor_device': next(d for d, ws in config.SENSOR_DEVICE.items() if w in ws)} for k, w in enumerate(W)]
    from matplotlib.patches import Patch
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [Patch(color=plotting.SERIES[k + 2], label=d) for k, d in enumerate(config.SENSOR_DEVICE)]
    fig.legend(handles=h, loc='upper left', bbox_to_anchor=(0.0, 1.05), ncol=5, frameon=False, fontsize=8.5)
    plotting.caption(fig, '위: 배치별 White 반사율의 기존 측정과 재측정. 아래: 채널별 상대 변화, 막대 색은 센서 칩(AS7265x는 칩 3개가 6채널씩 맡는다).\n'
                          '22-28은 변화가 칩 단위로 묶여 움직이고(놓임새 가설), 22-32는 이웃 채널이 반대로 움직인다(원인 미확정). 51-5·51-12는 배치별 White 모델이 재측정에서 "면"으로 바꿔 부른 시료다.')
    plotting.save_all(fig, OUT / 'F09_anomalous_and_blend_cases.png', pd.DataFrame(rows))
    done('F09_anomalous_and_blend_cases', '이상 사례 22-28·22-32, 혼방 오분류 사례 51-5·51-12', 'data/derived/v1/samples.parquet; data/derived/v2/reproducibility.parquet')


# ----------------------------------------------------------------------------------------- AI 모델링
def fig_models() -> None:
    mc = R / 'model_comparison_v2'
    if not (mc / 'cv_metrics.csv').exists():
        skipped('F10~F17', '모델 비교 그림', 'reports/model_comparison_v2/cv_metrics.csv 없음(build_model_comparison.py 먼저 실행)')
        return
    cv = pd.read_csv(mc / 'cv_metrics.csv')
    cv = cv[cv.status == 'ok']
    names = {k: MODELS[k].name for k in MODELS}
    # F10 16종 성능 비교(배치별 White), 대분류·소분류
    fig, axes = plotting.new_figure(11.0, 5.4, ncols=2, sharey=True)
    d0 = cv[cv.white == 'per_batch']
    order = d0[d0.target == 'major3'].sort_values('row_macro_f1', ascending=False)['model'].tolist()
    for ax, target in zip(axes, ('major3', 'minor5')):
        d = d0[d0.target == target].set_index('model').loc[order]
        y = np.arange(len(order))
        ax.barh(y, d['row_macro_f1'], color=plotting.SERIES[0], height=0.62)
        ax.errorbar(d['row_macro_f1'], y, xerr=[d['row_macro_f1'] - d['macro_f1_ci_low'], d['macro_f1_ci_high'] - d['row_macro_f1']], fmt='none', ecolor=plotting.INK, elinewidth=1, capsize=2)
        for yy, v, hi in zip(y, d['row_macro_f1'], d['macro_f1_ci_high']):
            ax.text(max(v, hi) + 0.012, yy, f'{v:.3f}', va='center', fontsize=7.5, color=plotting.INK2)
        ax.set_yticks(y, [names[m] for m in order], fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 1.08)
        ax.set_xlabel('Macro F1 (Outer 5-Fold 전체 예측)'); ax.set_title('대분류 3종' if target == 'major3' else '소분류 5종', fontsize=10)
    plotting.caption(fig, '기존 원단 1,678개 / 52 MASTER의 Nested Grouped CV(배치별 White 반사율 포함 신호 조합을 Inner Fold에서 선택). 막대 끝 선은 MASTER 단위 부트스트랩 95% 구간.\n'
                          '소재와 Calibration 배치가 겹쳐 있어 이 점수는 "소재만으로 구분한 성능"이 아니다. 모델마다 탐색 예산이 다르다. Dummy = 16번째 후보(기준선).')
    plotting.save_all(fig, OUT / 'F10_model_comparison_16.png', d0[['white', 'target', 'model', 'model_name', 'row_macro_f1', 'macro_f1_ci_low', 'macro_f1_ci_high', 'row_accuracy', 'row_balanced_accuracy', 'row_weighted_f1']])
    done('F10_model_comparison_16', '16개 후보 모델 성능 비교, 대분류·소분류', 'reports/model_comparison_v2/cv_metrics.csv')

    # F11 배치별 White 대 공통 White
    fig, axes = plotting.new_figure(11.0, 5.4, ncols=2, sharey=True)
    for ax, target in zip(axes, ('major3', 'minor5')):
        a = cv[(cv.white == 'per_batch') & (cv.target == target)].set_index('model').loc[order, 'row_macro_f1']
        b = cv[(cv.white == 'common') & (cv.target == target)].set_index('model').loc[order, 'row_macro_f1']
        y = np.arange(len(order))
        ax.hlines(y, b, a, color=plotting.AXIS, lw=2, zorder=1)
        ax.scatter(a, y, s=42, color=plotting.SERIES[0], label='배치별 White', zorder=3, edgecolor='white', linewidth=1)
        ax.scatter(b, y, s=42, color=plotting.SERIES[1], label='공통 White', zorder=3, edgecolor='white', linewidth=1)
        for yy, av, bv in zip(y, a, b):
            ax.text(max(av, bv) + 0.015, yy, f'{bv - av:+.3f}', va='center', fontsize=7.5, color=plotting.INK2)
        ax.set_yticks(y, [names[m] for m in order], fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 1.08)
        ax.set_xlabel('Macro F1'); ax.set_title('대분류 3종' if target == 'major3' else '소분류 5종', fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.06), ncol=2, frameon=False, fontsize=9)
    plotting.caption(fig, '같은 Nested CV 절차를 White 기준만 바꿔 두 번 수행했다. 오른쪽 숫자는 공통 White − 배치별 White. 학습 모델 15종이 모두 내려간다.\n'
                          '배치별 White 기준값의 차이가 분류에 쓰이고 있었다는 근거다. 다만 공통 White에서도 소재와 배치는 여전히 겹친다.')
    plotting.save_all(fig, OUT / 'F11_white_per_batch_vs_common.png', cv[['white', 'target', 'model', 'model_name', 'row_macro_f1', 'row_accuracy']])
    done('F11_white_per_batch_vs_common', '배치별 White와 공통 White 비교', 'reports/model_comparison_v2/cv_metrics.csv')

    # F12 Fold별 변동
    pf = pd.read_csv(mc / 'cv_per_fold.csv')
    fig, axes = plotting.new_figure(11.0, 5.4, ncols=2, sharey=True)
    for ax, target in zip(axes, ('major3', 'minor5')):
        for k, white in enumerate(('per_batch', 'common')):
            d = pf[(pf.target == target) & (pf.white == white)]
            for i, m in enumerate(order):
                v = d[d.model == m]['macro_f1'].to_numpy()
                ax.scatter(v, np.full(len(v), i + (k - 0.5) * 0.3), s=16, color=plotting.SERIES[k], alpha=0.9, label=('배치별 White' if white == 'per_batch' else '공통 White') if i == 0 else None, zorder=3)
                ax.hlines(i + (k - 0.5) * 0.3, v.min(), v.max(), color=plotting.SERIES[k], lw=1, alpha=0.5)
        ax.set_yticks(range(len(order)), [names[m] for m in order], fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 1.03)
        ax.set_xlabel('Outer Fold별 Macro F1'); ax.set_title('대분류 3종' if target == 'major3' else '소분류 5종', fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.06), ncol=2, frameon=False, fontsize=9)
    plotting.caption(fig, '점 하나 = Outer Fold 하나(Fold당 MASTER 10~11개). Fold 간 차이가 모델 간 차이만큼 크다. 독립 단위가 52개뿐이기 때문이다.')
    plotting.save_all(fig, OUT / 'F12_fold_variability.png', pf[['white', 'target', 'model', 'outer_fold', 'n_masters', 'signal', 'macro_f1', 'accuracy', 'balanced_accuracy']])
    done('F12_fold_variability', 'Fold별 성능 변동', 'reports/model_comparison_v2/cv_per_fold.csv')

    # F13 Confusion Matrix (TabICL, 로지스틱 회귀; 배치별·공통)
    cf = pd.read_csv(mc / 'cv_confusion_long.csv')
    for target in ('major3', 'minor5'):
        cls = list(config.TARGETS[target])
        fig, axes = plotting.new_figure(10.5 if target == 'major3' else 12.5, 3.4 if target == 'major3' else 4.0, ncols=4)
        k = 0
        for m in ('tabicl', 'logreg'):
            for white in ('per_batch', 'common'):
                ax = axes[k]; k += 1
                d = cf[(cf.model == m) & (cf.target == target) & (cf.white == white)]
                M = d.pivot(index='true', columns='pred', values='count').loc[cls, cls].to_numpy()
                P = M / M.sum(axis=1, keepdims=True)
                ax.imshow(P, cmap=plotting.SEQ, vmin=0, vmax=1)
                for i in range(len(cls)):
                    for j in range(len(cls)):
                        ax.text(j, i, f'{M[i, j]}', ha='center', va='center', fontsize=7.5, color='white' if P[i, j] > 0.55 else plotting.INK)
                ax.set_xticks(range(len(cls)), [KO[c] for c in cls], fontsize=6.5, rotation=30, ha='right'); ax.set_yticks(range(len(cls)), [KO[c] for c in cls], fontsize=7)
                ax.grid(False); ax.set_title(f"{names[m].replace('Logistic Regression', '로지스틱')} · {'배치별' if white == 'per_batch' else '공통'} White", fontsize=8.5)
                if k == 1:
                    ax.set_ylabel('정답')
                ax.set_xlabel('예측')
        plotting.caption(fig, '칸의 숫자는 시료 수(Outer 5-Fold 전체 예측), 색은 행 비율. 같은 MASTER의 색상들은 독립이 아니다.')
        plotting.save_all(fig, OUT / f'F13_confusion_{target}.png', cf[(cf.model.isin(['tabicl', 'logreg'])) & (cf.target == target)])
        done(f'F13_confusion_{target}', f"Confusion Matrix ({'대분류' if target == 'major3' else '소분류'})", 'reports/model_comparison_v2/cv_confusion_long.csv',
             '전 모델의 혼동행렬 수치는 cv_confusion_long.csv')

    # F15 전 모델 추가 학습 전후 + 원단 성능 유지
    ad = R / 'garment_adaptation_all_models_v3'
    if (ad / 'garment_test_before_after.csv').exists():
        t = pd.read_csv(ad / 'garment_test_before_after.csv'); f = pd.read_csv(ad / 'fabric_retention.csv')
        t = t.merge(f[['white', 'target', 'model', 'macro_f1__A', 'macro_f1__B', 'macro_f1__change']], on=['white', 'target', 'model'])
        fig, axes = plotting.new_figure(12.0, 6.4, nrows=2, ncols=4)
        k = 0
        for white in ('per_batch', 'common'):
            for target in ('major3', 'minor5'):
                d = t[(t.white == white) & (t.target == target)].set_index('model')
                ms = [m for m in MODELS if m in d.index]
                y = np.arange(len(ms))
                ax = axes[0, k]
                ax.hlines(y, d.loc[ms, 'garments_correct__A'], d.loc[ms, 'garments_correct__B'], color=plotting.AXIS, lw=2, zorder=1)
                ax.scatter(d.loc[ms, 'garments_correct__A'], y, s=34, color=plotting.SERIES[0], label='전(원단만)', zorder=3, edgecolor='white', linewidth=0.8)
                ax.scatter(d.loc[ms, 'garments_correct__B'], y, s=34, color=plotting.SERIES[1], label='후(원단+의류 6벌)', zorder=4, edgecolor='white', linewidth=0.8, marker='D')
                ax.set_xlim(-0.5, 8.5); ax.set_xticks(range(0, 9, 2)); ax.invert_yaxis()
                ax.set_yticks(y, [names[m] for m in ms] if k == 0 else [''] * len(ms), fontsize=7.5)
                ax.set_title(f"{'대분류' if target == 'major3' else '소분류'} · {'배치별' if white == 'per_batch' else '공통'} White", fontsize=9)
                ax.set_xlabel('맞힌 시험용 의류 (8벌 중)', fontsize=8)
                ax = axes[1, k]
                ax.barh(y, d.loc[ms, 'macro_f1__change'], color=[plotting.SERIES[1] if v < 0 else plotting.SERIES[0] for v in d.loc[ms, 'macro_f1__change']], height=0.6)
                ax.axvline(0, color=plotting.AXIS, lw=0.8); ax.invert_yaxis(); ax.set_xlim(-0.12, 0.12)
                ax.set_yticks(y, [names[m] for m in ms] if k == 0 else [''] * len(ms), fontsize=7.5)
                ax.set_xlabel('기존 원단 Macro F1 변화 (후 − 전)', fontsize=8)
                k += 1
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.05), ncol=2, frameon=False, fontsize=9)
        plotting.caption(fig, '위: 시험용 의류 8벌(면 3, 폴리 3, 면·폴리 2) 중 맞힌 벌 수의 추가 학습 전후. 아래: 같은 추가 학습이 기존 원단 교차검증 Macro F1에 준 변화.\n'
                              '모델마다 Nested CV의 Fold별 설정을 그대로 썼다(E-016). 한 벌 = 12.5%포인트. 시험용 8벌은 이전 실험에서 이미 일부 관찰돼 완전히 새로운 독립 테스트가 아니다.')
        plotting.save_all(fig, OUT / 'F15_adaptation_all_models.png', t)
        done('F15_adaptation_all_models', '실제 의류 추가 학습 전후 비교(전 모델)와 기존 원단 성능 변화', 'reports/garment_adaptation_all_models_v3/*.csv')
    else:
        skipped('F15_adaptation_all_models', '실제 의류 추가 학습 전후 비교(전 모델)', 'E-016 결과 파일 없음')

    # F16 시간
    bp = mc / 'benchmark.csv'
    if bp.exists():
        b = pd.read_csv(bp)
        b = b[b.get('fit_seconds_1678_rows').notna()] if 'fit_seconds_1678_rows' in b else b.iloc[0:0]
        if len(b):
            fig, axes = plotting.new_figure(11.0, 5.0, ncols=3, sharey=True)
            y = np.arange(len(b))
            for ax, col, xl in ((axes[0], 'fit_seconds_1678_rows', '적합 시간 (초, 1,678행)'), (axes[1], 'predict_ms_single_row_median', '추론 시간 (ms, 1행)'),
                                (axes[2], 'nested_minutes', 'Nested CV 전체 소요 (분, 탐색 포함)')):
                if col == 'nested_minutes':
                    v = cv[(cv.white == 'per_batch') & (cv.target == 'major3')].set_index('model').loc[b['model'], 'nested_minutes'].to_numpy()
                else:
                    v = b[col].to_numpy()
                v = np.maximum(v, 1e-3)
                ax.barh(y, v, color=[plotting.SERIES[1] if str(d).startswith('cuda') else plotting.SERIES[0] for d in b['device']], height=0.62)
                for yy, val in zip(y, v):
                    ax.text(val * 1.15, yy, f'{val:.2f}' if val < 10 else f'{val:.0f}', va='center', fontsize=7, color=plotting.INK2)
                ax.set_xscale('log'); ax.set_xlabel(xl, fontsize=8.5); ax.set_xlim(v.min() / 3, v.max() * 8)
            axes[0].set_yticks(y, b['model_name'], fontsize=8.5); axes[0].invert_yaxis()
            from matplotlib.patches import Patch
            fig.legend(handles=[Patch(color=plotting.SERIES[0], label='CPU'), Patch(color=plotting.SERIES[1], label='GPU (RTX 2080)')], loc='upper left', bbox_to_anchor=(0.0, 1.06), ncol=2, frameon=False, fontsize=9)
            plotting.caption(fig, '가로축은 로그 눈금. 원단 1,678개 전체로 한 번 적합해 잰 값(성능 평가 아님)과, Nested CV(대분류, 배치별 White) 한 번의 전체 소요 시간.\n'
                                  '다른 작업과 장비를 나눠 쓰는 중에 재서 대략의 크기로만 본다. TabICL·TabPFN의 "적합"은 문맥 준비이고 비용은 추론 쪽에 있다.')
            plotting.save_all(fig, OUT / 'F16_time_comparison.png', b)
            done('F16_time_comparison', '학습 및 추론 시간 비교', 'reports/model_comparison_v2/benchmark.csv; cv_metrics.csv')
    else:
        skipped('F16_time_comparison', '학습 및 추론 시간 비교', 'benchmark.csv 없음')

    # F17 성능 대 재현성
    cond = pd.read_csv(mc / 'conditions_summary.csv')
    if 'repro10_prediction_changed' in cond:
        fig, axes = plotting.new_figure(11.0, 4.6, ncols=2, sharey=True)
        for ax, target in zip(axes, ('major3', 'minor5')):
            placed = []
            for k, white in enumerate(('per_batch', 'common')):
                d = cond[(cond.target == target) & (cond.white == white) & cond['repro10_prediction_changed'].notna()]
                ax.scatter(d['cv_macro_f1'], 10 - d['repro10_prediction_changed'], s=46, color=plotting.SERIES[k], edgecolor='white', linewidth=1,
                           label='배치별 White 모델' if white == 'per_batch' else '공통 White 모델', zorder=3)
                for _, r in d.iterrows():
                    if r['model'] in ('tabicl', 'tabpfn', 'logreg', 'knn'):
                        _label_without_overlap(fig, ax, placed, names[r['model']].replace('Logistic Regression', '로지스틱'),
                                               (r['cv_macro_f1'], 10 - r['repro10_prediction_changed']))
            ax.set_xlabel('교차검증 Macro F1'); ax.set_ylim(-0.5, 10.5); ax.set_xlim(0.45, 1.0)
            ax.set_title('대분류 3종' if target == 'major3' else '소분류 5종', fontsize=10)
        axes[0].set_ylabel('재측정해도 예측이 같은 시료 수 (10개 중)')
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.08), ncol=2, frameon=False, fontsize=9)
        plotting.caption(fig, '점 하나 = 모델 하나(Dummy 제외 15종). 세로축은 같은 원단 10개를 새 Calibration에서 다시 쟀을 때 예측이 바뀌지 않은 시료 수(그 MASTER가 학습에 없던 Outer Fold 모델).\n'
                              '교차검증 점수가 높은 배치별 White 모델이 재측정에서는 더 많이 바뀐다. 재측정 시료는 10개(MASTER 5개)뿐이다.')
        plotting.save_all(fig, OUT / 'F17_performance_vs_reproducibility.png', cond)
        done('F17_performance_vs_reproducibility', '모델별 성능과 재현성 비교', 'reports/model_comparison_v2/conditions_summary.csv')


def _label_without_overlap(fig, ax, placed: list, text: str, xy) -> None:
    """점 옆에 이름을 붙이되, 이미 붙인 이름과 겹치면 다른 방향을 시도하고 모두 겹치면 붙이지 않는다."""
    for off, ha, va in (((6, 5), 'left', 'bottom'), ((6, -5), 'left', 'top'), ((-6, 5), 'right', 'bottom'), ((-6, -5), 'right', 'top'),
                        ((0, 9), 'center', 'bottom'), ((0, -9), 'center', 'top')):
        t = ax.annotate(text, xy, textcoords='offset points', xytext=off, ha=ha, va=va, fontsize=7, color=plotting.INK2)
        fig.canvas.draw()
        bb = t.get_window_extent().expanded(1.05, 1.15)
        if not any(bb.overlaps(o) for o in placed):
            placed.append(bb)
            return
        t.remove()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plotting.setup()
    s = load_samples('v1')
    g = external.load_garments()
    rep = external.load_reproducibility_checked()
    fig_data_collection(s, g, rep)
    fig_spectra(s, g, rep)
    fig_models()
    # 다른 스크립트가 만든 그림 연결
    linked = [
        ('reports/garment_external_v3/fig_garment_predictions_per_batch.png', '실제 의류 평가(모델×의류, 배치별 White)', 'scripts/run_garment_evaluation.py'),
        ('reports/garment_external_v3/fig_garment_predictions_common.png', '실제 의류 평가(모델×의류, 공통 White)', 'scripts/run_garment_evaluation.py'),
        ('reports/garment_external_v3/fig_garments_correct_by_model.png', '실제 의류 평가(모델별 맞힌 벌 수)', 'scripts/run_garment_evaluation.py'),
        ('reports/garment_adaptation_v3/fig_adaptation_primary.png', '실제 의류 추가 학습 전후 비교(방식 A~D)', 'scripts/run_garment_adaptation_v3.py'),
        ('reports/garment_adaptation_v3/fig_fabric_retention.png', '추가 학습 뒤 기존 원단 성능', 'scripts/run_garment_adaptation_v3.py'),
        ('reports/reproducibility_v2/fig_original_vs_remeasured.png', '기존 측정과 재측정 스펙트럼 비교(10개 전체)', 'scripts/run_reproducibility.py'),
        ('reports/reproducibility_models_v2/fig_remeasured_probability_per_batch.png', '재측정 스펙트럼의 정답 확률(모델×시료)', 'scripts/run_frozen_models.py'),
        ('reports/summary_v1/fig_region_comparison.png', 'VIS/NIR 영역 비교(Nested, E-004)', 'scripts/summarize_results.py'),
        ('reports/interpretation_v1/fig_channel_importance_major3.png', '파장별 중요도(E-005)', 'scripts/run_interpretation.py'),
    ]
    for path, title, script in linked:
        ok = (config.PROJECT_ROOT / path).exists()
        INDEX.append({'figure': path, 'title': title, 'data_csv': '(같은 폴더의 CSV)', 'source_files': '', 'script': script, 'status': 'ok' if ok else 'missing', 'note': '다른 스크립트 산출물'})
    pd.DataFrame(INDEX).to_csv(OUT / 'figure_index.csv', index=False, encoding='utf-8-sig')
    (OUT / 'summary.json').write_text(json.dumps({'n_generated': sum(i['status'] == 'ok' and i['script'].endswith('make_presentation_figures.py') for i in INDEX),
                                                  'not_generated': [i for i in INDEX if i['status'] != 'ok']}, ensure_ascii=False, indent=1), encoding='utf-8')
    print(pd.DataFrame(INDEX)[['figure', 'status']].to_string(index=False))


if __name__ == '__main__':
    main()
