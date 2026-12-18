"""Phase 2 P1·추가 연구 결과 정리. 입력: reports/phase2/p1_*/cache, 출력: reports/phase2/PHASE2_P1_*.csv, PHASE2_UNIFIED_*.csv, 그림.

P0 산출물(PHASE2_MODEL_COMPARISON.csv 등)은 읽기만 한다. 통합표는 P0 표의 행에 P1 행을 이어 붙인 새 파일이다.

  PHASE2_P1_MODEL_COMPARISON.csv   P1 전 비교 대상. 지표 정의는 P0 표와 같다. 추가 열: 기존 최고 TabICL 대비 Macro F1 차이와 MASTER Bootstrap 95% 구간
  PHASE2_P1_CLASS_METRICS.csv / PHASE2_P1_CONFUSION.csv / PHASE2_P1_ROBUSTNESS.csv / PHASE2_P1_GARMENTS.csv
  PHASE2_P1_HIER_ERRORS.csv        E-031 오류 전파(1단계 오류, 1단계는 맞고 2단계가 틀린 오류)
  PHASE2_P1_REPEAT_INFERENCE.csv   E-032 반복 1회, 불일치 기반 보류, 재측정 두 놓임새 평균
  PHASE2_P1_CALIBRATION_TRANSFER.csv / _SAMPLES.csv / _DESIGN.csv   E-033
  PHASE2_P1_FEATURE_SELECTION.csv  E-034 Fold별 선택 열
  PHASE2_P1_COMPOSITION.csv        E-037 구성비 보조 머리의 평가 Fold 오차
  PHASE2_UNIFIED_COMPARISON.csv / PHASE2_UNIFIED_CLASS_METRICS.csv / PHASE2_UNIFIED_CONFUSION.csv   P0 + P1
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from silsok import config, phase2 as p2, phase2_p1 as p1

spec = importlib.util.spec_from_file_location('summarize_phase2', Path(__file__).with_name('summarize_phase2.py'))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

OUT = p2.OUT
REFERENCE_ARM = {'p1_1': 'flat', 'p1_2': 'all', 'p1_nn': 'ce', 'p1_3': 'representative'}
NN_EXPERIMENT = {**{a: 'E-035' for a in ('ce', 'ce_pk', 'master_con', 'master_con_fnmask', 'supcon', 'ce_supcon', 'triplet')},
                 **{a: 'E-036' for a in ('ncp', 'master_proto', 'metric_ncp', 'metric_master_proto')},
                 'multi_cls': 'E-037', 'multi_cls_comp': 'E-037', 'ce_bright': 'E-038', 'ce_consistency': 'E-038'}
BEST = ('tabicl', 'refl_batch|identity')            # 기존 최고 조합(Phase 1). P0-1의 증강 없음(none)으로 같은 Fold에서 다시 계산한 예측을 쓴다


def to_major(a: dict, major_of: np.ndarray) -> dict:
    """소분류 결과를 대분류로 합친다."""
    M = np.zeros((len(major_of), int(major_of.max()) + 1), dtype=np.float32)
    M[np.arange(len(major_of)), major_of] = 1
    P = a['P'] @ M
    return {'P': P, 'pred': P.argmax(axis=1), 'stress': major_of[a['stress']].astype(np.int8), 'stress_names': a['stress_names'],
            'P_gar': a['P_gar'] @ M, 'P_rep': a['P_rep'] @ M}


def units_of(units, target, model, feature):
    return [(m, z) for m, z in units if m['target'] == target and m['model'] == model and m['feature'] == feature]


def main() -> None:
    frames = {t: S.Frame(t) for t in ('major3', 'minor5')}
    major_of = p1.major_index(frames['minor5'].classes)
    assert (major_of[frames['minor5'].y] == frames['major3'].y).all()
    p0_units = S.load_units('p0_1')
    best = {t: S.assemble(units_of(p0_units, t, *BEST), lambda meta: 'none', frames[t]) for t in frames}
    best_boot = {t: frames[t].boot_f1(best[t]['pred']) for t in frames}
    best_f1 = {t: frames[t].metrics(best[t]['pred'])['macro_f1'] for t in frames}

    comp, cls_rows, conf_rows, rob_rows, gar_rows, incomplete = [], [], [], [], [], []

    def emit(head: dict, frame, a: dict, ref: dict | None, full: bool = True) -> None:
        if full:
            row, rob, gar = S.describe(frame, a, ref)
            m = row.pop('_m')
            rob_rows.extend({**head, **r} for r in rob)
            gar_rows.extend({**head, 'garment': g, 'role': gar['role'][i], 'truth': gar['truth'][i], 'predicted': gar['pred'][i],
                             'p_true': gar['p_true'][i]} for i, g in enumerate(gar['order']))
        else:                                            # 섭동·의류 예측이 없는 단계(E-032)
            m = frame.metrics(a['pred'])
            mw = frame.metrics(a['pred'], frame.w_master)
            boot = frame.boot_f1(a['pred'])
            row = {key: v for key, v in m.items() if not key.startswith('_')}
            row.update({'macro_f1_ci_low': float(np.quantile(boot, 0.025)), 'macro_f1_ci_high': float(np.quantile(boot, 0.975)),
                        'master_weighted_macro_f1': mw['macro_f1'], 'master_weighted_accuracy': mw['accuracy'],
                        'master_weighted_worst_class_recall': mw['worst_class_recall']})
            if ref is not None:
                d = boot - frame.boot_f1(ref['pred'])
                row.update({'delta_macro_f1_vs_reference': m['macro_f1'] - frame.metrics(ref['pred'])['macro_f1'],
                            'delta_ci_low': float(np.quantile(d, 0.025)), 'delta_ci_high': float(np.quantile(d, 0.975))})
        t = head['target']
        d = frame.boot_f1(a['pred']) - best_boot[t]
        row.update({'delta_macro_f1_vs_best_tabicl': m['macro_f1'] - best_f1[t], 'delta_best_ci_low': float(np.quantile(d, 0.025)),
                    'delta_best_ci_high': float(np.quantile(d, 0.975))})
        head = {**head, 'n_samples': len(frame.y), 'n_masters': len(frame.groups)}
        comp.append({**head, **row})
        for i, c in enumerate(frame.classes):
            cls_rows.append({**head, 'class': c, 'precision': m['_p'][i], 'recall': m['_r'][i], 'f1': m['_f'][i], 'n_true': int(m['_conf'][i].sum())})
            conf_rows.extend({**head, 'true': c, 'predicted': frame.classes[j], 'count': int(m['_conf'][i, j])} for j in range(frame.n_cls))

    # ---------------------------------------------------------------- 표준 형식 단계
    hier_rows, sel_rows, comp_rows = [], [], []
    for stage in ('p1_1', 'p1_2', 'p1_nn'):
        units = S.load_units(stage)
        for target, model, feature in sorted({(m['target'], m['model'], m['feature']) for m, _ in units}):
            us = units_of(units, target, model, feature)
            arms = list(dict.fromkeys(a for m, _ in us for a in m['arms']))
            done = {a: S.assemble(us, lambda meta, a=a: a, frames[target]) for a in arms}
            for a in [a for a, v in done.items() if v is None]:
                incomplete.append({'stage': stage, 'target': target, 'model': model, 'feature': feature, 'arm': a, 'folds': len(us)})
                done.pop(a)
            ref = done.get(REFERENCE_ARM[stage])
            for arm, a in done.items():
                eid = NN_EXPERIMENT[arm] if stage == 'p1_nn' else us[0][0]['experiment_id']
                head = {'experiment_id': eid, 'stage': stage, 'target': target, 'model': model, 'feature': feature, 'arm': arm}
                emit(head, frames[target], a, None if a is ref else ref)
                if stage == 'p1_1':                       # 대분류로 합친 결과와 오류 전파
                    f3, y5, y3 = frames['major3'], frames['minor5'].y, frames['major3'].y
                    emit({**head, 'target': 'major3'}, f3, to_major(a, major_of), None if a is ref else to_major(ref, major_of))
                    s1 = major_of[a['pred']] == y3
                    wrong = a['pred'] != y5
                    hier_rows.append({**head, 'stage1_accuracy': float(s1.mean()), 'stage2_accuracy_given_stage1_correct': float((a['pred'] == y5)[s1].mean()),
                                      'errors_total': int(wrong.sum()), 'errors_from_stage1': int((~s1).sum()),
                                      'errors_from_stage2_only': int((wrong & s1).sum()),
                                      'share_of_errors_from_stage1': float((~s1).sum() / max(wrong.sum(), 1)),
                                      **{f'stage2_accuracy_{f3.classes[g]}': float((a['pred'] == y5)[s1 & (y3 == g)].mean()) for g in range(3)}})
            if stage == 'p1_2':
                for m, _ in us:
                    for arm, cols in m['selected'].items():
                        sel_rows.append({'target': target, 'model': model, 'feature': feature, 'outer_fold': m['k'], 'arm': arm, 'n_selected': len(cols),
                                         'selected': ' '.join(cols), 'inner_score_selected': max(p['score'] for p in m['paths'][arm]),
                                         'inner_clean_all': m['inner_all']['clean'], 'inner_robust_all': m['inner_all']['robust']})
            if stage == 'p1_nn' and all('multi_cls_comp__comp_test' in z for _, z in us) and len(us) == 5:
                s = pd.read_parquet(config.DERIVED_DIR / 'v1' / 'samples.parquet').set_index('sample_id').loc[list(frames[target].ctx.data.sample_id)]
                truth = s[[f'meta_{c}_pct' for c in p1.COMPONENTS]].to_numpy(dtype=float)
                minor = s['label_minor5'].to_numpy()
                pred, base = np.full_like(truth, np.nan), np.full_like(truth, np.nan)
                for m, z in us:
                    te = z['test_rows']
                    tr = np.setdiff1d(np.arange(len(truth)), te)
                    pred[te] = z['multi_cls_comp__comp_test'] * 100
                    for c in np.unique(minor):                # 기준: 정답 소분류를 안다고 할 때 학습 Fold의 그 소분류 평균 구성비
                        base[te[minor[te] == c]] = truth[tr][minor[tr] == c].mean(axis=0)
                for c in ['(all)'] + sorted(np.unique(minor)):
                    rows = np.ones(len(minor), bool) if c == '(all)' else minor == c
                    comp_rows.append({'target': target, 'feature': feature, 'minor5': c, 'n': int(rows.sum()),
                                      'mae_pct_points': float(np.abs(pred - truth)[rows].mean()),
                                      'mae_cotton_pct_points': float(np.abs(pred - truth)[rows, 0].mean()),
                                      'baseline_true_class_train_mean_mae': float(np.abs(base - truth)[rows].mean())})

    # ---------------------------------------------------------------- E-032 반복 측정 기반 추론
    rep_rows = []
    units = S.load_units('p1_3')
    for target, model, feature in sorted({(m['target'], m['model'], m['feature']) for m, _ in units}):
        us = units_of(units, target, model, feature)
        if sorted(m['k'] for m, _ in us) != [0, 1, 2, 3, 4]:
            incomplete.append({'stage': 'p1_3', 'target': target, 'model': model, 'feature': feature, 'arm': '(all)', 'folds': len(us)})
            continue
        frame = frames[target]
        n, y = len(frame.y), frame.y
        P = {a: np.zeros((n, frame.n_cls), np.float32) for a in us[0][0]['arms']}
        PR = np.zeros((3, n, frame.n_cls), np.float32)
        P_rep = np.zeros((len(frame.rep_y), frame.n_cls), np.float32)
        for m, z in us:
            for a in P:
                P[a][z['test_rows']] = z[f'{a}__P']
            PR[:, z['test_rows']] = z['repeats__P']
            P_rep[z['rep_index']] = z['P_rep']
        head = {'experiment_id': 'E-032', 'stage': 'p1_3', 'target': target, 'model': model, 'feature': feature}
        res = {a: {'P': P[a], 'pred': P[a].argmax(axis=1)} for a in P}
        for a in P:
            emit({**head, 'arm': a}, frame, res[a], None if a == 'representative' else res['representative'], full=False)
        single = [frame.metrics(PR[i].argmax(axis=1)) for i in range(3)]
        agree = (PR.argmax(axis=2) == PR[0].argmax(axis=1)).all(axis=0)
        pm = res['prob_mean']['pred']
        conf = P['prob_mean'].max(axis=1)
        keep = np.argsort(-conf, kind='stable')[:int(agree.sum())]
        orig = P['representative'][frame.ctx.rep_row]
        two = (orig + P_rep) / 2
        rep_rows.append({**head, 'single_repeat_macro_f1_mean': float(np.mean([s['macro_f1'] for s in single])),
                         'single_repeat_accuracy_mean': float(np.mean([s['accuracy'] for s in single])),
                         'representative_macro_f1': frame.metrics(res['representative']['pred'])['macro_f1'],
                         'rows_where_any_repeat_differs_from_representative': int((PR.argmax(axis=2) != res['representative']['pred']).any(axis=0).sum()),
                         'unanimous_coverage': float(agree.mean()), 'unanimous_selective_accuracy': float((pm[agree] == y[agree]).mean()),
                         'accuracy_on_disagreeing_rows': float((pm[~agree] == y[~agree]).mean()) if (~agree).any() else np.nan,
                         'n_disagreeing_rows': int((~agree).sum()),
                         'confidence_selective_accuracy_at_same_coverage': float((pm[keep] == y[keep]).mean()),
                         'remeasured10_original_correct': int((orig.argmax(axis=1) == frame.rep_y).sum()),
                         'remeasured10_remeasured_correct': int((P_rep.argmax(axis=1) == frame.rep_y).sum()),
                         'remeasured10_two_placement_prob_mean_correct': int((two.argmax(axis=1) == frame.rep_y).sum())})

    # ---------------------------------------------------------------- E-033 Calibration Transfer 파일럿
    ct_samples, ct_rows = [], []
    for j in sorted((OUT / 'p1_4' / 'cache').glob('*.json')):
        meta = json.loads(j.read_text(encoding='utf-8'))
        d = pd.DataFrame(meta['rows'])
        head = {'experiment_id': 'E-033', 'target': meta['target'], 'model': meta['model'], 'feature': meta['feature'], 'base_signal': meta['base_signal']}
        ct_samples.append(d.assign(**head))
        none = d[d['method'] == 'none'].set_index('sample_id')
        for method, g in d.groupby('method', sort=False):
            g = g.set_index('sample_id')
            ok, ok0 = g['pred_remeasured'] == g['truth'], none['pred_remeasured'] == none['truth']
            ct_rows.append({**head, 'method': method, 'n_pairs': len(g), 'n_masters': g['held_out_master'].nunique(),
                            'remeasured_correct_of_10': int(ok.sum()), 'original_correct_of_10': int((g['pred_original'] == g['truth']).sum()),
                            'same_as_original_of_10': int((g['pred_remeasured'] == g['pred_original']).sum()),
                            'fixed_vs_none': int((ok & ~ok0.loc[g.index]).sum()), 'broken_vs_none': int((~ok & ok0.loc[g.index]).sum()),
                            'mean_p_true_remeasured': float(g['p_true_remeasured'].mean()),
                            'mean_abs_log_ratio_to_original': float(g['mean_abs_log_ratio_to_original'].mean()),
                            'masters_with_lower_spectral_error_than_none': int((g.groupby('held_out_master')['mean_abs_log_ratio_to_original'].mean()
                                                                               < none.groupby('held_out_master')['mean_abs_log_ratio_to_original'].mean()).sum())})
    # 설계: 보정 전후가 갈린 MASTER 중 개선 쪽 비율이 q일 때, 단측 부호 검정(α=0.05)으로 검정력 0.8을 얻는 데 필요한 "갈린 MASTER" 수와,
    # 갈리는 비율 d에 따른 전체 독립 MASTER 수. 재측정 MASTER 5개로는 5개가 모두 개선돼도 p = 0.031이 최선이다.
    from scipy.stats import binom
    design = []
    for q in (0.7, 0.8, 0.9):
        need = next(n for n in range(3, 400) if 1 - binom.cdf(int(binom.ppf(0.95, n, 0.5)), n, q) >= 0.8)
        design.append({'p_improve_given_discordant': q, 'discordant_masters_needed': need,
                       **{f'total_masters_if_discordant_rate_{d}': int(np.ceil(need / d)) for d in (0.2, 0.3, 0.5)}})

    # ---------------------------------------------------------------- 저장
    P1 = pd.DataFrame(comp)
    tables = {'PHASE2_P1_MODEL_COMPARISON': P1, 'PHASE2_P1_CLASS_METRICS': pd.DataFrame(cls_rows), 'PHASE2_P1_CONFUSION': pd.DataFrame(conf_rows),
              'PHASE2_P1_ROBUSTNESS': pd.DataFrame(rob_rows), 'PHASE2_P1_GARMENTS': pd.DataFrame(gar_rows),
              'PHASE2_P1_HIER_ERRORS': pd.DataFrame(hier_rows), 'PHASE2_P1_REPEAT_INFERENCE': pd.DataFrame(rep_rows),
              'PHASE2_P1_CALIBRATION_TRANSFER': pd.DataFrame(ct_rows),
              'PHASE2_P1_CALIBRATION_TRANSFER_SAMPLES': pd.concat(ct_samples) if ct_samples else pd.DataFrame(),
              'PHASE2_P1_CALIBRATION_TRANSFER_DESIGN': pd.DataFrame(design), 'PHASE2_P1_FEATURE_SELECTION': pd.DataFrame(sel_rows),
              'PHASE2_P1_COMPOSITION': pd.DataFrame(comp_rows), 'p1_incomplete': pd.DataFrame(incomplete)}
    for name, (p0_name, new) in {'PHASE2_UNIFIED_COMPARISON': ('PHASE2_MODEL_COMPARISON', P1),
                                 'PHASE2_UNIFIED_CLASS_METRICS': ('PHASE2_CLASS_METRICS', tables['PHASE2_P1_CLASS_METRICS']),
                                 'PHASE2_UNIFIED_CONFUSION': ('PHASE2_CONFUSION', tables['PHASE2_P1_CONFUSION'])}.items():
        old = pd.read_csv(OUT / f'{p0_name}.csv', encoding='utf-8-sig')
        both = pd.concat([old.assign(phase='Phase 2 P0'), new.assign(phase='Phase 2 P1')], ignore_index=True)
        ref_arm = both['arm'].isin(['none', 'fixed']) & (both['phase'] == 'Phase 2 P0')
        both.loc[ref_arm, 'phase'] = '기존(Phase 1 조합을 같은 Fold에서 다시 계산)'
        both['role'] = ''
        is_ref = both['stage'].eq('p0_1') & both['arm'].eq('none')
        both.loc[is_ref & both['model'].eq('tabicl') & both['feature'].eq('refl_batch|identity'), 'role'] = '기존 최고 TabICL'
        both.loc[is_ref & both['model'].eq('tabicl') & both['feature'].eq('refl_common|chip_norm_log'), 'role'] = '견고 후보 1'
        both.loc[is_ref & both['model'].eq('lightgbm') & both['feature'].eq('refl_batch|diff'), 'role'] = '견고 후보 2'
        tables[name] = both[['phase', 'role'] + [c for c in both.columns if c not in ('phase', 'role')]]
    for name, d in tables.items():
        d.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.6g')
    failed = [p for s in ('p1_1', 'p1_2', 'p1_3', 'p1_4', 'p1_nn') if (p := OUT / s / 'failed.csv').exists()]
    print(f'P1 비교 대상 {len(P1)}행, 미완료 {len(incomplete)}개, 실패 기록 파일 {len(failed)}개')
    figure(tables['PHASE2_UNIFIED_COMPARISON'])


def figure(u: pd.DataFrame) -> None:
    """기존 세 기준과 P1 전 방식의 Macro F1(MASTER Bootstrap 95% 구간)과 최저 클래스 재현율. 실행된 결과만 그린다."""
    from silsok import plotting
    plotting.setup()
    label = {'p1_1': '계층', 'p1_2': '열 선택', 'p1_3': '반복 추론', 'p1_nn': 'MLP'}
    for target in ('major3', 'minor5'):
        t = u[u['target'] == target]
        base = t[t['role'] != ''].sort_values('macro_f1', ascending=False)
        new = t[t['phase'] == 'Phase 2 P1']
        new = new[~((new['stage'] == 'p1_3') & (new['arm'] == 'representative'))]
        new = new[(new['feature'] == 'refl_batch|identity') | new['stage'].eq('p1_2') & new['model'].eq('lightgbm')]
        new = new[~(new['stage'].isin(['p1_1', 'p1_3']) & ~new['model'].eq('tabicl'))].sort_values(['experiment_id', 'macro_f1'], ascending=[True, False])
        rows = pd.concat([base, new])
        if new.empty:
            continue
        names = [r['role'] if r['role'] else f"{r['experiment_id']} {label[r['stage']]}·{p2.MODEL_NAME.get(r['model'], r['model'])}·{r['arm']}" for _, r in rows.iterrows()]
        ypos = np.arange(len(rows))[::-1]
        fig, axes = plotting.new_figure(11, 0.27 * len(rows) + 1.8, ncols=2, sharey=True)
        colors = [plotting.INK2 if r else plotting.SERIES[0] for r in rows['role']]
        ax = axes[0]
        ax.hlines(ypos, rows['macro_f1_ci_low'], rows['macro_f1_ci_high'], color=plotting.AXIS, linewidth=2, zorder=2)
        ax.scatter(rows['macro_f1'], ypos, s=36, c=colors, zorder=3, edgecolor='white', linewidth=1)
        ax.axvline(base['macro_f1'].iloc[0], color=plotting.INK2, linewidth=1, linestyle=':', zorder=1)
        ax.set_title('Macro F1 (선 = MASTER Bootstrap 95% 구간)')
        axes[1].scatter(rows['worst_class_recall'], ypos, s=36, c=colors, zorder=3, edgecolor='white', linewidth=1)
        axes[1].set_title('최저 클래스 재현율')
        for a in axes:
            a.set_yticks(ypos, names, fontsize=7.5)
            a.set_ylim(-0.7, len(rows) - 0.3)
            a.grid(axis='y', visible=False)
        plotting.caption(fig, f'{target}. 기존 원단 1,678개(MASTER 52개), 기존 공통 Outer 5-Fold. 회색 = 기존 조합(같은 Fold에서 다시 계산), 색 = Phase 2 P1. '
                              'P1 행은 배치별 White 반사율 입력(열 선택은 LightGBM 후보 2 입력). 점선 = 기존 최고.')
        plotting.save_all(fig, OUT / f'fig_p1_comparison__{target}.png', rows.assign(label=names))


if __name__ == '__main__':
    main()
