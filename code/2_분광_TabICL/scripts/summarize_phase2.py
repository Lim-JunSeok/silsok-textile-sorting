"""Phase 2 P0 결과 정리. 입력: reports/phase2/<stage>/cache, 출력: reports/phase2/PHASE2_*.csv 와 그림.

비교 대상(arm)마다 Outer 5-Fold 예측을 이어 붙여 지표를 계산한다. Fold가 다 끝나지 않은 조합은 표에 넣지 않고 incomplete.csv에 남긴다.

  PHASE2_MODEL_COMPARISON.csv  Accuracy, Macro P/R/F1, Balanced Accuracy, 최저 클래스 재현율, MASTER 균등 가중 지표, MASTER Bootstrap 95% 구간,
                               기준(arm=none 또는 fixed) 대비 Macro F1 차이와 그 구간, 섭동 지표, 재측정·의류(탐색적), Coverage·Selective Accuracy
  PHASE2_CLASS_METRICS.csv     클래스별 Precision·Recall·F1
  PHASE2_CONFUSION.csv         혼동행렬(긴 형식)
  PHASE2_ROBUSTNESS.csv        섭동 종류별 Prediction Flip Rate, Perturbed Macro F1, 성능 유지율
  PHASE2_AUG_SELECTION.csv     E-028: Fold별로 Inner CV가 고른 증강 설정
  PHASE2_GARMENTS.csv          의류 14벌의 의류별 예측(탐색적. 시험용 8벌은 이미 관찰된 의류이며 독립 최종 테스트가 아니다)

의류·재측정 수치는 선택에 쓰지 않은 탐색적 기록이다. 의류 예측은 Outer Fold 모델 5개의 조각별 확률을 평균한 뒤 의류 안에서 다시 평균한다.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from silsok import external, phase2 as p2

OUT = p2.OUT
N_BOOT = 1000
STAGES = ('p0_1', 'p0_2b', 'p0_2c_outer', 'p0_3')
EXPERIMENT = {'p0_1': 'E-028', 'p0_2b': 'E-029', 'p0_2c_outer': 'E-029', 'p0_3': 'E-030'}
REFERENCE_ARM = {'p0_1': 'none', 'p0_2b': 'fixed', 'p0_2c_outer': None, 'p0_3': 'none'}
COVERAGE = 0.8


def load_units(stage: str) -> list[tuple[dict, dict]]:
    out = []
    for j in sorted((OUT / stage / 'cache').glob('*.json')):
        meta = json.loads(j.read_text(encoding='utf-8'))
        with np.load(j.with_suffix('.npz')) as z:
            out.append((meta, {key: z[key] for key in z.files}))
    return out


def prf(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """혼동행렬(…, C, C)에서 클래스별 Precision, Recall, F1."""
    tp = np.diagonal(conf, axis1=-2, axis2=-1).astype(float)
    pred_n, true_n = conf.sum(axis=-2), conf.sum(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = np.where(pred_n > 0, tp / pred_n, 0.0)
        r = np.where(true_n > 0, tp / true_n, 0.0)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return p, r, f


def group_conf(y, pred, gidx, n_groups, n_cls) -> np.ndarray:
    c = np.zeros((n_groups, n_cls, n_cls))
    np.add.at(c, (gidx, y, pred), 1)
    return c


class Frame:
    """한 목표의 정답·그룹과 Bootstrap 표본(MASTER를 정답 클래스별로 복원 추출). 모든 비교 대상이 같은 표본을 쓴다."""

    def __init__(self, target: str):
        self.ctx = p2.Context(target)
        c = self.ctx
        self.y, self.n_cls, self.classes = c.y, c.n_cls, c.classes
        self.groups, self.gidx = np.unique(c.data.groups, return_inverse=True)
        self.w_master = 1.0 / np.bincount(self.gidx)[self.gidx]
        cls_of_group = np.array([self.y[self.gidx == g][0] for g in range(len(self.groups))])
        rng = np.random.default_rng(0)
        self.boot = np.zeros((N_BOOT, len(self.groups)))
        for b in range(N_BOOT):
            for k in range(self.n_cls):
                gs = np.flatnonzero(cls_of_group == k)
                np.add.at(self.boot[b], rng.choice(gs, size=len(gs), replace=True), 1)
        split = p2.garment_split()
        g = c.gar
        self.gar_gid = g['group_id'].to_numpy()
        self.gar_y = np.array([self.classes.index(v) for v in g[f'label_{target}']])
        self.gar_role = np.where(np.isin(self.gar_gid, split['adapt']), 'adapt', 'test')
        self.rep_y = self.y[c.rep_row]

    def boot_f1(self, pred) -> np.ndarray:
        gc = group_conf(self.y, pred, self.gidx, len(self.groups), self.n_cls)
        return prf(np.einsum('bg,gij->bij', self.boot, gc))[2].mean(axis=-1)

    def metrics(self, pred, weights=None) -> dict:
        conf = np.zeros((self.n_cls, self.n_cls))
        np.add.at(conf, (self.y, pred), 1.0 if weights is None else weights)
        p, r, f = prf(conf)
        return {'accuracy': float(np.trace(conf) / conf.sum()), 'macro_precision': float(p.mean()), 'macro_recall': float(r.mean()),
                'macro_f1': float(f.mean()), 'balanced_accuracy': float(r.mean()), 'worst_class_recall': float(r.min()),
                'worst_class': self.classes[int(r.argmin())], '_p': p, '_r': r, '_f': f, '_conf': conf}


def assemble(units: list[tuple[dict, dict]], arm_of, frame: Frame) -> dict | None:
    """Fold 5개의 결과를 이어 붙인다. arm_of(meta) -> 그 Fold에서 쓸 arm 이름."""
    if sorted(m['k'] for m, _ in units) != [0, 1, 2, 3, 4]:
        return None
    n = len(frame.y)
    P = np.full((n, frame.n_cls), np.nan, dtype=np.float32)
    names = units[0][1]['stress_names'].tolist()
    stress = np.full((len(names), n), -1, dtype=np.int8)
    P_gar, rep_idx, P_rep = [], [], []
    for meta, z in units:
        arm = arm_of(meta)
        if f'{arm}__P_clean' not in z:
            return None
        rows = z['test_rows']
        P[rows], stress[:, rows] = z[f'{arm}__P_clean'], z[f'{arm}__pred_stress']
        P_gar.append(z[f'{arm}__P_gar'])
        rep_idx.append(z['rep_index']); P_rep.append(z[f'{arm}__P_rep'])
    assert not np.isnan(P).any() and (stress >= 0).all()
    rep_idx = np.concatenate(rep_idx)
    P_rep_all = np.zeros((len(frame.rep_y), frame.n_cls), dtype=np.float32)
    P_rep_all[rep_idx] = np.vstack(P_rep)
    assert sorted(rep_idx.tolist()) == list(range(len(frame.rep_y)))
    return {'P': P, 'pred': P.argmax(axis=1), 'stress': stress, 'stress_names': names, 'P_gar': np.mean(P_gar, axis=0), 'P_rep': P_rep_all}


def describe(frame: Frame, a: dict, ref: dict | None) -> tuple[dict, list[dict], dict]:
    y, pred = frame.y, a['pred']
    m = frame.metrics(pred)
    mw = frame.metrics(pred, frame.w_master)
    boot = frame.boot_f1(pred)
    row = {key: v for key, v in m.items() if not key.startswith('_')}
    row.update({'macro_f1_ci_low': float(np.quantile(boot, 0.025)), 'macro_f1_ci_high': float(np.quantile(boot, 0.975)),
                'master_weighted_macro_f1': mw['macro_f1'], 'master_weighted_accuracy': mw['accuracy'],
                'master_weighted_worst_class_recall': mw['worst_class_recall']})
    if ref is not None:
        d = boot - frame.boot_f1(ref['pred'])
        row.update({'delta_macro_f1_vs_reference': m['macro_f1'] - frame.metrics(ref['pred'])['macro_f1'],
                    'delta_ci_low': float(np.quantile(d, 0.025)), 'delta_ci_high': float(np.quantile(d, 0.975))})
    # 섭동
    kinds = sorted({n.split('#')[0] for n in a['stress_names']})
    rob, f1s, flips = [], [], []
    for kind in kinds:
        idx = [i for i, n in enumerate(a['stress_names']) if n.startswith(kind + '#')]
        f1 = float(np.mean([frame.metrics(a['stress'][i])['macro_f1'] for i in idx]))
        wr = float(np.mean([frame.metrics(a['stress'][i])['worst_class_recall'] for i in idx]))
        flip = float(np.mean([(a['stress'][i] != pred).mean() for i in idx]))
        rob.append({'stress': kind, 'draws': len(idx), 'prediction_flip_rate': flip, 'perturbed_macro_f1': f1,
                    'perturbed_worst_class_recall': wr, 'macro_f1_retention': f1 / max(m['macro_f1'], 1e-9)})
        f1s.append(f1); flips.append(flip)
    row.update({'prediction_flip_rate': float(np.mean(flips)), 'perturbed_macro_f1': float(np.mean(f1s)),
                'macro_f1_retention': float(np.mean(f1s)) / max(m['macro_f1'], 1e-9),
                **{f'flip_{r["stress"]}': r['prediction_flip_rate'] for r in rob},
                **{f'perturbed_macro_f1_{r["stress"]}': r['perturbed_macro_f1'] for r in rob}})
    # Coverage·Selective Accuracy: 확신도(최대 확률) 상위 80%만 판정했을 때의 정확도. 임계값을 고르지 않는다.
    conf = a['P'].max(axis=1)
    keep = np.argsort(-conf, kind='stable')[:int(round(COVERAGE * len(y)))]
    row.update({'coverage': COVERAGE, 'selective_accuracy': float((pred[keep] == y[keep]).mean())})
    # 재측정 10건(탐색적)
    row.update({'remeasured_correct_of_10': int((a['P_rep'].argmax(axis=1) == frame.rep_y).sum()),
                'original_correct_of_10': int((pred[frame.ctx.rep_row] == frame.rep_y).sum()),
                'remeasured_same_as_original_of_10': int((a['P_rep'].argmax(axis=1) == pred[frame.ctx.rep_row]).sum())})
    # 의류(탐색적)
    order, gp = external.garment_level(a['P_gar'], frame.gar_gid)
    gt = np.array([frame.gar_y[frame.gar_gid == g][0] for g in order])
    role = np.array([frame.gar_role[frame.gar_gid == g][0] for g in order])
    ok = gp.argmax(axis=1) == gt
    piece_ok = a['P_gar'].argmax(axis=1) == frame.gar_y
    row.update({'garments_correct_of_14': int(ok.sum()), 'garments_adapt_correct_of_6': int(ok[role == 'adapt'].sum()),
                'garments_test_correct_of_8': int(ok[role == 'test'].sum()), 'garment_pieces_correct_of_70': int(piece_ok.sum()),
                'garment_test_pieces_correct_of_40': int(piece_ok[frame.gar_role == 'test'].sum())})
    garments = {'order': order, 'pred': [frame.classes[i] for i in gp.argmax(axis=1)], 'truth': [frame.classes[i] for i in gt],
                'role': role.tolist(), 'p_true': gp[np.arange(len(order)), gt].tolist()}
    return {**row, '_m': m}, rob, garments


def main() -> None:
    frames = {}
    comp, cls_rows, conf_rows, rob_rows, gar_rows, sel_rows, incomplete = [], [], [], [], [], [], []
    for stage in STAGES:
        units = load_units(stage)
        if not units:
            continue
        keys = sorted({(m['target'], m.get('model', '(Fold별 선택)'), m.get('feature', '(Fold별 선택)')) for m, _ in units})
        for target, model, feature in keys:
            us = [(m, z) for m, z in units if m['target'] == target and m.get('model', '(Fold별 선택)') == model
                  and m.get('feature', '(Fold별 선택)') == feature]
            frame = frames.get(target) or frames.setdefault(target, Frame(target))
            arms = list(dict.fromkeys(a for m, _ in us for a in m['arms']))
            getters = {a: (lambda meta, a=a: a) for a in arms}
            if stage == 'p0_1':
                getters['inner_selected'] = lambda meta: meta['overall_selected_kind']
                for m, _ in us:
                    row = {'target': target, 'model': model, 'feature': feature, 'outer_fold': m['k'],
                           'overall_selected': m['overall_selected_config']}
                    row.update({f'best_{kind}': cfg for kind, cfg in m['selected_config'].items()})
                    tab = {t['config']: t for t in m['inner_table']}
                    row.update({'inner_score_none': tab['none']['score'], 'inner_score_selected': tab[m['overall_selected_config']]['score'],
                                'inner_clean_none': tab['none']['inner_clean'], 'inner_clean_selected': tab[m['overall_selected_config']]['inner_clean'],
                                'inner_perturbed_none': tab['none']['inner_perturbed'],
                                'inner_perturbed_selected': tab[m['overall_selected_config']]['inner_perturbed']})
                    sel_rows.append(row)
            done = {a: assemble(us, g, frame) for a, g in getters.items()}
            for a in [a for a, v in done.items() if v is None]:      # Fold가 모자란 비교 대상은 표에 넣지 않는다
                incomplete.append({'stage': stage, 'target': target, 'model': model, 'feature': feature, 'arm': a,
                                   'folds_with_arm': sum(f'{getters[a](m)}__P_clean' in z for m, z in us)})
                done.pop(a)
            if not done:
                continue
            ref = done.get(REFERENCE_ARM[stage]) if REFERENCE_ARM[stage] else None
            for arm, a in done.items():
                row, rob, gar = describe(frame, a, None if a is ref else ref)
                m = row.pop('_m')
                head = {'experiment_id': EXPERIMENT[stage], 'stage': stage, 'target': target, 'model': model, 'feature': feature, 'arm': arm,
                        'n_samples': len(frame.y), 'n_masters': len(frame.groups)}
                if stage == 'p0_2c_outer':
                    head['feature'] = ' / '.join(f"k{mm['k']}:{mm['selection'][arm]['model']}+{mm['selection'][arm]['feature']}" for mm, _ in sorted(us, key=lambda u: u[0]['k']))
                comp.append({**head, **row})
                for i, c in enumerate(frame.classes):
                    cls_rows.append({**head, 'class': c, 'precision': m['_p'][i], 'recall': m['_r'][i], 'f1': m['_f'][i],
                                     'n_true': int(m['_conf'][i].sum())})
                    conf_rows += [{**head, 'true': c, 'predicted': frame.classes[j], 'count': int(m['_conf'][i, j])}
                                  for j in range(frame.n_cls)]
                rob_rows += [{**head, **r} for r in rob]
                gar_rows += [{**head, 'garment': g, 'role': gar['role'][i], 'truth': gar['truth'][i], 'predicted': gar['pred'][i],
                              'p_true': gar['p_true'][i]} for i, g in enumerate(gar['order'])]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (('PHASE2_MODEL_COMPARISON', comp), ('PHASE2_CLASS_METRICS', cls_rows), ('PHASE2_CONFUSION', conf_rows),
                       ('PHASE2_ROBUSTNESS', rob_rows), ('PHASE2_GARMENTS', gar_rows), ('PHASE2_AUG_SELECTION', sel_rows),
                       ('incomplete', incomplete)):
        pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.6g')
    failed = [p for s in ('p0_1', 'p0_2b', 'p0_2c_inner', 'p0_2c_outer', 'p0_3') if (p := OUT / s / 'failed.csv').exists()]
    print(f'비교 대상 {len(comp)}행, 미완료 조합 {len(incomplete)}개, 실패 기록 파일 {len(failed)}개')
    if comp:
        figures(pd.DataFrame(comp))


def figures(comp: pd.DataFrame) -> None:
    """Before/After: 증강 없음(A) 대 Inner CV가 고른 증강. 실행된 결과만 그린다."""
    from silsok import plotting
    d = comp[(comp['stage'] == 'p0_1') & comp['arm'].isin(['none', 'inner_selected'])]
    if d.empty:
        return
    plotting.setup()
    plt = plotting.plt
    for target in sorted(d['target'].unique()):
        t = d[d['target'] == target]
        pairs = sorted({(m, f) for m, f in zip(t['model'], t['feature'])}, key=lambda p: (p[1], p[0]))
        labels = [f'{p2.MODEL_NAME.get(m, m)}\n{f}' for m, f in pairs]
        fig, axes = plotting.new_figure(11.5, 0.55 * len(pairs) + 2.2, ncols=3, sharey=True)
        panels = (('macro_f1', '정상 입력 Macro F1'), ('perturbed_macro_f1', '섭동 입력 Macro F1(4종 평균)'), ('prediction_flip_rate', '예측이 바뀐 비율'))
        ypos = np.arange(len(pairs))[::-1]
        for ax, (col, title) in zip(axes, panels):
            for arm, color, name in (('none', plotting.INK2, '기존(증강 없음)'), ('inner_selected', plotting.SERIES[0], 'Phase 2(Inner CV가 고른 증강)')):
                v = [t[(t['model'] == m) & (t['feature'] == f) & (t['arm'] == arm)][col].iloc[0] for m, f in pairs]
                ax.scatter(v, ypos, s=42, color=color, label=name, zorder=3, edgecolor='white', linewidth=1.2)
                for x, yy in zip(v, ypos):
                    ax.annotate(f'{x:.3f}', (x, yy), textcoords='offset points', xytext=(0, 7 if arm == 'inner_selected' else -13),
                                ha='center', fontsize=7.5, color=plotting.INK)
            before = [t[(t['model'] == m) & (t['feature'] == f) & (t['arm'] == 'none')][col].iloc[0] for m, f in pairs]
            after = [t[(t['model'] == m) & (t['feature'] == f) & (t['arm'] == 'inner_selected')][col].iloc[0] for m, f in pairs]
            ax.hlines(ypos, before, after, color=plotting.AXIS, linewidth=2, zorder=2)
            ax.set_title(title)
            ax.set_yticks(ypos, labels)
            ax.set_ylim(-0.7, len(pairs) - 0.3)
            ax.grid(axis='y', visible=False)
        axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1.08), ncol=2)
        plotting.caption(fig, f'E-028, {target}. 기존 원단 1,678개(MASTER 52개), 기존 공통 Outer 5-Fold. 섭동은 평가 행에만 건 합성 변화이며 실제 재측정이 아니다. '
                              '증강 설정은 Fold마다 Inner 3-Fold로 골랐다.')
        plotting.save_all(fig, OUT / f'fig_before_after_augmentation__{target}.png', t)


if __name__ == '__main__':
    main()
