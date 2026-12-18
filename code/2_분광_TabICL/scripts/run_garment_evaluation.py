"""E-014 실제 의류 14벌 외부 평가 확정(라벨 버전 L2: G1~G5 면, G6~G10 폴리 = 사용자 확인, G11~G14 면·폴리).

새로 학습하지 않는다. E-011에서 저장한 고정 원단 모델의 의류 확률(reports/frozen_models_v2_cache/, 모델 15종)을 그대로 읽어
확정 라벨로 다시 집계한다. Dummy(16번째 후보)는 같은 방식(Outer Fold 5개 모델)으로 이 스크립트에서 계산해 cache_dummy/에 둔다.

집계 규칙(D-040): 조각의 확률 = 다섯 Outer Fold 모델의 확률 평균. 의류 한 벌의 확률 = 그 벌의 조각 5개 확률의 평균. 예측 = 가장 큰 확률.
확률을 내지 않는 모델(SVM)은 Fold별 예측을 one-hot으로 바꿔 평균한다(득표율).

평가 단위를 섞지 않는다: 조각 70개(의류 14벌에서 5개씩, 서로 독립이 아님) / 의류 14벌.
소분류는 의류에 3개 클래스(면, 폴리, 면·폴리)만 있다. '있는 클래스 기준' 지표와 '학습 클래스 5개 기준' 지표를 따로 낸다.
이 결과로 모델을 고치거나 고르지 않는다. 의류는 E-011·E-012에서 이미 일부 관찰돼 완전히 새로운 독립 테스트가 아니다.

산출물: reports/garment_external_v3/
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from silsok import config, external, plotting
from silsok.experiment import git_commit
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'garment_external_v3'
CACHE = config.REPORTS_DIR / 'frozen_models_v2_cache'
TARGETS, WHITES = ('major3', 'minor5'), ('per_batch', 'common')
PROTO_SPLIT = {'adapt': ['G1', 'G2', 'G6', 'G9', 'G11', 'G13'], 'test': ['G3', 'G4', 'G5', 'G7', 'G8', 'G10', 'G12', 'G14']}
GKEY = lambda g: (len(g), g)  # noqa: E731


def dummy_records() -> list[dict]:
    d = OUT / 'cache_dummy'
    d.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).parent))
    from run_frozen_models import run_one
    out = []
    for white in WHITES:
        for target in TARGETS:
            p = d / f'dummy__{target}__{white}.json'
            if not p.exists():
                external.write_json(p, run_one('dummy', target, white, 'cpu'))
            out.append(json.loads(p.read_text(encoding='utf-8')))
    return out


def unit_metrics(y, pred, classes) -> dict:
    """y, pred: 문자열 라벨. 있는 클래스 기준과 학습 클래스 전체 기준을 함께 낸다."""
    present = [c for c in classes if c in set(y)]
    out = {'n': int(len(y)), 'n_correct': int((pred == y).sum()), 'accuracy': float((pred == y).mean()), 'classes_present': '|'.join(present)}
    for name, labels in (('present', present), ('all_training', list(classes))):
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average='macro', zero_division=0)
        out[f'macro_precision_{name}_classes'], out[f'macro_recall_{name}_classes'], out[f'macro_f1_{name}_classes'] = float(p), float(r), float(f)
    out['balanced_accuracy_present_classes'] = out['macro_recall_present_classes']
    out['weighted_f1'] = float(precision_recall_fscore_support(y, pred, labels=present, average='weighted', zero_division=0)[2])
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(classes), average=None, zero_division=0)
    for i, c in enumerate(classes):
        out[f'precision__{c}'], out[f'recall__{c}'], out[f'f1__{c}'], out[f'support__{c}'] = float(p[i]), float(r[i]), float(f[i]), int(s[i])
    return out


def fleiss_kappa(table: np.ndarray) -> float:
    """table: (대상 수, 범주 수), 각 칸은 그 범주를 고른 모델 수."""
    n = table.sum(axis=1)[0]
    p_j = table.sum(axis=0) / table.sum()
    P_i = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    pe = float((p_j ** 2).sum())
    return float((P_i.mean() - pe) / (1 - pe)) if pe < 1 else float('nan')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    order = {m: i for i, m in enumerate(MODELS)}
    recs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(CACHE.glob('*.json'))] + dummy_records()
    recs.sort(key=lambda r: (WHITES.index(r['white']), TARGETS.index(r['target']), order[r['model']]))
    gar = external.load_garments('L2')
    external.require_confirmed(gar, 'E-014 의류 외부 평가 확정')
    assert all(r['garment_sample_id'] == gar['sample_id'].tolist() for r in recs)
    gid = gar['group_id'].to_numpy()
    role = external.assign_roles(gar, PROTO_SPLIT['adapt'], PROTO_SPLIT['test'])
    g_order = sorted(set(gid), key=GKEY)
    g_role = {g: role[gid == g][0] for g in g_order}
    scopes = {'all_14_garments': lambda g: True, 'test_8_garments': lambda g: g_role[g] == config.ROLE_GARMENT_TEST,
              'adapt_6_garments': lambda g: g_role[g] == config.ROLE_GARMENT_ADAPT}

    piece_rows, garment_rows, metric_rows, conf_rows = [], [], [], []
    for r in recs:
        cls = r['classes']
        y = gar[f"label_{r['target']}"].to_numpy()
        pf = np.array(r['garment_proba_by_fold'])                     # (5, 70, C)
        proba = pf.mean(axis=0)
        pred = np.array(cls)[proba.argmax(axis=1)]
        fold_pred = np.array(cls)[pf.argmax(axis=2)]
        base = {'white': r['white'], 'target': r['target'], 'model': r['model'], 'model_name': r['model_name'], 'has_proba': r['has_proba']}
        for i in range(len(gar)):
            piece_rows.append({**base, 'sample_id': gar['sample_id'][i], 'group_id': gid[i], 'garment_role': role[i], 'label': y[i], 'pred': pred[i],
                               'correct': pred[i] == y[i], 'confidence': float(proba[i].max()),
                               'folds_agreeing_with_ensemble': int((fold_pred[:, i] == pred[i]).sum()),
                               **{f'proba_{c}': proba[i, j] for j, c in enumerate(cls)}})
        _, g_proba = external.garment_level(proba, gid)
        g_pred = np.array(cls)[g_proba.argmax(axis=1)]
        g_true = np.array([y[gid == g][0] for g in g_order])
        for j, g in enumerate(g_order):
            pp_ = pred[gid == g]
            vals, counts = np.unique(pp_, return_counts=True)
            garment_rows.append({**base, 'group_id': g, 'garment_role': g_role[g], 'label': g_true[j], 'pred': g_pred[j], 'correct': g_pred[j] == g_true[j],
                                 'confidence': float(g_proba[j].max()), 'p_true': float(g_proba[j][cls.index(g_true[j])]),
                                 'pieces_correct': int((pp_ == g_true[j]).sum()), 'pieces_agreeing_with_garment_pred': int((pp_ == g_pred[j]).sum()),
                                 'distinct_piece_predictions': int(len(vals)), 'piece_predictions': '|'.join(f'{v}:{c}' for v, c in zip(vals, counts)),
                                 **{f'proba_{c}': g_proba[j, k] for k, c in enumerate(cls)}})
        for scope, keep in scopes.items():
            mg = np.array([keep(g) for g in g_order])
            mp = np.array([keep(g) for g in gid])
            for unit, yt, yp in (('piece', y[mp], pred[mp]), ('garment', g_true[mg], g_pred[mg])):
                metric_rows.append({**base, 'scope': scope, 'unit': unit, **unit_metrics(yt, yp, cls)})
                if scope == 'all_14_garments':
                    cm = confusion_matrix(yt, yp, labels=cls)
                    conf_rows += [{**base, 'unit': unit, 'true': cls[a], 'pred': cls[b], 'count': int(cm[a, b])} for a in range(len(cls)) for b in range(len(cls))]

    pieces, garments, metrics = pd.DataFrame(piece_rows), pd.DataFrame(garment_rows), pd.DataFrame(metric_rows)
    pieces.to_csv(OUT / 'piece_predictions.csv', index=False, encoding='utf-8-sig')
    garments.to_csv(OUT / 'garment_predictions.csv', index=False, encoding='utf-8-sig')
    metrics.to_csv(OUT / 'metrics_by_model.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(conf_rows).to_csv(OUT / 'confusion_long.csv', index=False, encoding='utf-8-sig')

    real = garments[garments['model'] != 'dummy']
    n_models = real['model'].nunique()
    key = ['white', 'target']
    # 요약: 모델 15종(Dummy 제외)의 분포
    summ = (metrics[metrics['model'] != 'dummy'].groupby(key + ['scope', 'unit'], sort=False)
            .agg(n=('n', 'first'), models=('model', 'size'), correct_mean=('n_correct', 'mean'), correct_min=('n_correct', 'min'),
                 correct_max=('n_correct', 'max'), accuracy_mean=('accuracy', 'mean'),
                 macro_f1_present_mean=('macro_f1_present_classes', 'mean'), macro_f1_all_training_mean=('macro_f1_all_training_classes', 'mean'),
                 balanced_accuracy_present_mean=('balanced_accuracy_present_classes', 'mean')).reset_index())
    summ.to_csv(OUT / 'summary_across_models.csv', index=False, encoding='utf-8-sig')
    # 의류별: 몇 개 모델이 맞혔나, 어떤 클래스로 불렸나
    by_g = real.groupby(key + ['group_id', 'label', 'garment_role'], sort=False).agg(
        models_correct=('correct', 'sum'), mean_p_true=('p_true', 'mean'), mean_pieces_correct=('pieces_correct', 'mean'),
        mean_distinct_piece_predictions=('distinct_piece_predictions', 'mean'),
        unanimous_pieces_models=('pieces_agreeing_with_garment_pred', lambda v: int((v == 5).sum()))).reset_index()
    votes = real.groupby(key + ['group_id', 'pred']).size().unstack(fill_value=0)
    votes.columns = [f'models_pred__{c}' for c in votes.columns]
    by_g = by_g.merge(votes.reset_index(), on=key + ['group_id'], how='left').assign(n_models=n_models)
    by_g.to_csv(OUT / 'by_garment.csv', index=False, encoding='utf-8-sig')
    # 정답 클래스별 대표 오분류(의류 단위, 모델 15종 합계)
    mis = real.groupby(key + ['label', 'pred']).size().rename('garment_model_pairs').reset_index()
    mis['share_within_true_class'] = mis['garment_model_pairs'] / mis.groupby(key + ['label'])['garment_model_pairs'].transform('sum')
    mis.to_csv(OUT / 'misclassification_by_true_class.csv', index=False, encoding='utf-8-sig')
    # 같은 의류 안 예측 변동
    within = real.groupby(key + ['model'], sort=False).agg(
        garments_all_5_pieces_same=('distinct_piece_predictions', lambda v: int((v == 1).sum())),
        mean_distinct_piece_predictions=('distinct_piece_predictions', 'mean'),
        mean_pieces_agreeing_with_garment_pred=('pieces_agreeing_with_garment_pred', 'mean')).reset_index()
    within.to_csv(OUT / 'within_garment_variability.csv', index=False, encoding='utf-8-sig')
    # 모델 간 일치도
    agree_rows = []
    for (w, t), d in real.groupby(key, sort=False):
        cls = list(config.TARGETS[t])
        for unit, frame, idc in (('garment', d, 'group_id'), ('piece', pieces[(pieces.white == w) & (pieces.target == t) & (pieces.model != 'dummy')], 'sample_id')):
            M = frame.pivot(index=idc, columns='model', values='pred')
            pair = [float((M[a] == M[b]).mean()) for a, b in combinations(M.columns, 2)]
            table = np.stack([(M == c).sum(axis=1).to_numpy() for c in cls], axis=1)
            agree_rows.append({'white': w, 'target': t, 'unit': unit, 'n_items': len(M), 'n_models': M.shape[1],
                               'mean_pairwise_agreement': float(np.mean(pair)), 'min_pairwise_agreement': float(np.min(pair)),
                               'fleiss_kappa': fleiss_kappa(table), 'items_unanimous': int((table.max(axis=1) == M.shape[1]).sum()),
                               'items_majority_correct': int((M.mode(axis=1)[0].to_numpy() == frame.drop_duplicates(idc).set_index(idc).loc[M.index, 'label'].to_numpy()).sum())})
    pd.DataFrame(agree_rows).to_csv(OUT / 'inter_model_agreement.csv', index=False, encoding='utf-8-sig')
    # 신뢰도 사례(확률을 내는 모델만)
    pr = real[real['has_proba']]
    cols = key + ['model', 'group_id', 'garment_role', 'label', 'pred', 'correct', 'confidence', 'p_true', 'piece_predictions']
    pr[(~pr['correct']) & (pr['confidence'] >= 0.9)][cols].sort_values('confidence', ascending=False).to_csv(OUT / 'high_confidence_errors.csv', index=False, encoding='utf-8-sig')
    pr[pr['confidence'] < 0.5][cols].sort_values('confidence').to_csv(OUT / 'low_confidence_cases.csv', index=False, encoding='utf-8-sig')
    conf_summary = pr.groupby(key, sort=False).apply(lambda d: pd.Series({
        'garment_model_pairs': len(d), 'errors': int((~d['correct']).sum()),
        'errors_with_confidence_ge_0.9': int(((~d['correct']) & (d['confidence'] >= 0.9)).sum()),
        'cases_with_confidence_lt_0.5': int((d['confidence'] < 0.5).sum()),
        'mean_confidence_when_correct': float(d.loc[d['correct'], 'confidence'].mean()) if d['correct'].any() else np.nan,
        'mean_confidence_when_wrong': float(d.loc[~d['correct'], 'confidence'].mean()) if (~d['correct']).any() else np.nan}), include_groups=False).reset_index()
    conf_summary.to_csv(OUT / 'confidence_summary.csv', index=False, encoding='utf-8-sig')

    external.write_json(OUT / 'summary.json', {
        'experiment_id': 'E-014', 'garment_label_version': 'L2',
        'label_source': {g: s for g, s in gar.groupby('group_id')['label_source'].first().items()},
        'aggregation_rule': '조각 확률 = Outer Fold 5개 모델의 평균. 의류 확률 = 조각 5개의 평균(D-040).',
        'n_models': int(n_models), 'models_with_proba': sorted(pr['model'].unique(), key=order.get), 'dummy_included_separately': True,
        'source_cache': f'reports/{CACHE.name} (E-011에서 만든 확률. 새로 학습하지 않음)', 'git_commit': git_commit(),
        'garment_roles': {g: g_role[g] for g in g_order},
        'not_an_independent_test': '의류 14벌의 예측은 E-011(15종)·E-012(잠정)에서 이미 관찰됐다. 새 독립 최종 테스트에는 추가 의류가 필요하다.',
        'limits': ['의류는 모두 흰색이고 5차 Calibration 하나에서 측정됐다. 배치 효과와 의류라는 대상의 효과가 겹친다.',
                   'G1~G10의 소재는 사용자 확인이며 혼용률은 확인되지 않았다. 케어라벨 사진·성분 분석을 직접 검증한 것이 아니다.',
                   '의류 14벌(면 5, 폴리 5, 면·폴리 4)이라 한 벌이 7%포인트다.']})
    figures(garments, metrics, g_order, g_role)
    pd.set_option('display.width', 250)
    print(summ.round(3).to_string(index=False))
    print(by_g[key + ['group_id', 'label', 'models_correct', 'mean_p_true']].round(2).to_string(index=False))


def figures(garments, metrics, g_order, g_role) -> None:
    from matplotlib.patches import Patch, Rectangle
    plotting.setup()
    names = {k: MODELS[k].name for k in MODELS}
    models = [m for m in MODELS if m in set(garments['model'])]
    short = {'natural': '면', 'synthetic': '합성', 'blend': '혼방', 'cotton': '면', 'polyester': '폴리', 'cotton_polyester': '면·폴리'}
    for white in WHITES:
        fig, axes = plotting.new_figure(11.5, 6.0, ncols=2)
        for ax, target in zip(axes, TARGETS):
            d = garments[(garments.white == white) & (garments.target == target)]
            cls = list(config.TARGETS[target])
            P, T = d.pivot(index='model', columns='group_id', values='pred').loc[models, g_order], d.drop_duplicates('group_id').set_index('group_id').loc[g_order, 'label']
            for i, m in enumerate(models):
                for j, g in enumerate(g_order):
                    ax.add_patch(Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, color=plotting.CLASS_COLOR[P.loc[m, g]], lw=0))
                    if P.loc[m, g] != T[g]:
                        ax.text(j, i, 'x', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
            ax.set_xlim(-0.6, len(g_order) - 0.4); ax.set_ylim(len(models) - 0.5, -0.5); ax.grid(False)
            ax.set_xticks(range(len(g_order)), [f"{g}\n{short[T[g]]}\n{'시험' if g_role[g] == config.ROLE_GARMENT_TEST else '추가'}" for g in g_order], fontsize=6.5)
            ax.set_yticks(range(len(models)), [names[m] for m in models], fontsize=8)
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'}: 의류 단위 예측", fontsize=10, pad=24)
            ax.legend(handles=[Patch(color=plotting.CLASS_COLOR[c], label=plotting.CLASS_KO[c]) for c in cls], loc='lower left',
                      bbox_to_anchor=(0, 1.0), ncol=len(cls), fontsize=7.5, borderaxespad=0.2, columnspacing=1.0, handlelength=1.2)
        plotting.caption(fig, '칸의 색은 원단만 학습한 고정 모델의 의류 한 벌 예측(조각 5개·Outer Fold 5개 모델의 확률 평균). x는 라벨과 다른 칸.\n'
                              '가로축: 의류 ID / 라벨(G1~G10은 사용자 확인 소재, G11~G14는 사용자 제공 혼용률) / 추가 학습 실험에서의 역할.\n'
                              f"White: {'배치별(의류는 5차 White)' if white == 'per_batch' else '공통(1~4차 평균)'}. 의류는 모두 흰색, 5차 배치 하나. 이 결과로 모델을 고르지 않는다.")
        plotting.save_all(fig, OUT / f'fig_garment_predictions_{white}.png',
                          garments[garments.white == white][['white', 'target', 'model', 'group_id', 'garment_role', 'label', 'pred', 'correct', 'confidence']])
    # 모델별 맞힌 벌 수(14벌)
    m = metrics[(metrics.scope == 'all_14_garments') & (metrics.unit == 'garment')]
    fig, axes = plotting.new_figure(11.0, 5.6, ncols=2, sharey=True)
    for ax, target in zip(axes, TARGETS):
        y = np.arange(len(models))
        for k, white in enumerate(WHITES):
            v = m[(m.target == target) & (m.white == white)].set_index('model').loc[models, 'n_correct'].to_numpy()
            ax.barh(y + (k - 0.5) * 0.38, v, height=0.36, color=plotting.SERIES[k], label='배치별 White' if white == 'per_batch' else '공통 White')
            for yy, val in zip(y + (k - 0.5) * 0.38, v):
                ax.text(val + 0.15, yy, f'{int(val)}', va='center', fontsize=7, color=plotting.INK2)
        ax.set_yticks(y, [names[mm] for mm in models], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 15)
        ax.set_xlabel('맞힌 의류 수 (14벌 중)')
        ax.set_title('대분류 3종' if target == 'major3' else '소분류 5종', fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.06), ncol=2, frameon=False, fontsize=9)
    plotting.caption(fig, '원단 1,678개만 학습한 고정 모델을 실제 의류 14벌(면 5, 폴리 5, 면·폴리 4)에 적용. 한 벌 = 7%포인트.\n'
                          'Dummy는 학습 원단의 최빈 클래스만 낸다. 의류는 모두 흰색이고 새 Calibration(5차) 하나에서 측정됐다.')
    plotting.save_all(fig, OUT / 'fig_garments_correct_by_model.png', m[['white', 'target', 'model', 'model_name', 'n', 'n_correct', 'accuracy',
                                                                        'macro_f1_present_classes', 'macro_f1_all_training_classes']])


if __name__ == '__main__':
    main()
