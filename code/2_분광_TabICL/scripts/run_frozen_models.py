"""기존 원단 모델을 고정한 채 새 Calibration 배치(5차)의 스펙트럼에 적용한다.

E-010 재현성 원단 10개: 그 원단의 MASTER가 학습에 들어가지 않은 Outer Fold 모델에 기존 스펙트럼과 재측정 스펙트럼을 넣어
      예측과 확률이 어떻게 달라지는지 본다. 산출물: reports/reproducibility_models_v2/
E-011 실제 의류 70개(14벌): 다섯 Outer Fold 모델의 확률을 평균해 예측한다(의류는 어느 Fold의 학습에도 없다).
      산출물: reports/garment_external_v2/

"고정"의 뜻: Nested CV가 Outer Fold마다 기록한 신호 조합·하이퍼파라미터·시드를 그대로 써서 같은 학습 행으로 다시 적합한다.
설정을 다시 고르지 않고, 새 데이터는 적합·선택에 쓰지 않는다. 다시 적합한 모델이 Nested CV 때의 평가 예측을 재현하는지
Fold마다 확인해 함께 기록한다(GPU 모델은 비결정 연산 때문에 조금 다를 수 있다).

두 가지 모델군을 같은 방식으로 다룬다.
  per_batch : 배치별 White로 나눈 반사율로 학습한 모델(reports/nested_v1). 새 스펙트럼도 5차 White로 나눈 값.
  common    : 1~4차 평균 White로 나눈 반사율로 학습한 모델(reports/nested_v1_commonwhite). 새 스펙트럼도 같은 평균 White로 나눈 값.

의류 라벨: G11~G14(사용자 제공 혼용률)만 확정 평가다. G1~G10은 Excel 가정값이라 그 수치는 모두 '잠정'으로 표시한다.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from silsok import config, external, plotting
from silsok import preprocessing as pp
from silsok.experiment import git_commit
from silsok.interpret import fit_pipeline
from silsok.models import MODELS
from silsok.splits import outer_splits

OUT_R = config.REPORTS_DIR / 'reproducibility_models_v2'
OUT_G = config.REPORTS_DIR / 'garment_external_v2'
CACHE = config.REPORTS_DIR / 'frozen_models_v2_cache'
MODEL_KEYS = [k for k in MODELS if k != 'dummy']
TARGETS = ('major3', 'minor5')
WHITES = ('per_batch', 'common')


def run_one(model_key: str, target: str, white: str, device: str) -> dict | None:
    nested = external.fold_configs(model_key, target, white)
    if nested is None:
        return None
    spec = MODELS[model_key]
    data = external.fabric_data(target, white)
    stored = external.stored_predictions(model_key, target, white)
    assert (stored['sample_id'].to_numpy() == data.sample_id).all()
    rep, gar = external.load_reproducibility_checked(), external.load_garments()
    X_rep, X_gar = external.new_batch_inputs(rep, white), external.new_batch_inputs(gar, white)
    row_of = {s: i for i, s in enumerate(data.sample_id)}
    rep_row = np.array([row_of[s] for s in rep['sample_id']])
    n_cls = len(data.classes)
    dev = device if spec.gpu else 'cpu'
    seed = int(nested['seed'])
    agree, rep_rows, gar_proba, has_proba = [], [], [], True
    t0 = time.time()
    for cfg, (k, train, test) in zip(nested['folds'], outer_splits(data.groups, data.folds)):
        assert cfg['outer_fold'] == k
        signal = pp.parse_signal(cfg['signal'])
        assert not set(data.groups[train]) & set(rep['split_group_id'][data.outer_fold[rep_row] == k])
        pre, model = fit_pipeline(spec, cfg['params'], signal, data, train, seed, dev)
        basis = signal[0]
        pred_test, _, _ = external.predict_proba(pre, model, data.X[basis][test], n_cls)
        stored_test = np.array([data.classes.index(v) for v in stored['y_pred'].to_numpy()[test]])
        agree.append({'outer_fold': k, 'n_test': int(len(test)), 'signal': cfg['signal'],
                      'agreement_with_nested_predictions': float((pred_test == stored_test).mean())})
        # 재현성 원단: 이 Fold에서 빠져 있던 MASTER의 것만
        for i in np.flatnonzero(data.outer_fold[rep_row] == k):
            p_old, pr_old, hp = external.predict_proba(pre, model, data.X[basis][[rep_row[i]]], n_cls)
            p_new, pr_new, _ = external.predict_proba(pre, model, X_rep[basis][[i]], n_cls)
            has_proba &= hp
            rep_rows.append({'physical_id': rep['physical_id'][i], 'sample_id': rep['sample_id'][i], 'outer_fold': k,
                             'signal': cfg['signal'], 'y_true': data.y_label[rep_row[i]],
                             'pred_original': data.classes[p_old[0]], 'pred_remeasured': data.classes[p_new[0]],
                             'pred_original_stored_in_nested': stored['y_pred'].to_numpy()[rep_row[i]],
                             'proba_original': np.round(pr_old[0], 5).tolist(), 'proba_remeasured': np.round(pr_new[0], 5).tolist()})
        # 의류: 다섯 Fold 모델 모두 적용
        _, pr_g, _ = external.predict_proba(pre, model, X_gar[basis], n_cls)
        gar_proba.append(np.round(pr_g, 5).tolist())
    return {'model': model_key, 'model_name': spec.name, 'target': target, 'white': white, 'classes': data.classes,
            'device': dev, 'seed': seed, 'has_proba': bool(has_proba), 'fold_agreement': agree, 'reproducibility': rep_rows,
            'garment_sample_id': gar['sample_id'].tolist(), 'garment_proba_by_fold': gar_proba,
            'nested_git_commit': nested.get('git_commit'), 'nested_samples_content_sha256': nested.get('samples_content_sha256'),
            'seconds': round(time.time() - t0, 1), 'git_commit': git_commit()}


def _balanced_accuracy(y_true, y_pred) -> float:
    """기록된 라벨에 있는 클래스의 재현율 평균. 예측에만 나온 클래스는 분모에 넣지 않는다."""
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in sorted(set(y_true))]))


def collect() -> list[dict]:
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(CACHE.glob('*.json'))]


def summarize() -> None:
    recs = collect()
    if not recs:
        print('캐시가 비어 있다'); return
    OUT_R.mkdir(parents=True, exist_ok=True); OUT_G.mkdir(parents=True, exist_ok=True)
    gar = external.load_garments()
    scope = external.evaluation_scope(gar)
    order = {m: i for i, m in enumerate(MODEL_KEYS)}
    recs.sort(key=lambda r: (WHITES.index(r['white']), TARGETS.index(r['target']), order[r['model']]))

    agree = pd.DataFrame([{'model': r['model'], 'target': r['target'], 'white': r['white'], **a} for r in recs for a in r['fold_agreement']])
    agree.to_csv(OUT_R / 'fold_refit_agreement.csv', index=False, encoding='utf-8-sig')

    # ---------------- E-010 ----------------
    rows = []
    for r in recs:
        cls = r['classes']
        for s in r['reproducibility']:
            t = cls.index(s['y_true'])
            po, pn = np.array(s['proba_original']), np.array(s['proba_remeasured'])
            rows.append({'model': r['model'], 'target': r['target'], 'white': r['white'], 'has_proba': r['has_proba'],
                         'physical_id': s['physical_id'], 'outer_fold': s['outer_fold'], 'signal': s['signal'], 'y_true': s['y_true'],
                         'pred_original': s['pred_original'], 'pred_remeasured': s['pred_remeasured'],
                         'refit_matches_nested': s['pred_original'] == s['pred_original_stored_in_nested'],
                         'prediction_changed': s['pred_original'] != s['pred_remeasured'],
                         'correct_original': s['pred_original'] == s['y_true'], 'correct_remeasured': s['pred_remeasured'] == s['y_true'],
                         'p_true_original': po[t], 'p_true_remeasured': pn[t], 'p_true_change': pn[t] - po[t],
                         'total_variation': 0.5 * float(np.abs(pn - po).sum()),
                         **{f'p_original_{c}': po[i] for i, c in enumerate(cls)}, **{f'p_remeasured_{c}': pn[i] for i, c in enumerate(cls)}})
    rp = pd.DataFrame(rows)
    rp.to_csv(OUT_R / 'predictions.csv', index=False, encoding='utf-8-sig')
    g = rp.groupby(['white', 'target', 'model'], sort=False)
    rs = g.agg(n=('physical_id', 'size'), refit_matches_nested=('refit_matches_nested', 'sum'), prediction_changed=('prediction_changed', 'sum'),
               correct_original=('correct_original', 'sum'), correct_remeasured=('correct_remeasured', 'sum'),
               mean_p_true_original=('p_true_original', 'mean'), mean_p_true_remeasured=('p_true_remeasured', 'mean'),
               mean_abs_p_true_change=('p_true_change', lambda v: float(np.abs(v).mean())), mean_total_variation=('total_variation', 'mean'),
               has_proba=('has_proba', 'first')).reset_index()
    rs.to_csv(OUT_R / 'summary_by_model.csv', index=False, encoding='utf-8-sig')
    by_sample = rp.groupby(['white', 'target', 'physical_id'], sort=False).agg(
        n_models=('model', 'size'), prediction_changed=('prediction_changed', 'sum'), correct_original=('correct_original', 'sum'),
        correct_remeasured=('correct_remeasured', 'sum'), mean_p_true_change=('p_true_change', 'mean')).reset_index()
    by_sample.to_csv(OUT_R / 'summary_by_sample.csv', index=False, encoding='utf-8-sig')

    # ---------------- E-011 ----------------
    piece_rows, summ = [], []
    groups = gar['group_id'].to_numpy()
    for r in recs:
        cls = r['classes']
        y = gar[f"label_{r['target']}"].to_numpy()
        pf = np.array(r['garment_proba_by_fold'])                      # (5, 70, C)
        proba = pf.mean(axis=0)
        pred = np.array(cls)[proba.argmax(axis=1)]
        fold_pred = np.array(cls)[pf.argmax(axis=2)]                   # (5, 70)
        for i in range(len(gar)):
            piece_rows.append({'model': r['model'], 'target': r['target'], 'white': r['white'], 'sample_id': gar['sample_id'][i],
                               'group_id': groups[i], 'label': y[i], 'label_status': gar['label_status'][i], 'evaluation_scope': scope[i],
                               'pred': pred[i], 'correct_vs_recorded_label': pred[i] == y[i],
                               'folds_agreeing_with_ensemble': int((fold_pred[:, i] == pred[i]).sum()),
                               **{f'proba_{c}': proba[i, j] for j, c in enumerate(cls)}})
        g_order, g_proba = external.garment_level(proba, groups)
        g_pred = np.array(cls)[g_proba.argmax(axis=1)]
        g_true = np.array([y[groups == gid][0] for gid in g_order])
        g_scope = np.array([scope[groups == gid][0] for gid in g_order])
        base = {'model': r['model'], 'target': r['target'], 'white': r['white']}
        for name, mp, mg in (('definitive_user_provided', scope == external.SCOPE_DEFINITIVE, g_scope == external.SCOPE_DEFINITIVE),
                             ('provisional_assumed_only', scope == external.SCOPE_PROVISIONAL, g_scope == external.SCOPE_PROVISIONAL),
                             ('provisional_all_garments', np.ones(len(y), bool), np.ones(len(g_true), bool))):
            row = {**base, 'scope': name, 'definitive': name.startswith('definitive'), 'n_pieces': int(mp.sum()), 'n_garments': int(mg.sum()),
                   'classes_present': '|'.join(sorted(set(g_true[mg]))),
                   'piece_accuracy': float((pred[mp] == y[mp]).mean()), 'garment_accuracy': float((g_pred[mg] == g_true[mg]).mean()),
                   'garments_correct': int((g_pred[mg] == g_true[mg]).sum())}
            if len(set(g_true[mg])) > 1:
                row['piece_macro_f1'] = float(f1_score(y[mp], pred[mp], labels=sorted(set(y[mp])), average='macro', zero_division=0))
                row['piece_balanced_accuracy'] = _balanced_accuracy(y[mp], pred[mp])
                row['garment_balanced_accuracy'] = _balanced_accuracy(g_true[mg], g_pred[mg])
            summ.append(row)
        for c in cls:                                                  # 라벨 없이도 말할 수 있는 것: 예측 분포
            summ.append({**base, 'scope': f'predicted_share::{c}', 'definitive': True, 'n_pieces': len(y), 'n_garments': len(g_order),
                         'piece_accuracy': float((pred == c).mean()), 'garment_accuracy': float((g_pred == c).mean())})
        r['_garment'] = (g_order, g_pred, g_true, g_scope)
    pieces = pd.DataFrame(piece_rows)
    pieces.to_csv(OUT_G / 'piece_predictions.csv', index=False, encoding='utf-8-sig')
    gs = pd.DataFrame(summ)
    acc = gs[~gs['scope'].str.startswith('predicted_share')]
    acc.to_csv(OUT_G / 'summary_by_model.csv', index=False, encoding='utf-8-sig')
    share = gs[gs['scope'].str.startswith('predicted_share')].rename(columns={'piece_accuracy': 'share_of_pieces', 'garment_accuracy': 'share_of_garments'})
    share = share.assign(predicted_class=share['scope'].str.split('::').str[1])[['model', 'target', 'white', 'predicted_class', 'share_of_pieces', 'share_of_garments']]
    share.to_csv(OUT_G / 'predicted_class_share.csv', index=False, encoding='utf-8-sig')
    gl = pd.DataFrame([{'model': r['model'], 'target': r['target'], 'white': r['white'], 'group_id': gid, 'label': t, 'evaluation_scope': sc,
                        'pred': p, 'correct_vs_recorded_label': p == t}
                       for r in recs for gid, p, t, sc in zip(*r['_garment'])])
    gl.to_csv(OUT_G / 'garment_predictions.csv', index=False, encoding='utf-8-sig')

    prov = {'experiments': {'E-010': f'reports/{OUT_R.name}', 'E-011': f'reports/{OUT_G.name}'},
            'n_records': len(recs), 'models': sorted({r['model'] for r in recs}, key=order.get),
            'whites': sorted({r['white'] for r in recs}), 'git_commit': git_commit(),
            'frozen_definition': 'Nested CV의 Outer Fold별 기록 설정으로 같은 학습 행에 다시 적합. 설정 재선택 없음. 새 데이터는 적합에 쓰지 않음.',
            'garment_label_scope': {'definitive': sorted(set(groups[scope == external.SCOPE_DEFINITIVE])),
                                    'provisional_assumed': sorted(set(groups[scope == external.SCOPE_PROVISIONAL]))},
            'min_fold_agreement': float(agree['agreement_with_nested_predictions'].min()),
            'mean_fold_agreement_by_model': agree.groupby('model')['agreement_with_nested_predictions'].mean().round(4).to_dict(),
            'reproducibility_refit_mismatch_rows': int((~rp['refit_matches_nested']).sum())}
    external.write_json(OUT_R / 'summary.json', prov); external.write_json(OUT_G / 'summary.json', prov)

    figures(recs, rp, gar)
    pd.set_option('display.width', 250)
    print(rs.round(3).to_string(index=False))
    print(acc[['white', 'target', 'model', 'scope', 'n_garments', 'garments_correct', 'garment_accuracy', 'piece_accuracy']].round(3).to_string(index=False))


def figures(recs, rp, gar) -> None:
    from matplotlib.patches import Patch, Rectangle
    rep_order = external.load_reproducibility_checked()['physical_id'].tolist()
    short = {'natural': '면', 'synthetic': '합성', 'blend': '혼방'}
    plotting.setup()
    names = {k: MODELS[k].name for k in MODEL_KEYS}
    # 그림 E-010: 정답 클래스 확률(재측정) - 모델 × 시료
    for white in sorted(rp['white'].unique(), key=WHITES.index):
        d0 = rp[rp['white'] == white]
        fig, axes = plotting.new_figure(11.0, 5.4, ncols=2)
        for ax, target in zip(axes, TARGETS):
            d = d0[d0['target'] == target]
            models = [m for m in MODEL_KEYS if m in set(d['model'])]
            ids = [i for i in rep_order if i in set(d['physical_id'])]
            M = d.pivot(index='model', columns='physical_id', values='p_true_remeasured').loc[models, ids].to_numpy()
            ch = d.pivot(index='model', columns='physical_id', values='prediction_changed').loc[models, ids].to_numpy()
            ok = d.pivot(index='model', columns='physical_id', values='correct_remeasured').loc[models, ids].to_numpy()
            ax.imshow(M, cmap=plotting.SEQ, vmin=0, vmax=1, aspect='auto')
            for i in range(len(models)):
                for j in range(len(ids)):
                    num = '1.0' if M[i, j] >= 0.995 else f'{M[i, j]:.2f}'[1:]
                    ax.text(j, i, num + ('' if ok[i, j] else ' x') + ('*' if ch[i, j] else ''),
                            ha='center', va='center', fontsize=6.5, color='white' if M[i, j] > 0.6 else plotting.INK)
            ax.set_xticks(range(len(ids)), ids, fontsize=7.5, rotation=45); ax.set_yticks(range(len(models)), [names[m] for m in models], fontsize=8)
            ax.grid(False)
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'}: 재측정 스펙트럼의 정답 확률", fontsize=10)
        plotting.caption(fig, '칸의 색과 숫자는 재측정 스펙트럼에 대해 모델이 정답 클래스에 준 확률. x는 재측정 예측이 오답, *는 기존 측정 때와 예측이 달라진 칸.\n'
                              f"각 시료는 그 MASTER가 학습에 없던 Outer Fold 모델로만 평가했다. White: {'배치별' if white == 'per_batch' else '공통(1~4차 평균)'}. "
                              '확률을 내지 않는 모델은 0/1로 표시된다. 시료 10개·MASTER 5개.')
        plotting.save(fig, OUT_R / f'fig_remeasured_probability_{white}.png')

    # 그림 E-011: 의류 단위 예측 - 모델 × 의류
    for white in sorted({r['white'] for r in recs}, key=WHITES.index):
        fig, axes = plotting.new_figure(11.0, 5.6, ncols=2)
        for ax, target in zip(axes, TARGETS):
            rr = [r for r in recs if r['white'] == white and r['target'] == target]
            if not rr:
                continue
            cls = rr[0]['classes']
            g_order, _, g_true, g_scope = rr[0]['_garment']
            for i, r in enumerate(rr):
                for j, p in enumerate(r['_garment'][1]):
                    ax.add_patch(Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, color=plotting.CLASS_COLOR[p], lw=0))
                    if p != g_true[j]:
                        ax.text(j, i, 'x', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
            ax.set_xlim(-0.6, len(g_order) - 0.4); ax.set_ylim(len(rr) - 0.5, -0.5); ax.grid(False)
            ax.set_xticks(range(len(g_order)), [f"{gid}\n{short.get(t, plotting.CLASS_KO[t])}{'' if sc == external.SCOPE_DEFINITIVE else '?'}" for gid, t, sc in zip(g_order, g_true, g_scope)], fontsize=6.5)
            ax.set_yticks(range(len(rr)), [names[r['model']] for r in rr], fontsize=8)
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'}: 의류 단위 예측", fontsize=10, pad=24)
            ax.legend(handles=[Patch(color=plotting.CLASS_COLOR[c], label=plotting.CLASS_KO[c]) for c in cls], loc='lower left',
                      bbox_to_anchor=(0, 1.0), ncol=len(cls), fontsize=7.5, borderaxespad=0.2, columnspacing=1.0, handlelength=1.2)
        plotting.caption(fig, '칸의 색은 의류 한 벌(조각 5개의 확률 평균, 다섯 Outer Fold 모델의 평균)에 대한 예측. x는 기록된 라벨과 다른 칸.\n'
                              '가로축 아래 이름은 기록된 라벨이고, "?"가 붙은 G1~G10은 Excel의 가정값이라 정오 판정이 잠정이다. G11~G14만 확정 라벨이다.\n'
                              f"White: {'배치별(의류는 5차 White)' if white == 'per_batch' else '공통(1~4차 평균)'}. 의류는 모두 흰색이고 5차 배치 하나에서 측정됐다.")
        plotting.save(fig, OUT_G / f'fig_garment_predictions_{white}.png')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=MODEL_KEYS)
    ap.add_argument('--whites', nargs='*', default=list(WHITES))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--summarize-only', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if not args.summarize_only:
        CACHE.mkdir(parents=True, exist_ok=True)
        for white in args.whites:
            for target in TARGETS:
                for m in args.models:
                    path = CACHE / f'{m}__{target}__{white}.json'
                    if path.exists() and not args.force:
                        continue
                    rec = run_one(m, target, white, args.device)
                    if rec is None:
                        print(f'[건너뜀] Nested 결과 없음: {m} {target} {white}', flush=True)
                        continue
                    external.write_json(path, rec)
                    a = [x['agreement_with_nested_predictions'] for x in rec['fold_agreement']]
                    print(f"[완료] {m} {target} {white} {rec['seconds']}s  Nested 예측 재현 {min(a):.3f}~{max(a):.3f}", flush=True)
    summarize()


if __name__ == '__main__':
    main()
