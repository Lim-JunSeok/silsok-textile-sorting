"""E-015 의류 추가 학습 전후 비교(확정). 프로토콜: configs/garment_adaptation_protocol_v3.toml ([e015], 커밋 c56b8ce로 사전 고정)

같은 시험용 8벌(G3,G4,G5,G7,G8,G10,G12,G14)에서 견준다. 모델·신호·하이퍼파라미터는 원단 데이터로 정해 둔 고정 설정 3개.
  A  원단만
  B  원단 + 추가 학습용 의류 30조각
  C  원단 + 의류 조각 w번 복제. w는 추가 학습용 6벌 안의 한 벌씩 빼기(로그 손실)로만 고른다
  D1 공변량 이동 보정: 원단 행을 '의류와 닮은 정도'(도메인 분류기 odds)로 가중 재표집 + 의류 30조각
  D2 출력 재보정: 원단 모델의 로그 확률을 의류 30조각으로 다시 보정(다항 로지스틱)
  adapt_only 의류 30조각만
덧붙여 (1) 기존 Outer 5-Fold에서 A·B·C·D1의 원단 성능 유지 여부, (2) 분할 10개에서 A·B·의류만의 민감도.
시험용 8벌은 어떤 선택에도 쓰지 않는다. 재현성 원단은 어디에도 들어가지 않는다.

산출물: reports/garment_adaptation_v3/
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from silsok import config, external, plotting
from silsok import preprocessing as pp
from silsok.experiment import git_commit
from silsok.metrics import compute_metrics
from silsok.models import MODELS
from silsok.source_verify import sha256_file
from silsok.splits import outer_splits

sys.path.insert(0, str(Path(__file__).parent))
from run_adaptation_all_models import garment_scores  # noqa: E402

PROTOCOL = config.CONFIG_DIR / 'garment_adaptation_protocol_v3.toml'
OUT = config.REPORTS_DIR / 'garment_adaptation_v3'
ARM_ORDER = ['A_fabric_only', 'B_fabric_plus_adapt', 'C_fabric_plus_adapt_weighted', 'D1_importance_weighted', 'D2_output_recalibration', 'adapt_only']
EPS = 1e-6


def fit(model_key: str, signal: str, Xtr, ytr, device: str):
    spec = MODELS[model_key]
    _, prep = pp.parse_signal(signal)
    pre = pp.make_preprocessor(prep).fit(Xtr)
    model = spec.build(dict(spec.defaults), 0, device if spec.gpu else 'cpu')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(np.asarray(pre.transform(Xtr), dtype=np.float32), ytr)
    return pre, model


def proba(fitted, X, n_cls: int) -> np.ndarray:
    pre, model = fitted
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        p = np.asarray(model.predict_proba(np.asarray(pre.transform(X), dtype=np.float32)), dtype=float)
    out = np.zeros((len(X), n_cls))
    out[:, np.asarray(model.classes_).astype(int)] = p              # 학습에 없는 클래스의 확률은 0
    return out


def with_copies(Xf, yf, Xa, ya, w: int):
    return np.vstack([Xf] + [Xa] * w), np.concatenate([yf] + [ya] * w)


def importance_resample(Xf_refl, Xa_refl, seed: int = 0) -> tuple[np.ndarray, dict]:
    """도메인 분류기(원단=0, 추가 학습용 의류=1)의 odds로 원단 행을 가중 재표집한다. 의류의 소재 라벨은 쓰지 않는다."""
    X = np.vstack([Xf_refl, Xa_refl])
    d = np.r_[np.zeros(len(Xf_refl)), np.ones(len(Xa_refl))]
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000).fit(sc.transform(X), d)
    p = clf.predict_proba(sc.transform(Xf_refl))[:, 1]
    w = p / np.clip(1 - p, 1e-12, None)
    w = np.minimum(w, np.quantile(w, 0.99))
    w = w / w.mean()
    idx = np.random.default_rng(seed).choice(len(w), size=len(w), replace=True, p=w / w.sum())
    info = {'ess': float(w.sum() ** 2 / (w ** 2).sum()), 'max_weight': float(w.max()), 'median_weight': float(np.median(w)),
            'distinct_rows_drawn': int(len(set(idx))), 'domain_classifier_train_accuracy': float((clf.predict(sc.transform(X)) == d).mean())}
    return idx, info


def recalibrate(p_adapt, y_adapt, p_new, n_cls: int) -> np.ndarray:
    cal = LogisticRegression(C=1.0, max_iter=3000).fit(np.log(np.clip(p_adapt, EPS, 1)), y_adapt)
    out = np.zeros((len(p_new), n_cls))
    out[:, cal.classes_.astype(int)] = cal.predict_proba(np.log(np.clip(p_new, EPS, 1)))
    return out


def select_weight(model_key, signal, Xf, yf, Xa, ya, ga, candidates, n_cls, device) -> tuple[int, list[dict]]:
    """추가 학습용 의류 안에서 한 벌씩 빼기. 시험용 의류는 쓰지 않는다."""
    rows = []
    for w in [1] + list(candidates):
        loss, correct = [], 0
        for g in sorted(set(ga)):
            hold = ga == g
            Xtr, ytr = with_copies(Xf, yf, Xa[~hold], ya[~hold], w)
            p = proba(fit(model_key, signal, Xtr, ytr, device), Xa[hold], n_cls)
            loss += (-np.log(np.clip(p[np.arange(hold.sum()), ya[hold]], EPS, 1))).tolist()
            correct += int((p.argmax(axis=1) == ya[hold]).sum())
        rows.append({'weight': w, 'heldout_adapt_log_loss': float(np.mean(loss)), 'heldout_adapt_pieces_correct': correct, 'n_pieces': len(loss),
                     'is_candidate': w in candidates})
    cand = [r for r in rows if r['is_candidate']]
    best = min(cand, key=lambda r: (round(r['heldout_adapt_log_loss'], 6), r['weight']))
    return int(best['weight']), rows


def run_model(m: dict, proto: dict, device: str) -> dict:
    gar = external.load_garments(proto['garment_label_version'])
    external.require_confirmed(gar, 'E-015')
    gid = gar['group_id'].to_numpy()
    role = external.assign_roles(gar, proto['primary_split']['adapt'], proto['primary_split']['test'])
    a, t = role == config.ROLE_GARMENT_ADAPT, role == config.ROLE_GARMENT_TEST
    assert not set(gid[a]) & set(gid[t]) and config.ROLE_GARMENT_TEST not in config.TRAINABLE_ROLES
    garment_class = gar.groupby('group_id')['label_minor5'].first().to_dict()
    sens_splits = [external.draw_split(garment_class, proto['sensitivity']['seed_base'] + i, proto['sensitivity']['adapt_garments_per_class'])
                   for i in range(proto['sensitivity']['n_splits'])]
    assert external.draw_split(garment_class, proto['sensitivity']['split_seed'], 2) == (proto['primary_split']['adapt'], proto['primary_split']['test'])
    key, signal = m['key'], m['signal']
    basis, _ = pp.parse_signal(signal)
    out = {k: [] for k in ('primary', 'pred', 'weights', 'd1', 'retention', 'sensitivity')}
    for white in proto['whites']:
        Xg_all = external.new_batch_inputs(gar, white)
        for target in proto['metrics']['targets']:
            fab = external.fabric_data(target, white)
            cls, n_cls = fab.classes, len(fab.classes)
            yg = np.array([cls.index(v) for v in gar[f'label_{target}']])
            Xf, Xg = fab.X[basis], Xg_all[basis]
            Xf_refl, Xg_refl = fab.X['refl'], Xg_all['refl']
            base = {'white': white, 'target': target, 'model': key, 'signal': signal}
            w_star, wrows = select_weight(key, signal, Xf, fab.y, Xg[a], yg[a], gid[a], proto['e015']['arm_C']['candidate_weights'], n_cls, device)
            out['weights'] += [{**base, **r, 'selected': r['weight'] == w_star} for r in wrows]
            idx, info = importance_resample(Xf_refl, Xg_refl[a])
            out['d1'].append({**base, 'n_fabric': len(Xf), **info})
            fA = fit(key, signal, Xf, fab.y, device)
            pA_all = proba(fA, Xg, n_cls)
            arms = {'A_fabric_only': pA_all[t],
                    'B_fabric_plus_adapt': proba(fit(key, signal, *with_copies(Xf, fab.y, Xg[a], yg[a], 1), device), Xg[t], n_cls),
                    'C_fabric_plus_adapt_weighted': proba(fit(key, signal, *with_copies(Xf, fab.y, Xg[a], yg[a], w_star), device), Xg[t], n_cls),
                    'D1_importance_weighted': proba(fit(key, signal, *with_copies(Xf[idx], fab.y[idx], Xg[a], yg[a], 1), device), Xg[t], n_cls),
                    'D2_output_recalibration': recalibrate(pA_all[a], yg[a], pA_all[t], n_cls),
                    'adapt_only': proba(fit(key, signal, Xg[a], yg[a], device), Xg[t], n_cls)}
            for arm, p in arms.items():
                s = garment_scores(yg[t], p, gid[t], cls)
                gp, gt = s.pop('_garment_pred'), s.pop('_garment_true')
                out['primary'].append({**base, 'arm': arm, 'weight_C': w_star if arm.startswith('C_') else None, **s})
                out['pred'] += [{**base, 'arm': arm, 'group_id': g, 'label': gt[g], 'pred': gp[g], 'correct': gp[g] == gt[g]} for g in gp]
            # 원단 성능 유지: 기존 Outer Fold. 각 Fold의 학습 원단에만 의류를 더한다.
            pred = {arm: np.full(len(fab.y), -1) for arm in ARM_ORDER[:4]}
            for k, train, test in outer_splits(fab.groups, fab.folds):
                idx_k, _ = importance_resample(Xf_refl[train], Xg_refl[a])
                sets = {'A_fabric_only': (Xf[train], fab.y[train]),
                        'B_fabric_plus_adapt': with_copies(Xf[train], fab.y[train], Xg[a], yg[a], 1),
                        'C_fabric_plus_adapt_weighted': with_copies(Xf[train], fab.y[train], Xg[a], yg[a], w_star),
                        'D1_importance_weighted': with_copies(Xf[train][idx_k], fab.y[train][idx_k], Xg[a], yg[a], 1)}
                for arm, (Xtr, ytr) in sets.items():
                    pred[arm][test] = proba(fit(key, signal, Xtr, ytr, device), Xf[test], n_cls).argmax(axis=1)
            for arm, pr in pred.items():
                yp = np.array(cls)[pr]
                mm = compute_metrics(fab.y_label, yp, cls, fab.groups)
                f1s = [float(f1_score(fab.y_label[fab.outer_fold == k], yp[fab.outer_fold == k], labels=cls, average='macro', zero_division=0)) for k in range(5)]
                out['retention'].append({**base, 'arm': arm, 'macro_f1': mm['macro_f1'], 'accuracy': mm['accuracy'], 'balanced_accuracy': mm['balanced_accuracy'],
                                         'macro_f1_fold_mean': float(np.mean(f1s)), 'macro_f1_fold_sd': float(np.std(f1s, ddof=1)),
                                         'master_weighted_macro_f1': mm['master_weighted_macro_f1'], **{f'recall_{c}': v for c, v in mm['recall'].items()}})
            # 분할 민감도(A, B, 의류만)
            for i, (a_ids, t_ids) in enumerate(sens_splits):
                r_i = external.assign_roles(gar, a_ids, t_ids)
                ai, ti = r_i == config.ROLE_GARMENT_ADAPT, r_i == config.ROLE_GARMENT_TEST
                arms_i = {'A_fabric_only': pA_all[ti],
                          'B_fabric_plus_adapt': proba(fit(key, signal, *with_copies(Xf, fab.y, Xg[ai], yg[ai], 1), device), Xg[ti], n_cls),
                          'adapt_only': proba(fit(key, signal, Xg[ai], yg[ai], device), Xg[ti], n_cls)}
                for arm, p in arms_i.items():
                    s = garment_scores(yg[ti], p, gid[ti], cls)
                    out['sensitivity'].append({**base, 'split': i, 'adapt': '|'.join(a_ids), 'arm': arm,
                                               **{kk: v for kk, v in s.items() if not kk.startswith('_')}})
            print(f'[완료] {key} {white} {target}  w*={w_star}', flush=True)
    return out


def summarize(proto: dict) -> None:
    parts = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((OUT / 'cache').glob('*.json'))]
    if not parts:
        print('캐시가 비어 있다'); return
    frames = {k: pd.DataFrame([r for p in parts for r in p[k]]) for k in parts[0]}
    morder = [m['key'] for m in proto['e015']['models']]
    for k, df in frames.items():
        df['_m'] = df['model'].map(morder.index)
        sort = ['white', 'target', '_m'] + (['arm'] if 'arm' in df else [])
        if 'arm' in df:
            df['arm'] = pd.Categorical(df['arm'], ARM_ORDER, ordered=True)
        frames[k] = df.sort_values(sort, key=lambda s: s.map({'per_batch': 0, 'common': 1, 'major3': 0, 'minor5': 1}) if s.name in ('white', 'target') else s,
                                   kind='stable').drop(columns='_m')
    frames['primary'].to_csv(OUT / 'results_primary.csv', index=False, encoding='utf-8-sig')
    frames['pred'].to_csv(OUT / 'garment_predictions_primary.csv', index=False, encoding='utf-8-sig')
    frames['weights'].to_csv(OUT / 'weight_selection_arm_C.csv', index=False, encoding='utf-8-sig')
    frames['d1'].to_csv(OUT / 'importance_weights_arm_D1.csv', index=False, encoding='utf-8-sig')
    ret = frames['retention']
    base = ret[ret['arm'] == 'A_fabric_only'].set_index(['white', 'target', 'model'])[['macro_f1', 'accuracy']]
    ret = ret.join(base.rename(columns=lambda c: c + '__A'), on=['white', 'target', 'model'])
    ret['macro_f1_change_vs_A'], ret['accuracy_change_vs_A'] = ret['macro_f1'] - ret['macro_f1__A'], ret['accuracy'] - ret['accuracy__A']
    ret.drop(columns=['macro_f1__A', 'accuracy__A']).to_csv(OUT / 'fabric_retention.csv', index=False, encoding='utf-8-sig')
    sens = frames['sensitivity']
    sens.to_csv(OUT / 'results_by_split.csv', index=False, encoding='utf-8-sig')
    ss = sens.groupby(['white', 'target', 'model', 'arm'], sort=False, observed=True)[['garments_correct', 'pieces_correct']].agg(['mean', 'std', 'min', 'max'])
    ss.columns = ['_'.join(c) for c in ss.columns]
    ss.reset_index().to_csv(OUT / 'results_sensitivity.csv', index=False, encoding='utf-8-sig')
    external.write_json(OUT / 'summary.json', {
        'experiment_id': 'E-015', 'status': '확정(라벨 버전 L2)', 'protocol': PROTOCOL.name, 'protocol_sha256': sha256_file(PROTOCOL),
        'protocol_commit': 'c56b8ce', 'primary_split': proto['primary_split'], 'git_commit': git_commit(),
        'reproducibility_rows_in_training': 0, 'test_garments_used_for_selection': False,
        'log_loss_clip': EPS,
        'already_observed': '방식 A·B·의류만(3개 모델)의 수치는 E-012 잠정 실행에서 같은 라벨로 이미 관찰됐다. C·D1·D2는 이 실행이 처음이다.',
        'not_an_independent_test': '시험용 8벌은 완전히 새로운 독립 외부 테스트가 아니다. 새 독립 최종 테스트에는 추가 의류가 필요하다.',
        'selected_weights': frames['weights'][frames['weights']['selected']][['white', 'target', 'model', 'weight']].to_dict('records')})
    figure(frames['primary'], ret, proto)
    pd.set_option('display.width', 250)
    pr = frames['primary']
    print(pr[['white', 'target', 'model', 'arm', 'garments_correct', 'pieces_correct', 'piece_macro_f1_present_classes']].round(3).to_string(index=False))
    print(ret[['white', 'target', 'model', 'arm', 'macro_f1', 'macro_f1_change_vs_A']].round(3).to_string(index=False))
    print(frames['weights'].round(3).to_string(index=False))


def figure(prim, ret, proto) -> None:
    plotting.setup()
    ko = {'A_fabric_only': 'A 원단만', 'B_fabric_plus_adapt': 'B 원단+의류', 'C_fabric_plus_adapt_weighted': 'C 가중', 'D1_importance_weighted': 'D1 중요도 재표집',
          'D2_output_recalibration': 'D2 출력 재보정', 'adapt_only': '의류만'}
    models = [m['key'] for m in proto['e015']['models']]
    fig, axes = plotting.new_figure(11.5, 6.0, nrows=2, ncols=2, sharey=True)
    for i, white in enumerate(proto['whites']):
        for j, target in enumerate(proto['metrics']['targets']):
            ax = axes[i, j]
            d = prim[(prim.white == white) & (prim.target == target)]
            for k, arm in enumerate(ARM_ORDER):
                v = [int(d[(d.model == mm) & (d.arm == arm)]['garments_correct'].iloc[0]) for mm in models]
                bars = ax.bar(np.arange(len(models)) + (k - 2.5) * 0.14, v, width=0.13, color=plotting.SERIES[k], label=ko[arm])
                for b, val in zip(bars, v):
                    ax.text(b.get_x() + b.get_width() / 2, val + 0.12, str(val), ha='center', fontsize=6.5, color=plotting.INK2)
            ax.set_xticks(range(len(models)), [MODELS[mm].name for mm in models], fontsize=8)
            ax.set_ylim(0, 9.2); ax.set_yticks(range(0, 9, 2))
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'} · White {'배치별' if white == 'per_batch' else '공통'}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel('맞힌 시험용 의류 수 (8벌 중)')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.07), ncol=6, frameon=False, fontsize=8.5)
    plotting.caption(fig, '추가 학습용 6벌(G1,G2,G6,G9,G11,G13)과 시험용 8벌(면 3, 폴리 3, 면·폴리 2)은 결과를 보기 전에 고정했다. 한 벌 = 12.5%포인트라 1~2벌 차이는 해석하지 않는다.\n'
                          'A·B·의류만은 잠정 실행에서 이미 본 값이다. C·D는 사전 등록 뒤 처음 계산했다. 시험용 8벌은 완전히 새로운 독립 테스트가 아니다.')
    plotting.save_all(fig, OUT / 'fig_adaptation_primary.png', prim.drop(columns=[c for c in prim.columns if c.startswith('_')]))
    # 원단 성능 유지
    fig, axes = plotting.new_figure(11.0, 3.6, ncols=4, sharey=True)
    k = 0
    for white in proto['whites']:
        for target in proto['metrics']['targets']:
            ax = axes[k]; k += 1
            d = ret[(ret.white == white) & (ret.target == target)]
            for a_i, arm in enumerate(ARM_ORDER[:4]):
                v = [float(d[(d.model == mm) & (d.arm == arm)]['macro_f1'].iloc[0]) for mm in models]
                ax.bar(np.arange(len(models)) + (a_i - 1.5) * 0.2, v, width=0.19, color=plotting.SERIES[a_i], label=ko[arm])
            ax.set_xticks(range(len(models)), [MODELS[mm].name.replace('Logistic Regression', '로지스틱') for mm in models], fontsize=7.5)
            ax.set_ylim(0, 1); ax.set_title(f"{'대분류' if target == 'major3' else '소분류'} · {'배치별' if white == 'per_batch' else '공통'} White", fontsize=9)
    axes[0].set_ylabel('기존 원단 Macro F1 (Outer 5-Fold)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.12), ncol=4, frameon=False, fontsize=8.5)
    plotting.caption(fig, '각 Outer Fold의 학습 원단에만 의류 30조각을 더해(같은 규칙) 빠져 있던 원단 MASTER를 평가했다. 고정 설정(기본 하이퍼파라미터).')
    plotting.save_all(fig, OUT / 'fig_fabric_retention.png', ret)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--summarize-only', action='store_true')
    ap.add_argument('--no-summary', action='store_true')
    args = ap.parse_args()
    proto = tomllib.loads(PROTOCOL.read_text(encoding='utf-8'))
    (OUT / 'cache').mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        for m in proto['e015']['models']:
            if args.models and m['key'] not in args.models:
                continue
            path = OUT / 'cache' / f"{m['key']}.json"
            if not path.exists():
                external.write_json(path, run_model(m, proto, args.device))
    if not args.no_summary:
        summarize(proto)


if __name__ == '__main__':
    main()
