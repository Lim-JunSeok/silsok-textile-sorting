"""E-012 의류 일부를 추가 학습했을 때의 전후 비교. 프로토콜: configs/garment_adaptation_protocol_v2.toml

같은 시험용 의류에서 세 방식을 견준다: 원단만(전) / 원단 + 추가 학습용 의류(후) / 추가 학습용 의류만.
덧붙여 의류 14벌만으로 한 벌씩 빼며 평가(LOGO)한다. 의류는 모두 5차 배치 하나에서 측정돼 소재와 배치가 엇갈리지 않는다.

확정 실행은 14벌 모두의 라벨이 확인돼야 한다. 그 전에는 --provisional 로만 돌 수 있고, 산출물은
reports/garment_adaptation_v2_provisional/ 에 '잠정' 표시와 함께 저장된다. 잠정 수치는 코드 점검용이며 성능 결론이 아니다.
재현성 원단은 어느 방식의 학습에도 들어가지 않는다.
"""
from __future__ import annotations

import argparse
import tomllib
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from silsok import config, external, plotting
from silsok import preprocessing as pp
from silsok.experiment import git_commit
from silsok.models import MODELS
from silsok.source_verify import sha256_file

PROTOCOL = config.CONFIG_DIR / 'garment_adaptation_protocol_v2.toml'


def fit_predict(model_key: str, signal: str, Xtr, ytr, Xte, n_cls: int, device: str) -> np.ndarray:
    spec = MODELS[model_key]
    _, prep = pp.parse_signal(signal)
    pre = pp.make_preprocessor(prep).fit(Xtr)
    model = spec.build(dict(spec.defaults), 0, device if spec.gpu else 'cpu')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(np.asarray(pre.transform(Xtr), dtype=np.float32), ytr)
        proba = np.asarray(model.predict_proba(np.asarray(pre.transform(Xte), dtype=np.float32)), dtype=float)
    out = np.zeros((len(Xte), n_cls))
    out[:, np.asarray(model.classes_).astype(int)] = proba          # 학습에 없는 클래스의 확률은 0
    return out


def score(y, proba, groups, classes) -> dict:
    pred = proba.argmax(axis=1)
    present = sorted(set(y))
    g_order, g_proba = external.garment_level(proba, groups)
    g_true = np.array([y[groups == g][0] for g in g_order])
    g_pred = g_proba.argmax(axis=1)
    return {'n_pieces': int(len(y)), 'n_garments': len(g_order),
            'garment_accuracy': float((g_pred == g_true).mean()), 'garments_correct': int((g_pred == g_true).sum()),
            'piece_accuracy': float((pred == y).mean()),
            'piece_macro_f1': float(f1_score(y, pred, labels=present, average='macro', zero_division=0)),
            'piece_balanced_accuracy': float(np.mean([(pred[y == c] == c).mean() for c in present])),
            'garment_pred': {g: classes[p] for g, p in zip(g_order, g_pred)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--provisional', action='store_true', help='라벨 미확정 상태의 코드 점검 실행(성능 결론 아님)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--skip-sensitivity', action='store_true')
    ap.add_argument('--out-suffix', default='', help='시험 실행 산출물을 따로 둘 때')
    ap.add_argument('--models', nargs='*', help='시험 실행용. 지정하면 프로토콜의 일부 모델만 돈다')
    args = ap.parse_args()
    proto = tomllib.loads(PROTOCOL.read_text(encoding='utf-8'))
    if args.models:
        proto['models'] = [m for m in proto['models'] if m['key'] in args.models]
        assert args.out_suffix, '일부 모델만 돌릴 때는 --out-suffix 로 산출물을 분리한다'
    gar = external.load_garments()
    all_confirmed = bool(gar['label_confirmed'].all())
    if not args.provisional:
        external.require_confirmed(gar, 'E-012 확정 실행')
    out = config.REPORTS_DIR / ('garment_adaptation_v2' if all_confirmed and not args.provisional else 'garment_adaptation_v2_provisional')
    out = out.with_name(out.name + args.out_suffix)
    out.mkdir(parents=True, exist_ok=True)
    provisional = 'provisional' in out.name

    garment_class = gar.groupby('group_id')['label_minor5'].first().to_dict()
    adapt, test = external.draw_split(garment_class, proto['split_seed'], proto['adapt_garments_per_class'])
    if adapt != proto['primary_split']['adapt'] or test != proto['primary_split']['test']:
        raise ValueError(f'다시 뽑은 주 분할이 프로토콜과 다르다: {adapt} / {test}. 라벨이 바뀌었다면 프로토콜의 분할을 그대로 쓰도록 고친다.')
    splits = [('primary', adapt, test)]
    if not args.skip_sensitivity:
        for i in range(proto['sensitivity']['n_splits']):
            a, t = external.draw_split(garment_class, proto['sensitivity']['seed_base'] + i, proto['adapt_garments_per_class'])
            splits.append((f'sensitivity_{i}', a, t))

    gid = gar['group_id'].to_numpy()
    rows, pred_rows = [], []
    for white in proto['whites']:
        Xg_all = external.new_batch_inputs(gar, white)
        for target in proto['metrics']['targets']:
            fab = external.fabric_data(target, white)
            classes, n_cls = fab.classes, len(fab.classes)
            yg = np.array([classes.index(v) for v in gar[f'label_{target}']])
            for m in proto['models']:
                basis, _ = pp.parse_signal(m['signal'])
                Xf, Xg = fab.X[basis], Xg_all[basis]
                base = {'white': white, 'target': target, 'model': m['key'], 'signal': m['signal'], 'provisional': provisional}
                p_fabric = fit_predict(m['key'], m['signal'], Xf, fab.y, Xg, n_cls, args.device)   # 원단만: 분할과 무관하게 한 번
                for name, a_ids, t_ids in splits:
                    role = external.assign_roles(gar, a_ids, t_ids)
                    a, t = role == config.ROLE_GARMENT_ADAPT, role == config.ROLE_GARMENT_TEST
                    assert {config.ROLE_FABRIC_TRAIN_POOL, config.ROLE_GARMENT_ADAPT} <= config.TRAINABLE_ROLES
                    assert config.ROLE_GARMENT_TEST not in config.TRAINABLE_ROLES and not set(gid[a]) & set(gid[t])
                    arms = {'fabric_only': p_fabric[t],
                            'fabric_plus_adapt': fit_predict(m['key'], m['signal'], np.vstack([Xf, Xg[a]]), np.concatenate([fab.y, yg[a]]), Xg[t], n_cls, args.device),
                            'adapt_only': fit_predict(m['key'], m['signal'], Xg[a], yg[a], Xg[t], n_cls, args.device)}
                    for arm, proba in arms.items():
                        s = score(yg[t], proba, gid[t], classes)
                        gp = s.pop('garment_pred')
                        rows.append({**base, 'split': name, 'arm': arm, 'n_train_fabric': 0 if arm == 'adapt_only' else len(fab.y),
                                     'n_train_garment_pieces': 0 if arm == 'fabric_only' else int(a.sum()), **s})
                        if name == 'primary':
                            pred_rows += [{**base, 'arm': arm, 'group_id': g, 'label': garment_class[g] if target == 'minor5' else gar.loc[gid == g, 'label_major3'].iloc[0],
                                           'label_status': gar.loc[gid == g, 'label_status'].iloc[0], 'pred': p} for g, p in gp.items()]
                # 의류만으로 한 벌씩 빼기(LOGO): 배치 교란이 없는 비교
                proba = np.zeros((len(gar), n_cls))
                for g in sorted(set(gid)):
                    te = gid == g
                    proba[te] = fit_predict(m['key'], m['signal'], Xg[~te], yg[~te], Xg[te], n_cls, args.device)
                s = score(yg, proba, gid, classes)
                gp = s.pop('garment_pred')
                rows.append({**base, 'split': 'leave_one_garment_out', 'arm': 'garments_only_logo', 'n_train_fabric': 0, 'n_train_garment_pieces': 65, **s})
                pred_rows += [{**base, 'arm': 'garments_only_logo', 'group_id': g, 'label': gar.loc[gid == g, f'label_{target}'].iloc[0],
                               'label_status': gar.loc[gid == g, 'label_status'].iloc[0], 'pred': p} for g, p in gp.items()]
                print(f"[완료] {white} {target} {m['key']}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out / 'results_by_split.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(pred_rows).to_csv(out / 'garment_predictions_primary.csv', index=False, encoding='utf-8-sig')
    prim = res[res['split'].isin(['primary', 'leave_one_garment_out'])].drop(columns='split')
    prim.to_csv(out / 'results_primary.csv', index=False, encoding='utf-8-sig')
    sens = (res[res['split'].str.startswith('sensitivity')].groupby(['white', 'target', 'model', 'arm'], sort=False)
            [['garment_accuracy', 'piece_accuracy', 'piece_macro_f1']].agg(['mean', 'std', 'min', 'max']))
    sens.columns = ['_'.join(c) for c in sens.columns]
    sens.reset_index().to_csv(out / 'results_sensitivity.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'group_id': gid, 'sample_id': gar['sample_id'], 'label_status': gar['label_status'],
                  'role_primary_split': external.assign_roles(gar, adapt, test)}).to_csv(out / 'garment_roles_primary.csv', index=False, encoding='utf-8-sig')
    external.write_json(out / 'summary.json', {
        'experiment_id': proto['experiment_id'], 'provisional': provisional,
        'status': '잠정(코드 점검). G1~G10 라벨이 Excel 가정값이라 성능 결론으로 쓰지 않는다.' if provisional else '확정',
        'unconfirmed_garments': sorted(set(gid[~gar['label_confirmed'].to_numpy(dtype=bool)]), key=lambda s: (len(s), s)),
        'protocol_sha256': sha256_file(PROTOCOL), 'primary_split': {'adapt': adapt, 'test': test},
        'n_sensitivity_splits': len(splits) - 1, 'git_commit': git_commit(),
        'reproducibility_rows_in_training': 0})

    # 그림: 주 분할에서 전/후/의류만
    plotting.setup()
    arms = ['fabric_only', 'fabric_plus_adapt', 'adapt_only']
    ko = {'fabric_only': '원단만(전)', 'fabric_plus_adapt': '원단+의류(후)', 'adapt_only': '의류만'}
    fig, axes = plotting.new_figure(10.5, 5.4, nrows=2, ncols=2, sharey=True)
    for i, white in enumerate(proto['whites']):
        for j, target in enumerate(proto['metrics']['targets']):
            ax = axes[i, j]
            d = prim[(prim.white == white) & (prim.target == target)]
            models = [m['key'] for m in proto['models']]
            for k, arm in enumerate(arms):
                v = [float(d[(d.model == mm) & (d.arm == arm)]['garment_accuracy'].iloc[0]) for mm in models]
                bars = ax.bar(np.arange(len(models)) + (k - 1) * 0.27, v, width=0.25, color=plotting.SERIES[k], label=ko[arm])
                for b, val in zip(bars, v):
                    ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f'{round(val * 8)}/8', ha='center', fontsize=7, color=plotting.INK2)
            ax.set_xticks(range(len(models)), [MODELS[mm].name for mm in models], fontsize=8)
            ax.set_ylim(0, 1.15)
            ax.set_title(f"{'대분류 3종' if target == 'major3' else '소분류 5종'} · White {'배치별' if white == 'per_batch' else '공통'}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel('시험용 의류 8벌의 정확도')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.0, 1.06), ncol=3, frameon=False, fontsize=9)
    plotting.caption(fig, ('[잠정·코드 점검용] G1~G10의 라벨은 Excel 가정값이다. 라벨 확인 전에는 성능 결론으로 쓰지 않는다.\n' if provisional else '')
                     + '추가 학습용 6벌(G1,G2,G6,G9,G11,G13)과 시험용 8벌은 결과를 보기 전에 고정했다. 막대 위 숫자는 맞힌 벌 수. 분할 한 번의 결과라 벌 수가 작다.')
    plotting.save(fig, out / 'fig_adaptation_primary.png')
    pd.set_option('display.width', 250)
    print(prim[['white', 'target', 'model', 'arm', 'garments_correct', 'n_garments', 'garment_accuracy', 'piece_accuracy', 'piece_macro_f1']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
