"""Phase 2 P1·추가 연구 러너. 설정: configs/phase2_p1.toml, 산출물: reports/phase2/<stage>/cache/

단계
  p1_1   E-031 계층 분류(Flat / Hard / Soft). 단위 = (모델, 표현, 소분류, Outer Fold)
  p1_3   E-032 반복 측정 기반 추론. 단위 = (모델, 표현, 목표, Outer Fold)
  p1_4   E-033 Calibration Transfer 파일럿(재측정 10건, MASTER 하나씩 빼기). 단위 = (모델, 표현, 목표)
  p1_2   E-034 견고 특징(열) 선택. 단위 = (모델, 표현, 목표, Outer Fold)
  p1_nn  E-035~E-038 대조 학습·Prototype·Multi-task·Consistency. 단위 = (표현, 목표, Outer Fold)

완료된 단위(<stem>.json 있음)는 다시 실행하지 않는다. 실패한 단위는 failed.csv에 남기고 다음 단위로 넘어간다.
"""
from __future__ import annotations

import argparse
import csv
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from silsok import augment as aug
from silsok import config, phase2 as p2, phase2_p1 as p1
from silsok import features as ft
from silsok.models import MODELS

SHARED = ('stress_names', 'rep_index', 'test_rows')
STAGES = ('p1_1', 'p1_3', 'p1_4', 'p1_2', 'p1_nn')
MINOR_CLASSES = ('cotton', 'polyester', 'nylon', 'cotton_nylon', 'cotton_polyester')


def log(msg: str) -> None:
    print(f'[{datetime.now():%m-%d %H:%M:%S}] {msg}', flush=True)


def pack(arrays: dict, arm: str, ev: dict) -> None:
    for key, v in ev.items():
        if key in SHARED:
            arrays.setdefault(key, v)
        else:
            arrays[f'{arm}__{key}'] = v


def plain_fit(ctx: p2.Context, model: str, feature: str, rows, device: str, params: dict | None = None):
    fb = ft.FeatureBuilder(feature).fit(ctx.src.take(rows))
    return fb, p2.fit_model(model, fb.transform(ctx.src.take(rows)), ctx.y[rows], device, params=params)


def aux_labels(ctx: p2.Context) -> dict:
    """모든 원단 행의 소분류·대분류 번호, MASTER 번호, 구성비(면·폴리·나일론, 합 1. 메타데이터에 없거나 합이 100이 아니면 NaN)."""
    if not hasattr(ctx, '_aux'):
        s = pd.read_parquet(config.DERIVED_DIR / 'v1' / 'samples.parquet').set_index('sample_id').loc[list(ctx.data.sample_id)]
        minor = np.array([MINOR_CLASSES.index(v) for v in s['label_minor5']])
        major = p1.major_index(MINOR_CLASSES)[minor]
        if ctx.target == 'minor5':
            assert tuple(ctx.classes) == MINOR_CLASSES and (minor == ctx.y).all()
        else:
            assert tuple(ctx.classes) == p1.MAJOR_CLASSES and (major == ctx.y).all()
        comp = s[[f'meta_{c}_pct' for c in p1.COMPONENTS]].to_numpy(dtype=float) / 100.0
        comp[~np.isclose(comp.sum(axis=1), 1.0, atol=1e-6)] = np.nan
        ctx._aux = {'minor': minor, 'major': major, 'groups': np.unique(ctx.data.groups, return_inverse=True)[1], 'comp': comp}
    return ctx._aux


# ----------------------------------------------------------------------------- p1_1 계층 분류

def unit_p1_1(ctx: p2.Context, model: str, feature: str, k: int, device: str):
    assert ctx.target == 'minor5'
    train, _ = ctx.outer[k]
    fb = ft.FeatureBuilder(feature).fit(ctx.src.take(train))
    X = fb.transform(ctx.src.take(train))
    arrays = {}
    pack(arrays, 'flat', ctx.outer_eval(fb, p2.fit_model(model, X, ctx.y[train], device), k))
    hier = p1.HierModel(model, device, p1.major_index(ctx.classes)).fit(X, ctx.y[train])
    for routing in ('hard', 'soft'):
        pack(arrays, routing, ctx.outer_eval(fb, hier.with_routing(routing), k))
    return {'arms': ['flat', 'hard', 'soft']}, arrays


# ----------------------------------------------------------------------------- p1_3 반복 측정 기반 추론

def repeat_sources(ctx: p2.Context, rows) -> list[ft.Source]:
    """rows의 반복 1·2·3회 Source. 같은 놓임새의 연속 측정이다."""
    if not hasattr(ctx, '_repeats'):
        ctx._repeats = pd.read_parquet(config.DERIVED_DIR / 'v1' / 'repeats.parquet')
    rep, ids = ctx._repeats, list(ctx.data.sample_id[rows])
    out = []
    for r in (1, 2, 3):
        d = rep[rep['repeat_number'] == r].set_index('sample_id').loc[ids]
        cols = lambda b: d[config.feature_columns(b)].to_numpy(dtype=float)  # noqa: E731
        out.append(ft.Source(cols('raw'), cols('refl'), ctx.src.wmd[rows], cols('cal')))
    return out


def unit_p1_3(ctx: p2.Context, model: str, feature: str, k: int, device: str):
    eps = p1.load_config()['p1_3']['quality_eps']
    train, test = ctx.outer[k]
    fb, m = plain_fit(ctx, model, feature, train, device)
    reps = repeat_sources(ctx, test)
    med = ft.Source(*[np.median([getattr(s, a) for s in reps], axis=0) for a in ('raw', 'refl')], ctx.src.wmd[test],
                    np.median([s.cal for s in reps], axis=0))
    rep_here = np.flatnonzero(ctx.data.outer_fold[ctx.rep_row] == k)
    assert not set(ctx.rep['split_group_id'].to_numpy()[rep_here]) & set(ctx.data.groups[train])
    srcs = [ctx.src.take(test), *reps, med] + ([ctx.rep_src.take(rep_here)] if len(rep_here) else [])
    P = p2.proba(m, fb.transform(ft.concat_sources(*srcs)), ctx.n_cls)
    n = len(test)
    P_r = np.stack([P[(i + 1) * n:(i + 2) * n] for i in range(3)])
    dev = np.stack([np.sqrt((np.log(s.refl / med.refl) ** 2).mean(axis=1)) for s in reps])        # (3, n)
    w = 1.0 / (dev + eps)
    w /= w.sum(axis=0, keepdims=True)
    arrays = {'test_rows': test.astype(np.int32), 'rep_index': rep_here.astype(np.int16), 'P_rep': P[5 * n:].astype(np.float32),
              'repeats__P': P_r.astype(np.float32), 'representative__P': P[:n].astype(np.float32),
              'median_spectrum__P': P[4 * n:5 * n].astype(np.float32), 'prob_mean__P': P_r.mean(axis=0).astype(np.float32),
              'quality_weighted__P': (P_r * w[:, :, None]).sum(axis=0).astype(np.float32), 'repeat_deviation': dev.astype(np.float32)}
    return {'arms': ['representative', 'median_spectrum', 'prob_mean', 'quality_weighted']}, arrays


# ----------------------------------------------------------------------------- p1_4 Calibration Transfer 파일럿

def unit_p1_4(ctx: p2.Context, model: str, feature: str, device: str):
    cfg = p1.load_config()['p1_4']
    base = ft.parse_name(feature).base
    masters = ctx.rep['split_group_id'].to_numpy()
    old_src, new_src = ctx.src.take(ctx.rep_row), ctx.rep_src
    B_old, B_new = ft.base_signal(old_src, base), ft.base_signal(new_src, base)
    y = ctx.y[ctx.rep_row]
    rows, fitted = [], {}
    for g in pd.unique(masters):
        held = masters == g
        k = int(ctx.data.outer_fold[ctx.rep_row][held][0])
        train = ctx.outer[k][0]
        assert g not in set(ctx.data.groups[train])
        if k not in fitted:
            fitted[k] = plain_fit(ctx, model, feature, train, device)
        fb, m = fitted[k]
        p_old = p2.proba(m, fb.transform(old_src.take(held)), ctx.n_cls)
        for method in cfg['methods']:
            corr = p1.fit_correction(method, B_new[~held], B_old[~held], cfg['ridge_lambda'])
            gain = p1.correction_gain(corr, B_new[held])
            p_new = p2.proba(m, fb.transform(aug.apply_gain(new_src.take(held), gain)), ctx.n_cls)
            err = np.abs(np.log(B_new[held] * gain / B_old[held])).mean(axis=1)
            for i, row in enumerate(np.flatnonzero(held)):
                rows.append({'method': method, 'held_out_master': g, 'outer_fold': k, 'sample_id': ctx.rep['sample_id'].iloc[row],
                             'truth': ctx.classes[y[row]], 'pred_original': ctx.classes[int(p_old[i].argmax())],
                             'pred_remeasured': ctx.classes[int(p_new[i].argmax())], 'p_true_original': float(p_old[i, y[row]]),
                             'p_true_remeasured': float(p_new[i, y[row]]), 'mean_abs_log_ratio_to_original': float(err[i]),
                             'n_fit_pairs': int((~held).sum()), 'n_fit_masters': int(len(set(masters[~held])))})
    return {'rows': rows, 'base_signal': base}, {'empty': np.zeros(1)}


# ----------------------------------------------------------------------------- p1_2 견고 특징 선택

def unit_p1_2(ctx: p2.Context, model: str, feature: str, k: int, device: str):
    from sklearn.metrics import f1_score, recall_score
    cfg = p1.load_config()['p1_2']
    train, _ = ctx.outer[k]
    labels = list(range(ctx.n_cls))
    search = dict(MODELS['lightgbm'].defaults, n_estimators=cfg['lightgbm_search_estimators']) if model == 'lightgbm' else None
    folds = []
    for j, fit, val in ctx.inner(k):
        fb = ft.FeatureBuilder(feature).fit(ctx.src.take(fit))
        parts = ctx.stress(val, 'inner', [2000 + k, j])
        folds.append((fb.transform(ctx.src.take(fit)), ctx.y[fit], fb.transform(ctx.src.take(val)), [fb.transform(s) for _, s in parts], ctx.y[val]))
    n_feat = folds[0][0].shape[1]
    cache = {}

    def evaluate(cols) -> dict:
        key = tuple(sorted(cols))
        if key not in cache:
            c = list(key)
            clean, pert, worst = [], [], []
            f1 = lambda yv, X, m: float(f1_score(yv, p2.proba(m, X[:, c], ctx.n_cls).argmax(axis=1), labels=labels, average='macro', zero_division=0))  # noqa: E731
            for Xf, yf, Xv, Xs, yv in folds:
                m = p2.fit_model(model, Xf[:, c], yf, device, params=search)
                clean.append(f1(yv, Xv, m))
                pert.append(float(np.mean([f1(yv, X, m) for X in Xs])))
                worst.append(float(recall_score(yv, p2.proba(m, Xv[:, c], ctx.n_cls).argmax(axis=1), labels=labels, average=None, zero_division=0).min()))
            cache[key] = {'clean': float(np.mean(clean)), 'perturbed': float(np.mean(pert)), 'worst': float(np.mean(worst))}
            cache[key]['robust'] = (cache[key]['clean'] + cache[key]['perturbed'] + cache[key]['worst']) / 3.0
        return cache[key]

    fb = ft.FeatureBuilder(feature).fit(ctx.src.take(train))
    X, names = fb.transform(ctx.src.take(train)), fb.feature_names()
    arrays, selected, paths = {}, {}, {}
    pack(arrays, 'all', ctx.outer_eval(fb, p2.fit_model(model, X, ctx.y[train], device), k))
    for arm, crit in (('sel_clean', 'clean'), ('sel_robust', 'robust')):
        cols, path = p1.forward_select(lambda c: evaluate(c)[crit], n_feat, int(cfg['max_features'][model]))
        cols = sorted(cols)
        m = p1.ColumnModel(p2.fit_model(model, X[:, cols], ctx.y[train], device), cols)
        pack(arrays, arm, ctx.outer_eval(fb, m, k))
        selected[arm] = [names[c] for c in cols]
        paths[arm] = [{'added': names[p['columns'][-1]], 'score': p['score'], **{key: v for key, v in evaluate(p['columns']).items()}} for p in path]
    return {'arms': ['all', 'sel_clean', 'sel_robust'], 'selected': selected, 'paths': paths, 'inner_all': evaluate(list(range(n_feat))),
            'n_candidate_sets_evaluated': len(cache)}, arrays


# ----------------------------------------------------------------------------- p1_nn 신경망 계열

def unit_p1_nn(ctx: p2.Context, feature: str, k: int, device: str):
    from sklearn.preprocessing import StandardScaler
    cfg = p1.load_config()['p1_nn']
    aux = aux_labels(ctx)
    train, test = ctx.outer[k]
    src_tr = ctx.src.take(train)
    fb = ft.FeatureBuilder(feature).fit(src_tr)
    X_raw = fb.transform(src_tr)
    scaler = StandardScaler().fit(X_raw)
    X = scaler.transform(X_raw)
    rng = np.random.default_rng([k, 77])
    views = np.stack([scaler.transform(fb.transform(aug.apply_gain(src_tr, aug.gain_brightness(len(train), cfg['brightness_sd'], rng))))
                      for _ in range(cfg['brightness_views'])])
    y, groups = ctx.y[train], aux['groups'][train]
    labels = {'y': y, 'groups': groups, 'major': aux['major'][train], 'minor': aux['minor'][train], 'comp': aux['comp'][train]}
    own_head = 'major' if ctx.target == 'major3' else 'minor'
    arrays, nets = {}, {}
    for arm in cfg['arms']:
        if arm in p1.NN_ARMS:
            head = own_head if arm.startswith('multi') else 'main'
            models = []
            for seed in cfg['seeds']:
                net = p1.train_net(arm, X, labels, cfg, seed, device, views if arm in ('ce_bright', 'ce_consistency') else None)
                nm = p1.NetModel(scaler, net, device, ctx.n_cls, head)
                models.append(nm.fit_probe(X_raw, y) if arm in p1.PROBE_ARMS else nm)
            nets[arm] = models
            model = p1.MeanProba(models)
            if arm == 'multi_cls_comp':
                arrays['multi_cls_comp__comp_test'] = np.mean([nm.composition(fb.transform(ctx.src.take(test))) for nm in models], axis=0).astype(np.float32)
        elif arm in ('ncp', 'master_proto'):
            model = p1.ProtoModel('class' if arm == 'ncp' else 'master', scaler.transform, ctx.n_cls).fit(X_raw, y, groups)
        elif arm in ('metric_ncp', 'metric_master_proto'):
            kind = 'class' if arm == 'metric_ncp' else 'master'
            model = p1.MeanProba([p1.ProtoModel(kind, nm.embed, ctx.n_cls).fit(X_raw, y, groups) for nm in nets['supcon']])
        else:
            raise KeyError(arm)
        pack(arrays, arm, ctx.outer_eval(fb, model, k))
    return {'arms': list(cfg['arms']), 'n_train_masters': int(len(np.unique(groups))),
            'n_train_rows_without_composition': int(np.isnan(labels['comp']).any(axis=1).sum())}, arrays


# ----------------------------------------------------------------------------- 실행

def units(stage: str, cfg: dict, args) -> list[dict]:
    folds = args.folds or [0, 1, 2, 3, 4]
    targets = args.targets or cfg['common']['targets']
    pairs = [tuple(p) for p in cfg[stage].get('pairs', cfg['common']['pairs'])]
    if args.models:
        pairs = [p for p in pairs if p[0] in args.models]
    if args.features:
        pairs = [p for p in pairs if p[1] in args.features]
    name = lambda m, f, t: f'{m}___{p2.safe(f)}___{t}'  # noqa: E731
    if stage == 'p1_1':
        return [{'model': m, 'feature': f, 'target': 'minor5', 'k': k, 'stem': f'{name(m, f, "minor5")}___k{k}'} for m, f in pairs for k in folds]
    if stage in ('p1_3', 'p1_2'):
        return [{'model': m, 'feature': f, 'target': t, 'k': k, 'stem': f'{name(m, f, t)}___k{k}'} for t in targets for m, f in pairs for k in folds]
    if stage == 'p1_4':
        return [{'model': m, 'feature': f, 'target': t, 'stem': name(m, f, t)} for t in targets for m, f in pairs]
    if stage == 'p1_nn':
        feats = [f for f in cfg['p1_nn']['features'] if not args.features or f in args.features]
        return [{'model': 'mlp', 'feature': f, 'target': t, 'k': k, 'stem': f'{name("mlp", f, t)}___k{k}'} for t in targets for f in feats for k in folds]
    raise KeyError(stage)


def run_unit(stage: str, ctx: p2.Context, u: dict, device: str):
    if stage == 'p1_1':
        return unit_p1_1(ctx, u['model'], u['feature'], u['k'], device)
    if stage == 'p1_3':
        return unit_p1_3(ctx, u['model'], u['feature'], u['k'], device)
    if stage == 'p1_4':
        return unit_p1_4(ctx, u['model'], u['feature'], device)
    if stage == 'p1_2':
        return unit_p1_2(ctx, u['model'], u['feature'], u['k'], device)
    if stage == 'p1_nn':
        return unit_p1_nn(ctx, u['feature'], u['k'], device)
    raise KeyError(stage)


def main() -> None:
    from silsok.source_verify import sha256_file
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True, choices=STAGES)
    ap.add_argument('--models', nargs='*')
    ap.add_argument('--targets', nargs='*')
    ap.add_argument('--features', nargs='*')
    ap.add_argument('--folds', nargs='*', type=int)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--max-minutes', type=float, default=1e9)
    ap.add_argument('--out', default=None, help='결과 루트(기본 reports/phase2). 시험 실행에만 바꾼다')
    ap.add_argument('--list', action='store_true', help='남은 단위 수만 보여 준다')
    args = ap.parse_args()
    if args.out:
        p2.OUT = Path(args.out)
    cfg = p1.load_config()
    cache = p2.OUT / args.stage / 'cache'
    all_units = units(args.stage, cfg, args)
    todo = [u for u in all_units if not p2.is_done(cache / u['stem'])]
    log(f'{args.stage}: 전체 {len(all_units)}개 단위 중 남은 {len(todo)}개 (device={args.device})')
    if args.list:
        return
    t_start, ctxs, n_fail = time.time(), {}, 0
    for i, u in enumerate(todo):
        if (time.time() - t_start) / 60 > args.max_minutes:
            log('시간 한도에 닿아 멈춘다. 같은 명령으로 이어서 실행할 수 있다.')
            break
        stem = cache / u['stem']
        if p2.is_done(stem):
            continue
        t0 = time.time()
        try:
            ctx = ctxs.get(u['target']) or ctxs.setdefault(u['target'], p2.Context(u['target']))
            meta, arrays = run_unit(args.stage, ctx, u, args.device)
            meta = {'stage': args.stage, 'experiment_id': cfg[args.stage]['experiment_id'],
                    **{key: v for key, v in u.items() if key != 'stem'}, **meta,
                    'device': args.device, 'seconds': round(time.time() - t0, 1), 'finished': datetime.now().isoformat(timespec='seconds'),
                    **ctx.provenance(), 'phase2_p1_config_sha256': sha256_file(p1.CONFIG_FILE)}
            p2.save_unit(stem, meta, arrays)
            log(f'완료 {i + 1}/{len(todo)} {u["stem"]} {meta["seconds"]:.0f}s')
        except Exception as e:
            n_fail += 1
            cache.mkdir(parents=True, exist_ok=True)
            with (cache.parent / 'failed.csv').open('a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow([datetime.now().isoformat(timespec='seconds'), args.stage, u['stem'], f'{type(e).__name__}: {e}'])
            log(f'실패 {u["stem"]}: {type(e).__name__}: {e}\n{traceback.format_exc()}')
    log(f'{args.stage}: 종료. 실패 {n_fail}건, 경과 {(time.time() - t_start) / 60:.1f}분')


if __name__ == '__main__':
    main()
