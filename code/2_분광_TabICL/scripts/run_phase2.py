"""Phase 2 P0 실험 러너. 설정: configs/phase2_p0.toml, 산출물: reports/phase2/<stage>/cache/

단계
  p0_1        E-028 물리 기반 증강. 단위 = (모델, 표현, 목표, Outer Fold). Inner 3-Fold로 증강 종류별 설정을 고르고 Outer에서 평가한다.
  p0_2b       E-029 (b) 후보 2(LightGBM, refl_batch|diff)의 하이퍼파라미터 Nested CV. 단위 = (목표, Outer Fold).
  p0_2c_inner E-029 (c) 후보 선택 절차의 Inner 재현에 쓸 기준값. 단위 = (모델, Outer Fold). 대분류 기준(D-056과 같다).
  p0_2c_outer E-029 (c) Fold마다 Inner 기준만으로 고른 후보를 Outer에서 평가. 단위 = (목표, Outer Fold). p0_2c_inner가 끝나야 한다.
  p0_3        E-030 MASTER 균형 학습. 단위 = (모델, 표현, 목표, Outer Fold).

완료된 단위(<stem>.json 있음)는 다시 실행하지 않는다. 실패한 단위는 failed.csv에 남기고 다음 단위로 넘어간다.
중단한 뒤 같은 명령을 다시 실행하면 남은 단위만 실행한다.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from silsok import augment as aug
from silsok import config, phase2 as p2
from silsok import features as ft
from silsok.models import MODELS

SHARED = ('stress_names', 'rep_index', 'test_rows')
CANDIDATE_2 = ('lightgbm', 'refl_batch|diff')


def log(msg: str) -> None:
    print(f'[{datetime.now():%m-%d %H:%M:%S}] {msg}', flush=True)


def pack(arrays: dict, arm: str, ev: dict) -> None:
    for key, v in ev.items():
        if key in SHARED:
            arrays.setdefault(key, v)
        else:
            arrays[f'{arm}__{key}'] = v


def feature_grid() -> list[str]:
    """E-020 격자(전체 18채널 40개 표현)를 원래 스크립트에서 그대로 가져온다."""
    spec = importlib.util.spec_from_file_location('run_feature_study', Path(__file__).with_name('run_feature_study.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.GRID)


# ----------------------------------------------------------------------------- p0_1

def unit_p0_1(ctx: p2.Context, model: str, feature: str, k: int, device: str):
    grid = aug.grid(ctx.cfg['p0_1'])
    train, _ = ctx.outer[k]
    inner = ctx.inner(k)
    table = []
    for ci, c in enumerate(grid):
        sc = []
        for j, fit, val in inner:
            fb, m = ctx.augmented_fit(model, feature, fit, c, [k, j, ci], device)
            sc.append(ctx.inner_scores(fb, m, val, [2000 + k, j]))
        clean, pert = float(np.mean([s['clean'] for s in sc])), float(np.mean([s['perturbed'] for s in sc]))
        table.append({'config': c.name, 'kind': c.kind, 'strength': c.strength, 'ratio': c.ratio, 'inner_clean': clean,
                      'inner_perturbed': pert, 'score': 0.5 * clean + 0.5 * pert,
                      'inner_flip': float(np.mean([np.mean(list(s['flip'].values())) for s in sc]))})
    score = np.array([t['score'] for t in table])
    best = {}
    for kind in ctx.cfg['p0_1']['kinds']:
        idx = [i for i, c in enumerate(grid) if c.kind == kind]
        best[kind] = idx[int(np.argmax(score[idx]))]           # argmax는 동점이면 앞(작은 배수·강도)을 고른다
    overall = int(np.argmax(score))
    arrays = {}
    for kind, ci in best.items():
        fb, m = ctx.augmented_fit(model, feature, train, grid[ci], [k, 99, ci], device)
        pack(arrays, kind, ctx.outer_eval(fb, m, k))
    meta = {'arms': list(best), 'selected_config': {kind: grid[ci].name for kind, ci in best.items()},
            'overall_selected_kind': grid[overall].kind, 'overall_selected_config': grid[overall].name, 'inner_table': table}
    return meta, arrays


# ----------------------------------------------------------------------------- p0_2b

def unit_p0_2b(ctx: p2.Context, k: int, device: str):
    import optuna
    from sklearn.metrics import f1_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    model, feature = CANDIDATE_2
    spec = MODELS[model]
    train, _ = ctx.outer[k]
    inner = ctx.inner(k)
    none = aug.AugConfig()
    labels = list(range(ctx.n_cls))

    def inner_f1(params: dict) -> float:
        out = []
        for j, fit, val in inner:
            fb, m = ctx.augmented_fit(model, feature, fit, none, [k, j], device, params=params)
            pred = p2.proba(m, fb.transform(ctx.src.take(val)), ctx.n_cls).argmax(axis=1)
            out.append(f1_score(ctx.y[val], pred, labels=labels, average='macro', zero_division=0))
        return float(np.mean(out))

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=ctx.cfg['common']['seed'] + k))
    default_score = inner_f1(dict(spec.defaults))
    trials = [{'params': dict(spec.defaults), 'inner_macro_f1': default_score, 'default': True}]
    best_params, best_score = dict(spec.defaults), default_score
    for _ in range(int(ctx.cfg['p0_2']['lightgbm_trials'])):
        t = study.ask()
        params = spec.space(t)
        s = inner_f1(params)
        study.tell(t, s)
        trials.append({'params': params, 'inner_macro_f1': s})
        if s > best_score:
            best_params, best_score = params, s
    arrays = {}
    for arm, params in (('fixed', dict(spec.defaults)), ('tuned', best_params)):
        fb, m = ctx.augmented_fit(model, feature, train, none, [k, 99], device, params=params)
        pack(arrays, arm, ctx.outer_eval(fb, m, k))
    return {'arms': ['fixed', 'tuned'], 'model': model, 'feature': feature, 'best_params': best_params,
            'best_inner_macro_f1': best_score, 'default_inner_macro_f1': default_score, 'trials': trials}, arrays


# ----------------------------------------------------------------------------- p0_2c

def unit_p0_2c_inner(ctx: p2.Context, model: str, k: int, device: str):
    assert ctx.target == 'major3'
    adapt = np.flatnonzero(ctx.gar['group_id'].isin(p2.garment_split()['adapt']).to_numpy())
    assert len(adapt) == 30
    gy = np.array([ctx.classes.index(v) for v in ctx.gar['label_major3'].to_numpy()[adapt]])
    gsrc = ctx.gar_src.take(adapt)
    none, rows = aug.AugConfig(), []
    for feature in feature_grid():
        try:
            sc, pg = [], []
            for j, fit, val in ctx.inner(k):
                fb, m = ctx.augmented_fit(model, feature, fit, none, [k, j], device)
                sc.append(ctx.inner_scores(fb, m, val, [2000 + k, j]))
                P = p2.proba(m, fb.transform(gsrc), ctx.n_cls)
                pg.append(float(P[np.arange(len(gy)), gy].mean()))
            rows.append({'feature': feature, 'model': model,
                         'inner_macro_f1_major3': float(np.mean([s['clean'] for s in sc])),
                         'chip_stress_accuracy_retained': float(np.mean([s['accuracy_stress']['chip_gain#0'] / max(s['accuracy_clean'], 1e-9)
                                                                         for s in sc])),
                         'white_swap_changed': float(np.mean([s['flip']['white_other#0'] for s in sc])),
                         'adapt6_fabric_only_mean_p_true': float(np.mean(pg))})
        except Exception as e:                                   # 한 표현의 실패는 기록하고 넘어간다(E-020에서도 일부 조합이 실패했다)
            rows.append({'feature': feature, 'model': model, 'error': f'{type(e).__name__}: {e}'})
    return {'rows': rows}, {'empty': np.zeros(1)}


def replay_selection(k: int) -> dict:
    """Outer Fold k의 Inner 기준만으로 후보 1·2를 고른다(D-056 규칙의 축약판)."""
    import pandas as pd
    from scipy.stats import rankdata
    cfg = p2.load_config()['p0_2']
    rows = []
    for model in cfg['replay_models']:
        stem = p2.OUT / 'p0_2c_inner' / 'cache' / f'{model}___k{k}'
        if not p2.is_done(stem):
            raise FileNotFoundError(f'p0_2c_inner 미완료: {stem.name}')
        rows += [r for r in json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))['rows'] if 'error' not in r]
    d = pd.DataFrame(rows)
    c1 = 'inner_macro_f1_major3'
    e = d[d[c1] >= d[c1].max() - cfg['replay_eligible_margin']].copy()
    sign = {'inner_macro_f1_major3': -1, 'chip_stress_accuracy_retained': -1, 'white_swap_changed': 1, 'adapt6_fabric_only_mean_p_true': -1}
    e['mean_rank'] = np.mean([rankdata(sign[c] * e[c].to_numpy(), method='average') for c in cfg['replay_criteria']], axis=0)
    e = e.sort_values(['mean_rank', c1], ascending=[True, False]).reset_index(drop=True)
    first = e.iloc[0]
    other = e[(e['model'] != 'tabicl') if first['model'] == 'tabicl' else (e['model'] == 'tabicl')]
    out = {'n_pool': int(len(d)), 'n_eligible': int(len(e)),
           'replay_1': {key: (first[key].item() if hasattr(first[key], 'item') else first[key]) for key in e.columns}}
    if len(other):
        second = other.iloc[0]
        out['replay_2'] = {key: (second[key].item() if hasattr(second[key], 'item') else second[key]) for key in e.columns}
    return out


def unit_p0_2c_outer(ctx: p2.Context, k: int, device: str):
    sel = replay_selection(k)
    train, _ = ctx.outer[k]
    arrays, arms = {}, []
    for arm in ('replay_1', 'replay_2'):
        if arm not in sel:
            continue
        fb, m = ctx.augmented_fit(sel[arm]['model'], sel[arm]['feature'], train, aug.AugConfig(), [k, 99], device)
        pack(arrays, arm, ctx.outer_eval(fb, m, k))
        arms.append(arm)
    return {'arms': arms, 'selection': sel}, arrays


# ----------------------------------------------------------------------------- p0_3

def unit_p0_3(ctx: p2.Context, model: str, feature: str, k: int, device: str):
    train, _ = ctx.outer[k]
    arrays, schemes = {}, list(ctx.cfg['p0_3']['schemes'])
    for scheme in schemes:
        w = p2.sample_weights(ctx.y[train], ctx.data.groups[train], scheme)
        fb, m = ctx.augmented_fit(model, feature, train, aug.AugConfig(), [k, 99], device, sample_weight=w)
        pack(arrays, scheme, ctx.outer_eval(fb, m, k))
    how = 'resample' if model in ctx.cfg['p0_3']['resample_models'] else 'sample_weight'
    return {'arms': schemes, 'weighting': how}, arrays


# ----------------------------------------------------------------------------- 실행

def units(stage: str, cfg: dict, args) -> list[dict]:
    folds = args.folds or [0, 1, 2, 3, 4]
    targets = args.targets or cfg['common']['targets']
    models = args.models or (cfg['p0_2']['replay_models'] if stage == 'p0_2c_inner' else cfg['common']['models'])
    if stage in ('p0_1', 'p0_3'):
        pairs = [(m, f) for m in models for f in cfg['common']['base_features']]
        if stage == 'p0_1':
            pairs += [tuple(p) for p in cfg['p0_1']['extra_pairs'] if p[0] in models]
        if args.features:
            pairs = [p for p in pairs if p[1] in args.features]
        return [{'model': m, 'feature': f, 'target': t, 'k': k, 'stem': f'{m}___{p2.safe(f)}___{t}___k{k}'}
                for t in targets for m, f in pairs for k in folds]
    if stage in ('p0_2b', 'p0_2c_outer'):
        return [{'target': t, 'k': k, 'stem': f'{t}___k{k}'} for t in targets for k in folds]
    if stage == 'p0_2c_inner':
        return [{'model': m, 'target': 'major3', 'k': k, 'stem': f'{m}___k{k}'} for m in models for k in folds]
    raise KeyError(stage)


def run_unit(stage: str, ctx: p2.Context, u: dict, device: str):
    if stage == 'p0_1':
        return unit_p0_1(ctx, u['model'], u['feature'], u['k'], device)
    if stage == 'p0_2b':
        return unit_p0_2b(ctx, u['k'], device)
    if stage == 'p0_2c_inner':
        return unit_p0_2c_inner(ctx, u['model'], u['k'], device)
    if stage == 'p0_2c_outer':
        return unit_p0_2c_outer(ctx, u['k'], device)
    if stage == 'p0_3':
        return unit_p0_3(ctx, u['model'], u['feature'], u['k'], device)
    raise KeyError(stage)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True, choices=['p0_1', 'p0_2b', 'p0_2c_inner', 'p0_2c_outer', 'p0_3'])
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
    cfg = p2.load_config()
    cache = p2.OUT / args.stage / 'cache'
    todo = [u for u in units(args.stage, cfg, args) if not p2.is_done(cache / u['stem'])]
    total = len(units(args.stage, cfg, args))
    log(f'{args.stage}: 전체 {total}개 단위 중 남은 {len(todo)}개 (device={args.device})')
    if args.list:
        return
    t_start, ctxs, n_fail = time.time(), {}, 0
    for i, u in enumerate(todo):
        if (time.time() - t_start) / 60 > args.max_minutes:
            log('시간 한도에 닿아 멈춘다. 같은 명령으로 이어서 실행할 수 있다.')
            break
        stem = cache / u['stem']
        if p2.is_done(stem):                                     # 다른 프로세스가 그사이에 끝냈다
            continue
        t0 = time.time()
        try:
            ctx = ctxs.get(u['target']) or ctxs.setdefault(u['target'], p2.Context(u['target']))
            meta, arrays = run_unit(args.stage, ctx, u, args.device)
            meta = {'stage': args.stage, 'experiment_id': cfg[args.stage[:4]]['experiment_id'],
                    **{key: v for key, v in u.items() if key != 'stem'}, **meta,
                    'device': args.device, 'seconds': round(time.time() - t0, 1), 'finished': datetime.now().isoformat(timespec='seconds'),
                    **ctx.provenance()}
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
