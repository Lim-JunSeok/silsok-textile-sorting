"""실험 실행기: 고정 설정 평가(선별)와 Nested Grouped CV.

누수 방지 규칙
  - 전처리는 fit_predict 안에서 학습 행으로만 적합한다.
  - Nested CV에서 신호 조합과 하이퍼파라미터는 내부 3-Fold 점수로만 고른다. 외부 평가 행은 선택에 관여하지 않는다.
  - 선별(screen)은 외부 Fold 점수를 그대로 보여 주는 기술용 결과다. 거기서 최댓값을 고르면 낙관적이므로
    Nested CV의 탐색 범위를 줄이는 데 쓰지 않는다.
"""
from __future__ import annotations

import json
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import config
from . import preprocessing as pp
from .dataset import load_samples, training_pool
from .metrics import compute_metrics, group_bootstrap_ci, per_fold_summary
from .models import MODELS
from .source_verify import sha256_file
from .splits import inner_splits, load_folds, outer_splits


def git_commit() -> str:
    try:
        return subprocess.run(['git', '-C', str(config.PROJECT_ROOT), 'rev-parse', '--short', 'HEAD'],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def white_minus_dark(version: str = 'v1') -> pd.DataFrame:
    """배치(행) × 파장(열)의 White − Dark 기준값. 1단계 산출물 `reports/eda_v1/calibration_references.csv`에서 읽는다
    (원본 DB의 Calibration 스냅숏에서 뽑은 값)."""
    refs = pd.read_csv(config.REPORTS_DIR / f'eda_{version}' / 'calibration_references.csv')
    return refs.pivot(index='batch_no', columns='wavelength', values='white_minus_dark')[list(config.WAVELENGTHS)]


def common_white_reflectance(refl: np.ndarray, batch: np.ndarray, region: str = 'all18', version: str = 'v1') -> np.ndarray:
    """(Raw − Dark) / 평균(White − Dark) × 100. 배치별 White로 나눈 반사율에 (자기 배치 White ÷ 평균 White)를 곱해 얻는다."""
    wmd = white_minus_dark(version)[list(config.REGIONS[region])]
    return refl * wmd.loc[batch].to_numpy() / wmd.to_numpy().mean(axis=0)


class Data:
    """한 목표·영역에 대한 입력 묶음. 분광 컬럼만 담는다."""

    def __init__(self, target: str, region: str = 'all18', version: str = 'v1', white: str = 'per_batch'):
        s = training_pool(load_samples(version))
        self.target, self.region, self.version, self.white = target, region, version, white
        self.classes = list(config.TARGETS[target])
        self.sample_id = s['sample_id'].to_numpy()
        self.groups = s['split_group_id'].to_numpy()
        self.batch = s['calibration_batch_no'].to_numpy()
        self.minor5 = s['label_minor5'].to_numpy()
        self.y_label = s[f'label_{target}'].to_numpy()
        self.y = np.array([self.classes.index(v) for v in self.y_label])
        self.X = {b: s[config.feature_columns(b, region)].to_numpy(dtype=float) for b in pp.BASES}
        if white == 'common':
            # 교란 점검용 대안 신호: 배치별 White 기준값 대신 네 배치의 평균 White로 나눈 반사율(D-035).
            self.X['refl'] = common_white_reflectance(self.X['refl'], self.batch, region)
        elif white != 'per_batch':
            raise KeyError(f'알 수 없는 white 설정: {white}')
        self.folds = load_folds(version)
        fold_of = dict(zip(self.folds['group_id'], self.folds['outer_fold']))
        self.outer_fold = np.array([fold_of[g] for g in self.groups])
        manifest = json.loads((config.DERIVED_DIR / version / 'dataset_manifest.json').read_text(encoding='utf-8'))
        self.provenance = {
            'data_version': version,
            'samples_content_sha256': manifest['outputs']['samples']['content_sha256'],
            'folds_sha256': sha256_file(config.SPLITS_DIR / f'folds_{version}_master.csv'),
            'white_reference': white,
        }


def fit_predict(spec, params: dict, signal, data: Data, train: np.ndarray, test: np.ndarray, seed: int, device: str,
                X_override: dict | None = None):
    """학습 행으로 전처리와 모델을 적합하고 평가 행의 (예측, 확률 또는 None)을 돌려준다."""
    basis, prep = signal
    X = (X_override or data.X)[basis]
    pre = pp.make_preprocessor(prep).fit(X[train])
    Xtr, Xte = np.asarray(pre.transform(X[train]), dtype=np.float32), np.asarray(pre.transform(X[test]), dtype=np.float32)
    model = spec.build(dict(params), seed, device)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if spec.uses_groups:
            model.fit(Xtr, data.y[train], data.groups[train])
        else:
            model.fit(Xtr, data.y[train])
        pred = np.asarray(model.predict(Xte)).astype(int).ravel()
        proba = None
        if hasattr(model, 'predict_proba'):
            try:
                proba = np.asarray(model.predict_proba(Xte), dtype=float)
            except Exception:
                proba = None
    return pred, proba


def _macro_f1(data: Data, idx: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(data.y[idx], pred, labels=list(range(len(data.classes))), average='macro', zero_division=0))


def inner_score(spec, params, signal, data: Data, outer_fold: int, seed: int, device: str) -> float:
    scores = []
    for _, fit, val in inner_splits(data.groups, data.folds, outer_fold):
        pred, _ = fit_predict(spec, params, signal, data, fit, val, seed, device)
        scores.append(_macro_f1(data, val, pred))
    return float(np.mean(scores))


def summarize(data: Data, pred: np.ndarray, bootstrap: bool = True) -> dict:
    y_pred = np.array(data.classes)[pred]
    m = compute_metrics(data.y_label, y_pred, data.classes, data.groups)
    per_master = m.pop('per_master_accuracy')
    m['per_fold'] = per_fold_summary(data.y_label, y_pred, data.outer_fold, data.classes)
    if bootstrap:
        m['bootstrap'] = group_bootstrap_ci(data.y_label, y_pred, data.groups, data.classes, n_boot=1000)
    # 교란 진단용: 나일론 시료의 정답 재현율을 Calibration 배치별로 본다.
    truth = 'nylon' if data.target == 'minor5' else 'synthetic'
    ny = data.minor5 == 'nylon'
    m['nylon_recall_by_batch'] = {str(b): float((y_pred[ny & (data.batch == b)] == truth).mean()) for b in (2, 3)}
    m['worst_masters'] = dict(sorted(per_master.items(), key=lambda kv: kv[1])[:5])
    return m


# ----------------------------------------------------------------------------- 선별(기술용)

def run_screen(model_key: str, target: str, region: str = 'all18', device: str = 'cpu', seed: int = 0,
               out_dir: Path | None = None, white: str = 'per_batch') -> pd.DataFrame:
    """기본 설정으로 모든 신호 조합을 외부 5-Fold에서 한 번씩 평가한다(튜닝 없음)."""
    spec, data = MODELS[model_key], Data(target, region, white=white)
    out_dir = out_dir or (config.REPORTS_DIR / 'screening_v1')
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'{model_key}__{target}__{region}.csv'
    if out.exists():
        return pd.read_csv(out)
    rows = []
    for signal in spec.signals:
        t0 = time.time()
        pred = np.full(len(data.y), -1)
        for _, train, test in outer_splits(data.groups, data.folds):
            pred[test], _ = fit_predict(spec, spec.defaults, signal, data, train, test, seed, device)
        m = summarize(data, pred, bootstrap=False)
        rows.append({'model': model_key, 'target': target, 'region': region, 'basis': signal[0], 'preprocess': signal[1],
                     'macro_f1': m['macro_f1'], 'macro_f1_fold_mean': m['per_fold']['macro_f1_mean'],
                     'macro_f1_fold_sd': m['per_fold']['macro_f1_sd'], 'balanced_accuracy': m['balanced_accuracy'],
                     'accuracy': m['accuracy'], 'master_weighted_macro_f1': m['master_weighted_macro_f1'],
                     'nylon_recall_batch2': m['nylon_recall_by_batch']['2'], 'nylon_recall_batch3': m['nylon_recall_by_batch']['3'],
                     **{f'recall_{c}': v for c, v in m['recall'].items()}, 'seconds': round(time.time() - t0, 1)})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, encoding='utf-8-sig')
    return df


# ----------------------------------------------------------------------------- Nested CV

def _tune_outer_fold(spec, data: Data, k: int, seed: int, device: str, n_trials: int, top_signals: int) -> dict:
    """외부 Fold k의 학습 그룹 안에서만 신호 조합과 하이퍼파라미터를 고른다."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # A. 기본 설정으로 모든 신호 조합의 내부 점수
    stage_a = {pp.signal_name(s): inner_score(spec, spec.defaults, s, data, k, seed, device) for s in spec.signals}
    ranked = sorted(stage_a, key=stage_a.get, reverse=True)
    best = {'signal': ranked[0], 'params': dict(spec.defaults), 'inner_macro_f1': stage_a[ranked[0]], 'source': 'default'}
    trials = []
    # B. 상위 신호 조합에서 하이퍼파라미터 탐색
    if spec.space is not None and n_trials > 0:
        candidates = ranked[:top_signals]

        def objective(trial):
            signal = trial.suggest_categorical('signal', candidates)
            params = spec.space(trial)
            trial.set_user_attr('params', params)
            return inner_score(spec, params, pp.parse_signal(signal), data, k, seed, device)

        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed + k))
        study.optimize(objective, n_trials=n_trials, catch=(Exception,))
        for t in study.trials:
            if t.value is not None:
                trials.append({'signal': t.params['signal'], 'params': t.user_attrs['params'], 'inner_macro_f1': t.value})
        if trials:
            top = max(trials, key=lambda r: r['inner_macro_f1'])
            if top['inner_macro_f1'] > best['inner_macro_f1']:
                best = {**top, 'source': 'optuna'}
    return {'outer_fold': k, 'best': best, 'stage_a': stage_a, 'n_trials_done': len(trials), 'trials': trials}


def run_nested(model_key: str, target: str, region: str = 'all18', device: str = 'cpu', seed: int = 0,
               n_trials: int | None = None, top_signals: int = 3, out_dir: Path | None = None, white: str = 'per_batch') -> dict:
    spec, data = MODELS[model_key], Data(target, region, white=white)
    out_dir = out_dir or (config.REPORTS_DIR / 'nested_v1')
    cache = out_dir / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    stem = f'{model_key}__{target}__{region}'
    result_path = out_dir / f'{stem}.json'
    if result_path.exists():
        return json.loads(result_path.read_text(encoding='utf-8'))
    n_trials = spec.n_trials if n_trials is None else n_trials
    t0 = time.time()
    pred = np.full(len(data.y), -1)
    proba = np.full((len(data.y), len(data.classes)), np.nan)
    fold_records = []
    for k, train, test in outer_splits(data.groups, data.folds):
        fold_file = cache / f'{stem}__fold{k}.json'
        if fold_file.exists():
            rec = json.loads(fold_file.read_text(encoding='utf-8'))
        else:
            tf = time.time()
            rec = _tune_outer_fold(spec, data, k, seed, device, n_trials, top_signals)
            p, pr = fit_predict(spec, rec['best']['params'], pp.parse_signal(rec['best']['signal']), data, train, test, seed, device)
            rec.update({'test_pred': p.tolist(), 'test_proba': None if pr is None else np.round(pr, 5).tolist(),
                        'outer_macro_f1': _macro_f1(data, test, p), 'seconds': round(time.time() - tf, 1)})
            fold_file.write_text(json.dumps(rec, ensure_ascii=False), encoding='utf-8')
        pred[test] = rec['test_pred']
        if rec['test_proba'] is not None:
            proba[test] = rec['test_proba']
        fold_records.append({'outer_fold': k, **rec['best'], 'outer_macro_f1': rec['outer_macro_f1'],
                             'n_trials_done': rec['n_trials_done'], 'seconds': rec['seconds'],
                             'stage_a_top3': dict(sorted(rec['stage_a'].items(), key=lambda kv: -kv[1])[:3])})
        print(f"[{stem}] fold {k}: {rec['best']['signal']} inner {rec['best']['inner_macro_f1']:.3f} -> outer {rec['outer_macro_f1']:.3f} "
              f"({rec['seconds']}s)", flush=True)
    preds = pd.DataFrame({'sample_id': data.sample_id, 'group_id': data.groups, 'outer_fold': data.outer_fold,
                          'y_true': data.y_label, 'y_pred': np.array(data.classes)[pred]})
    for i, c in enumerate(data.classes):
        preds[f'proba_{c}'] = proba[:, i]
    preds.to_csv(out_dir / f'{stem}__predictions.csv', index=False, encoding='utf-8-sig')
    result = {
        'model': model_key, 'model_name': spec.name, 'target': target, 'region': region, 'seed': seed, 'device': device,
        'n_trials_per_fold': n_trials, 'top_signals': top_signals, 'signals_searched': [pp.signal_name(s) for s in spec.signals],
        'selection_data': 'inner 3-fold of each outer training set only',
        'metrics': summarize(data, pred),
        'inner_macro_f1_mean': float(np.mean([f['inner_macro_f1'] for f in fold_records])),
        'folds': fold_records, 'seconds': round(time.time() - t0, 1), 'git_commit': git_commit(),
        'finished_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), **data.provenance,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    return result


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['screen', 'nested', 'both'], required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--target', required=True)
    ap.add_argument('--region', default='all18')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-trials', type=int, default=None)
    ap.add_argument('--out-dir', type=Path, default=None)
    ap.add_argument('--white', choices=['per_batch', 'common'], default='per_batch')
    a = ap.parse_args()
    if a.mode in ('screen', 'both'):
        df = run_screen(a.model, a.target, a.region, a.device, out_dir=a.out_dir, white=a.white)
        print(df[['basis', 'preprocess', 'macro_f1', 'macro_f1_fold_sd', 'accuracy', 'seconds']].round(3).to_string(index=False), flush=True)
    if a.mode in ('nested', 'both'):
        r = run_nested(a.model, a.target, a.region, a.device, n_trials=a.n_trials, out_dir=a.out_dir, white=a.white)
        m = r['metrics']
        print(f"[{a.model} {a.target} {a.region}] macro_f1 {m['macro_f1']:.3f} (folds {m['per_fold']['macro_f1_mean']:.3f}"
              f"±{m['per_fold']['macro_f1_sd']:.3f}) acc {m['accuracy']:.3f} in {r['seconds']}s")


if __name__ == '__main__':
    main()
