"""4단계 해석: 채널별 Permutation Importance, 채널 제거(Ablation), SHAP.

모두 Nested CV가 외부 Fold마다 고른 설정(신호 조합, 하이퍼파라미터)을 그대로 쓰고, 외부 평가 행에서만 계산한다.
채널을 섞거나 빼는 것은 전처리 이전의 물리 채널에 대해 한다(SNV·MSC 뒤의 변환값이 아니라 센서 채널 기준).
인접 채널의 상관이 높아 한 채널만 섞으면 실제로 없는 스펙트럼이 만들어진다. 그래서 채널 제거 결과를 함께 본다.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
from sklearn.metrics import f1_score

from . import config
from . import preprocessing as pp
from .experiment import Data
from .models import MODELS
from .splits import outer_splits


def load_fold_configs(model_key: str, target: str, region: str = 'all18') -> list[dict]:
    path = config.REPORTS_DIR / 'nested_v1' / f'{model_key}__{target}__{region}.json'
    return json.loads(path.read_text(encoding='utf-8'))['folds']


def fit_pipeline(spec, params, signal, data: Data, train, seed: int, device: str, columns=None):
    """학습 행으로 전처리와 모델을 적합해 (전처리기, 모델)을 돌려준다. columns로 채널 부분집합을 고를 수 있다."""
    basis, prep = signal
    X = data.X[basis] if columns is None else data.X[basis][:, columns]
    pre = pp.make_preprocessor(prep).fit(X[train])
    Xtr = np.asarray(pre.transform(X[train]), dtype=np.float32)
    model = spec.build(dict(params), seed, device)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if spec.uses_groups:
            model.fit(Xtr, data.y[train], data.groups[train])
        else:
            model.fit(Xtr, data.y[train])
    return pre, model


def _predict(pre, model, X) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(model.predict(np.asarray(pre.transform(X), dtype=np.float32))).astype(int).ravel()


def _f1(data: Data, idx, pred) -> float:
    return float(f1_score(data.y[idx], pred, labels=list(range(len(data.classes))), average='macro', zero_division=0))


def permutation_importance(model_key: str, target: str, n_repeats: int = 10, device: str = 'cpu', seed: int = 0) -> dict:
    """채널 하나를 평가 행 안에서 섞었을 때 Macro F1이 얼마나 떨어지는가(외부 Fold별 평균)."""
    spec, data = MODELS[model_key], Data(target)
    n_ch = len(config.WAVELENGTHS)
    drops = np.zeros((config.N_OUTER_FOLDS, n_ch))
    base_scores = []
    rng = np.random.default_rng(seed)
    for cfg, (k, train, test) in zip(load_fold_configs(model_key, target), outer_splits(data.groups, data.folds)):
        signal = pp.parse_signal(cfg['signal'])
        pre, model = fit_pipeline(spec, cfg['params'], signal, data, train, seed, device)
        Xte = data.X[signal[0]][test]
        base = _f1(data, test, _predict(pre, model, Xte))
        base_scores.append(base)
        for j in range(n_ch):
            scores = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
                scores.append(_f1(data, test, _predict(pre, model, Xp)))
            drops[k, j] = base - np.mean(scores)
    return {'model': model_key, 'target': target, 'method': 'permutation', 'n_repeats': n_repeats,
            'baseline_macro_f1_fold_mean': float(np.mean(base_scores)), 'wavelengths': list(config.WAVELENGTHS),
            'drop_mean': drops.mean(axis=0).tolist(), 'drop_sd_over_folds': drops.std(axis=0, ddof=1).tolist()}


def channel_ablation(model_key: str, target: str, device: str = 'cpu', seed: int = 0) -> dict:
    """채널 하나를 빼고 같은 설정으로 다시 학습했을 때 Macro F1 변화(외부 Fold별 평균). 설정은 다시 고르지 않는다."""
    spec, data = MODELS[model_key], Data(target)
    n_ch = len(config.WAVELENGTHS)
    drops = np.zeros((config.N_OUTER_FOLDS, n_ch))
    base_scores = []
    for cfg, (k, train, test) in zip(load_fold_configs(model_key, target), outer_splits(data.groups, data.folds)):
        signal = pp.parse_signal(cfg['signal'])
        params = dict(cfg['params'])
        if 'n_components' in params:                       # PLS 성분 수는 채널 수를 넘을 수 없다
            params['n_components'] = min(params['n_components'], n_ch - 1)
        pre, model = fit_pipeline(spec, params, signal, data, train, seed, device)
        base = _f1(data, test, _predict(pre, model, data.X[signal[0]][test]))
        base_scores.append(base)
        for j in range(n_ch):
            keep = [c for c in range(n_ch) if c != j]
            pre_j, model_j = fit_pipeline(spec, params, signal, data, train, seed, device, columns=keep)
            drops[k, j] = base - _f1(data, test, _predict(pre_j, model_j, data.X[signal[0]][test][:, keep]))
    return {'model': model_key, 'target': target, 'method': 'leave_one_channel_out_refit',
            'baseline_macro_f1_fold_mean': float(np.mean(base_scores)), 'wavelengths': list(config.WAVELENGTHS),
            'drop_mean': drops.mean(axis=0).tolist(), 'drop_sd_over_folds': drops.std(axis=0, ddof=1).tolist()}


def tree_shap(model_key: str, target: str, seed: int = 0) -> dict:
    """트리 모델의 SHAP(TreeExplainer). 외부 평가 행에서 채널별 평균 |SHAP|을 구한다.
    값은 Fold마다 선택된 전처리 뒤의 특징 공간에서 계산된다(채널 번호는 같다)."""
    import shap
    spec, data = MODELS[model_key], Data(target)
    n_ch = len(config.WAVELENGTHS)
    total, by_class, n = np.zeros(n_ch), np.zeros((len(data.classes), n_ch)), 0
    for cfg, (k, train, test) in zip(load_fold_configs(model_key, target), outer_splits(data.groups, data.folds)):
        signal = pp.parse_signal(cfg['signal'])
        pre, model = fit_pipeline(spec, cfg['params'], signal, data, train, seed, 'cpu')
        Xte = np.asarray(pre.transform(data.X[signal[0]][test]), dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            values = shap.TreeExplainer(model).shap_values(Xte)
        v = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)   # (n, 채널, 클래스)
        if v.ndim == 2:
            v = v[:, :, None]
        total += np.abs(v).mean(axis=2).sum(axis=0)
        if v.shape[2] == len(data.classes):
            by_class += np.abs(v).sum(axis=0).T
        n += len(test)
    return {'model': model_key, 'target': target, 'method': 'tree_shap_mean_abs', 'wavelengths': list(config.WAVELENGTHS),
            'mean_abs_shap': (total / n).tolist(),
            'mean_abs_shap_by_class': {c: (by_class[i] / n).tolist() for i, c in enumerate(data.classes)}}
