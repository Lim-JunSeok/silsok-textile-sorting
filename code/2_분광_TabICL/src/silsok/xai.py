"""E-024 설명 가능한 AI 도구: 묶음 Permutation, 이득(Calibration) 민감도, 밝기 바꿔치기, 칩 제거, 선형 기여, TreeSHAP, 사례 분해.

공통 원칙
  - 설정은 Nested CV가 외부 Fold마다 고른 것(신호 조합·하이퍼파라미터·시드)을 그대로 쓴다. 다시 고르지 않는다.
  - 중요도·민감도는 외부 Fold의 평가 행에서만 계산한다. 섭동은 전처리 이전의 물리 채널(모델이 받는 신호 기준)에 가한다.
  - 재현성 원단(재측정)은 그 MASTER가 학습에 없던 외부 Fold 모델에만 넣는다. 학습에는 쓰지 않는다.
  - 인접 채널의 상관이 높다. 한 채널을 섞거나 바꾸면 실제로는 없는 스펙트럼이 만들어지므로, 값은 "그 모델이 그 채널에
    얼마나 기대는가"이지 물리적 중요도가 아니다. 칩·영역 묶음 결과를 함께 본다.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import f1_score

from . import config, external
from . import preprocessing as pp
from .interpret import fit_pipeline
from .models import MODELS
from .splits import outer_splits

W = list(config.WAVELENGTHS)
CHIP_GROUPS = {chip: [W.index(w) for w in wl] for chip, wl in config.SENSOR_DEVICE.items()}
REGION_GROUPS = {'VIS': list(range(12)), 'NIR': list(range(12, 18))}
SINGLE_GROUPS = {str(w): [i] for i, w in enumerate(W)}
GROUP_SETS = {'chip': CHIP_GROUPS, 'region': REGION_GROUPS, 'channel': SINGLE_GROUPS}


def fold_models(model_key: str, target: str, white: str, device: str = 'cpu'):
    """외부 Fold마다 (k, 신호, 전처리기, 모델, data, train, test)를 낸다. 설정은 Nested CV 기록 그대로."""
    spec = MODELS[model_key]
    data = external.fabric_data(target, white)
    nested = external.fold_configs(model_key, target, white)
    seed = int(nested['seed'])
    dev = device if spec.gpu else 'cpu'
    for cfg, (k, train, test) in zip(nested['folds'], outer_splits(data.groups, data.folds)):
        assert cfg['outer_fold'] == k
        signal = pp.parse_signal(cfg['signal'])
        pre, model = fit_pipeline(spec, cfg['params'], signal, data, train, seed, dev)
        yield {'k': k, 'signal': signal, 'params': cfg['params'], 'pre': pre, 'model': model, 'data': data, 'train': train, 'test': test,
               'seed': seed, 'device': dev, 'spec': spec}


def predict_copies(pre, model, base: np.ndarray, copies: list[np.ndarray], n_classes: int, chunk_rows: int = 6000):
    """섭동한 사본들을 묶어서 예측한다. 묶음마다 섭동하지 않은 원본(base)을 함께 넣어, 사본의 예측을 "같은 호출 안의 원본 예측"과
    견준다(GPU 모델은 한 번에 넣는 행 수에 따라 확률이 조금 달라질 수 있다). 반환: [(사본 예측, 같은 호출의 원본 예측)], 원본 확률."""
    n = len(base)
    per_chunk = max(1, chunk_rows // n - 1)
    out, base_proba = [], None
    for i in range(0, len(copies), per_chunk):
        part = copies[i:i + per_chunk]
        pred, proba, _ = external.predict_proba(pre, model, np.vstack([base] + part), n_classes)
        if base_proba is None:
            base_proba = proba[:n]
        for j in range(len(part)):
            out.append((pred[(j + 1) * n:(j + 2) * n], pred[:n]))
    if base_proba is None:
        _, base_proba, _ = external.predict_proba(pre, model, base, n_classes)
    return out, base_proba


def permute_group(X: np.ndarray, cols: list[int], rng: np.random.Generator) -> np.ndarray:
    """cols의 채널들을 "한 덩어리로" 다른 행의 값과 바꾼다(묶음 안 채널 사이의 관계는 유지된다)."""
    Xp = X.copy()
    perm = rng.permutation(len(X))
    Xp[:, cols] = X[perm][:, cols]
    return Xp


def scale_channels(X: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """채널별 배율을 모든 행에 똑같이 곱한다(기준판·센서 이득이 달라진 상황의 모사)."""
    return X * np.asarray(gain, dtype=float)[None, :]


def swap_brightness(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """스펙트럼의 모양(채널 간 비율)은 두고 전체 크기(행 평균)만 다른 행의 것으로 바꾼다."""
    level = X.mean(axis=1)
    return X * (level[rng.permutation(len(X))] / level)[:, None]


def _f1(y, pred, n_classes) -> float:
    return float(f1_score(y, pred, labels=list(range(n_classes)), average='macro', zero_division=0))


SINGLE_PCT = (-4.0, -2.0, 2.0, 4.0)
RANDOM_SD_PCT = (0.5, 1.0, 2.0, 4.0)


def perturbation_plan(X: np.ndarray, rng: np.random.Generator, n_perm: int, n_random: int, n_swap: int):
    """한 Fold의 평가 행 X에 대한 섭동 사본 목록과 그 설명."""
    copies, meta = [], []
    for set_name, groups in GROUP_SETS.items():
        for g, cols in groups.items():
            for r in range(n_perm):
                copies.append(permute_group(X, cols, rng)); meta.append({'kind': f'permute_{set_name}', 'group': g, 'rep': r})
    for j, w in enumerate(W):
        for pct in SINGLE_PCT:
            gain = np.ones(len(W)); gain[j] = 1 + pct / 100
            copies.append(scale_channels(X, gain)); meta.append({'kind': 'gain_single_channel', 'group': str(w), 'pct': pct})
    for sd in RANDOM_SD_PCT:
        for r in range(n_random):
            gain = 1 + rng.normal(0, sd / 100, len(W))
            copies.append(scale_channels(X, gain)); meta.append({'kind': 'gain_random_all_channels', 'group': 'all', 'pct': sd, 'rep': r})
    for chip, cols in CHIP_GROUPS.items():                      # 칩 단위 이득(놓임새가 바뀐 상황, E-009)
        for pct in SINGLE_PCT:
            gain = np.ones(len(W)); gain[cols] = 1 + pct / 100
            copies.append(scale_channels(X, gain)); meta.append({'kind': 'gain_chip', 'group': chip, 'pct': pct})
    for r in range(n_swap):
        copies.append(swap_brightness(X, rng)); meta.append({'kind': 'brightness_swap', 'group': 'all', 'rep': r})
    return copies, meta


def evaluate_fold(fm: dict, rng: np.random.Generator, n_perm: int, n_random: int = 10, n_swap: int = 5) -> list[dict]:
    data, test = fm['data'], fm['test']
    n_cls = len(data.classes)
    X = data.X[fm['signal'][0]][test]
    y = data.y[test]
    copies, meta = perturbation_plan(X, rng, n_perm, n_random, n_swap)
    preds, _ = predict_copies(fm['pre'], fm['model'], X, copies, n_cls)
    rows = []
    for m, (p, b) in zip(meta, preds):
        rows.append({**m, 'outer_fold': fm['k'], 'signal': pp.signal_name(fm['signal']), 'n': int(len(y)),
                     'base_macro_f1': _f1(y, b, n_cls), 'macro_f1': _f1(y, p, n_cls), 'base_accuracy': float((b == y).mean()),
                     'accuracy': float((p == y).mean()), 'flip_rate': float((p != b).mean())})
    return rows


def group_refit(model_key: str, target: str, white: str, device: str = 'cpu') -> list[dict]:
    """칩 하나를 빼고(leave_one_chip_out) 또는 칩 하나만으로(chip_only) 같은 설정으로 다시 학습한 Macro F1. 설정은 다시 고르지 않는다."""
    spec = MODELS[model_key]
    data = external.fabric_data(target, white)
    nested = external.fold_configs(model_key, target, white)
    seed, dev, n_cls = int(nested['seed']), (device if spec.gpu else 'cpu'), len(data.classes)
    rows = []
    variants = [('all18', 'all', list(range(len(W))))]
    variants += [('leave_one_chip_out', chip, [c for c in range(len(W)) if c not in cols]) for chip, cols in CHIP_GROUPS.items()]
    variants += [('chip_only', chip, cols) for chip, cols in CHIP_GROUPS.items()]
    for cfg, (k, train, test) in zip(nested['folds'], outer_splits(data.groups, data.folds)):
        signal = pp.parse_signal(cfg['signal'])
        for kind, group, cols in variants:
            pre, model = fit_pipeline(spec, cfg['params'], signal, data, train, seed, dev, columns=cols)
            pred, _, _ = external.predict_proba(pre, model, data.X[signal[0]][test][:, cols], n_cls)
            rows.append({'kind': kind, 'group': group, 'n_channels': len(cols), 'outer_fold': k, 'signal': cfg['signal'],
                         'macro_f1': _f1(data.y[test], pred, n_cls), 'accuracy': float((pred == data.y[test]).mean())})
    return rows


# ----------------------------------------------------------------------------- 모델별 기여 분해

def linear_contributions(model, Z: np.ndarray, center: np.ndarray) -> np.ndarray:
    """로지스틱 회귀의 클래스 로짓에 대한 채널별 기여 (n, 채널, 클래스) = 계수 × (값 − 학습 평균). 전처리 뒤 공간."""
    coef = np.asarray(model.coef_, dtype=float)                        # (클래스, 채널)
    return (np.asarray(Z, dtype=float) - center)[:, :, None] * coef.T[None, :, :]


def tree_shap_values(model, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LightGBM 등 트리 모델의 SHAP (n, 채널, 클래스)과 기준값(클래스). 단위는 로짓(raw margin)."""
    import shap
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ex = shap.TreeExplainer(model)
        v = ex.shap_values(np.asarray(Z, dtype=np.float32))
    v = np.stack(v, axis=-1) if isinstance(v, list) else np.asarray(v)
    if v.ndim == 2:
        v = v[:, :, None]
    return v, np.atleast_1d(np.asarray(ex.expected_value, dtype=float))


def case_rows(fm: dict, model_key: str, rep, X_rep: dict) -> tuple[list[dict], list[dict]]:
    """이 Fold에서 빠져 있던 MASTER의 재현성 원단에 대해: (채널·칩·영역 바꿔 넣기 결과, 모델별 기여 분해)."""
    data = fm['data']
    basis = fm['signal'][0]
    n_cls = len(data.classes)
    row_of = {s: i for i, s in enumerate(data.sample_id)}
    rep_row = np.array([row_of[s] for s in rep['sample_id']])
    subs, contribs = [], []
    for i in np.flatnonzero(data.outer_fold[rep_row] == fm['k']):
        assert rep['split_group_id'][i] not in set(data.groups[fm['train']])
        x_o, x_n = data.X[basis][rep_row[i]].astype(float), X_rep[basis][i].astype(float)
        plan = [('original', 'none', x_o), ('remeasured', 'none', x_n)]
        for set_name, groups in GROUP_SETS.items():
            for g, cols in groups.items():
                a, b = x_o.copy(), x_n.copy()
                a[cols], b[cols] = x_n[cols], x_o[cols]
                plan += [(f'original_with_remeasured_{set_name}', g, a), (f'remeasured_with_original_{set_name}', g, b)]
        pred, proba, has = external.predict_proba(fm['pre'], fm['model'], np.vstack([p[2] for p in plan]), n_cls)
        base = {'physical_id': rep['physical_id'][i], 'y_true': data.y_label[rep_row[i]], 'outer_fold': fm['k'],
                'signal': pp.signal_name(fm['signal']), 'has_proba': bool(has)}
        t = data.classes.index(base['y_true'])
        for (kind, g, _), p, pr in zip(plan, pred, proba):
            subs.append({**base, 'input': kind, 'group': g, 'pred': data.classes[p], 'p_true': float(pr[t]),
                         **{f'proba_{c}': float(pr[j]) for j, c in enumerate(data.classes)}})
        Z = np.asarray(fm['pre'].transform(np.vstack([x_o, x_n])), dtype=float)
        if model_key == 'logreg':
            center = np.asarray(fm['pre'].transform(data.X[basis][fm['train']]), dtype=float).mean(axis=0)
            v = linear_contributions(fm['model'], Z, center)
        elif model_key in ('lightgbm', 'xgboost'):
            v, _ = tree_shap_values(fm['model'], Z)
        else:
            continue
        if v.shape[2] != n_cls:
            continue
        for j, w in enumerate(W):
            for c, cname in enumerate(data.classes):
                contribs.append({**base, 'wavelength': w, 'class': cname, 'x_original': float(x_o[j]), 'x_remeasured': float(x_n[j]),
                                 'z_original': float(Z[0, j]), 'z_remeasured': float(Z[1, j]),
                                 'contribution_original': float(v[0, j, c]), 'contribution_remeasured': float(v[1, j, c])})
    return subs, contribs
