"""멀티모달 융합 준비(E-027): 센서별 예측·특징 파일의 공통 스키마, 검증, 융합 방법, 7개 조합 평가.

센서: 분광(AS7265x) `spectral`, 현미경(Macro Microscope) `microscope`, 유전율(FDC1004 정전용량) `dielectric`.
대분류 확률의 열 순서는 모든 센서에서 [Cotton, Single Synthetic, Blend] = config.MAJOR3_CLASSES(natural, synthetic, blend)다.

누수 방지 규칙
  - 모든 센서가 같은 Fold 파일(splits/folds_v1_master.csv)을 MASTER_ID로 조인해 쓴다. 예측 파일의 outer_fold는 "그 행을
    평가 행으로 두고 만든 예측(OOF)"이라는 뜻이다.
  - 융합 가중치·Stacking 모델은 Outer Fold k의 평가 행을 보지 않고 정한다. 센서가 Inner OOF 예측(split='inner_oof',
    for_outer_fold=k)을 함께 내면 그것으로 적합하고(엄밀), 없으면 나머지 Outer Fold의 OOF로 적합한다(교차 적합 근사.
    그 OOF를 만든 기본 모델은 Fold k의 행으로도 학습됐으므로 엄밀한 Nested는 아니다. 결과에 meta_fit으로 표시한다).
  - 특징 수준 융합(Concat+MLP, Gated, GMU)은 Outer Fold의 학습 행으로만 표준화·학습하고 조기 종료용 검증도 그룹 단위로 뗀다.
  - 센서마다 시료 집합이 다르면 비교는 공통 시료 집합(교집합)에서 하고 그 크기와 빠진 ID를 함께 보고한다.

이 모듈은 실제 현미경·유전율 데이터 없이 작성됐다. 합성 값으로는 동작만 검사했고(tests/test_fusion.py) 성능 수치는 없다.
"""
from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .metrics import compute_metrics, group_bootstrap_ci, per_fold_summary

SENSORS = ('spectral', 'microscope', 'dielectric')
SENSOR_KO = {'spectral': '분광', 'microscope': '현미경', 'dielectric': '유전율'}
CLASSES = tuple(config.MAJOR3_CLASSES)                       # natural, synthetic, blend
CLASS_DISPLAY = ('Cotton', 'Single Synthetic', 'Blend')      # 팀 공통 표기. 순서는 CLASSES와 같다
PROB_COLUMNS = ('p_cotton', 'p_single_synthetic', 'p_blend')
LABEL_ALIASES = {'natural': 'natural', 'cotton': 'natural', 'synthetic': 'synthetic', 'single_synthetic': 'synthetic', 'blend': 'blend'}
REQUIRED_COLUMNS = ('sensor', 'sample_id', 'group_id', *PROB_COLUMNS)
OPTIONAL_COLUMNS = ('repeat_id', 'outer_fold', 'y_true', 'split', 'for_outer_fold', 'model', 'data_role', 'note')
SPLIT_OUTER, SPLIT_INNER, SPLIT_EXTERNAL = 'outer_oof', 'inner_oof', 'external'
ID_DTYPES = {'sensor': str, 'sample_id': str, 'group_id': str, 'repeat_id': str, 'y_true': str, 'split': str, 'model': str}
FEATURE_PREFIX = 'f_'
COMBINATIONS = tuple(c for r in (1, 2, 3) for c in itertools.combinations(SENSORS, r))    # 7개
LATE_METHODS = ('equal_weight', 'weighted', 'stacking_lr')
FEATURE_METHODS = ('concat_mlp', 'gated', 'gmu')
SCHEMA = {
    'probability_order': list(CLASS_DISPLAY), 'probability_columns': list(PROB_COLUMNS), 'class_codes': list(CLASSES),
    'required_columns': list(REQUIRED_COLUMNS),
    'optional_columns': {
        'repeat_id': '같은 시료를 여러 번 잰 경우의 반복 ID. 있으면 시료 단위로 확률을 평균한다',
        'outer_fold': '공통 Fold 파일의 outer_fold(0~4). 원단 OOF 예측에는 필수. 의류 등 외부 평가 행은 비운다',
        'y_true': 'natural/synthetic/blend (cotton, single_synthetic도 허용). 있으면 공통 정답과 대조한다',
        'split': "outer_oof(기본) | inner_oof | external",
        'for_outer_fold': 'split=inner_oof일 때, 이 예측이 어느 Outer Fold의 학습 세트 안에서 만든 Inner OOF인지',
        'model': '센서 안에서 쓴 모델 이름(기록용)', 'data_role': '기록용', 'note': '기록용'},
    'id_rule': 'sample_id=COLOR_ID(문자열), group_id=MASTER_ID(원단) 또는 GARMENT_ID(의류). 접두사·행 번호로 추정하지 않는다',
    'feature_file': f"특징 수준 융합용: sensor, sample_id, group_id, (repeat_id), 그리고 '{FEATURE_PREFIX}'로 시작하는 수치 열",
}


class FusionInputError(ValueError):
    """센서 예측·특징 파일이 공통 스키마를 지키지 않았을 때."""


# ----------------------------------------------------------------------------- 읽기와 검증

def read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=ID_DTYPES, encoding='utf-8-sig', keep_default_na=True)
    for c in ('repeat_id', 'split', 'y_true', 'model'):
        if c in df.columns:
            df[c] = df[c].where(df[c].notna(), None)
    return df


def truth_from_folds(folds: pd.DataFrame) -> pd.DataFrame:
    """공통 Fold 파일에서 그룹(MASTER)별 정답과 Outer Fold를 뽑는다."""
    return folds[['group_id', 'label_major3', 'outer_fold']].astype({'group_id': str}).set_index('group_id')


def normalize_labels(y) -> np.ndarray:
    y = pd.Series(y, dtype=object)
    bad = sorted(set(y.dropna()) - set(LABEL_ALIASES))
    if bad:
        raise FusionInputError(f'알 수 없는 y_true 값: {bad[:5]}')
    return y.map(LABEL_ALIASES).to_numpy()


def validate_predictions(df: pd.DataFrame, truth: pd.DataFrame | None = None, require_fold: bool = True,
                         prob_tolerance: float = 1e-3) -> dict:
    """한 센서의 예측 표를 검사해 {'ok', 'errors', 'warnings', 'summary'}를 돌려준다. 고치지 않고 보고만 한다.

    truth: 그룹 ID를 색인으로 하고 label_major3, outer_fold 열을 가진 표(원단은 truth_from_folds). 주면 미등록 그룹,
    Fold 불일치, 라벨 불일치를 본다."""
    errors, warn = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return {'ok': False, 'errors': [f'필수 열 없음: {missing}'], 'warnings': [], 'summary': {}}
    unknown = [c for c in df.columns if c not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS and not c.startswith(('p_', FEATURE_PREFIX))]
    if unknown:
        warn.append(f'스키마에 없는 열(무시): {unknown}')
    sensors = sorted(set(df['sensor'].dropna()))
    if len(sensors) != 1 or sensors[0] not in SENSORS:
        errors.append(f'sensor 값은 {SENSORS} 중 하나로 통일해야 한다: {sensors}')
    for c in ('sample_id', 'group_id'):
        if df[c].isna().any() or (df[c].astype(str).str.strip() == '').any():
            errors.append(f'{c}에 빈 값 {int(df[c].isna().sum())}건')
        if not all(isinstance(v, str) for v in df[c].dropna()):
            errors.append(f'{c}는 문자열이어야 한다(read_table로 읽는다)')
    split = df['split'].fillna(SPLIT_OUTER) if 'split' in df.columns else pd.Series(SPLIT_OUTER, index=df.index)
    bad_split = sorted(set(split) - {SPLIT_OUTER, SPLIT_INNER, SPLIT_EXTERNAL})
    if bad_split:
        errors.append(f'알 수 없는 split 값: {bad_split}')
    key = [df['sample_id'], split]
    if 'repeat_id' in df.columns:
        key.append(df['repeat_id'].fillna(''))
    if 'for_outer_fold' in df.columns:
        key.append(df['for_outer_fold'].fillna(-1))
    dup = pd.concat(key, axis=1).duplicated(keep=False)
    if dup.any():
        errors.append(f"중복 ID {int(dup.sum())}행 (예: {df.loc[dup, 'sample_id'].unique()[:5].tolist()}). 반복 측정은 repeat_id로 구분한다")
    per_sample_groups = df.groupby('sample_id')['group_id'].nunique()
    if (per_sample_groups > 1).any():
        errors.append(f'한 sample_id가 여러 group_id에 걸침: {per_sample_groups[per_sample_groups > 1].index[:5].tolist()}')
    P = df[list(PROB_COLUMNS)].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(P).all():
        errors.append(f'확률에 결측·비수치 {int((~np.isfinite(P)).any(axis=1).sum())}행')
    else:
        if (P < -1e-9).any() or (P > 1 + 1e-9).any():
            errors.append('확률이 0~1 범위를 벗어남')
        off = np.abs(P.sum(axis=1) - 1.0) > prob_tolerance
        if off.any():
            errors.append(f'확률 합이 1이 아닌 행 {int(off.sum())}건 (허용 오차 {prob_tolerance})')
    y = None
    if 'y_true' in df.columns and df['y_true'].notna().any():
        try:
            y = normalize_labels(df['y_true'])
        except FusionInputError as e:
            errors.append(str(e))
        else:
            n_lab = pd.DataFrame({'s': df['sample_id'], 'y': y}).dropna().groupby('s')['y'].nunique()
            if (n_lab > 1).any():
                errors.append(f'한 시료 안에서 y_true가 다름: {n_lab[n_lab > 1].index[:5].tolist()}')
    outer = split == SPLIT_OUTER
    has_fold = 'outer_fold' in df.columns and df.loc[outer, 'outer_fold'].notna().all()
    if require_fold and outer.any() and not has_fold:
        errors.append('outer_oof 행에 outer_fold가 비어 있다')
    if has_fold and outer.any():
        g_fold = df.loc[outer].groupby('group_id')['outer_fold'].nunique()
        if (g_fold > 1).any():
            errors.append(f'한 그룹이 여러 Outer Fold에 걸침(그룹 누수): {g_fold[g_fold > 1].index[:5].tolist()}')
    if (split == SPLIT_INNER).any():
        if 'for_outer_fold' not in df.columns or df.loc[split == SPLIT_INNER, 'for_outer_fold'].isna().any():
            errors.append('inner_oof 행에는 for_outer_fold가 있어야 한다')
        elif 'outer_fold' in df.columns:
            leak = (split == SPLIT_INNER) & df['outer_fold'].notna() & (pd.to_numeric(df['outer_fold'], errors='coerce') == pd.to_numeric(df['for_outer_fold'], errors='coerce'))
            if leak.any():
                errors.append(f'inner_oof 행 {int(leak.sum())}건이 자기 Outer Fold의 평가 그룹에 속한다(누수)')
    if truth is not None and outer.any():
        groups = df.loc[outer, 'group_id'].astype(str)
        unknown_groups = sorted(set(groups) - set(truth.index))
        if unknown_groups:
            errors.append(f'공통 Fold 파일에 없는 그룹 {len(unknown_groups)}개: {unknown_groups[:5]}')
        known = groups.isin(truth.index)
        if has_fold and known.any():
            mism = pd.to_numeric(df.loc[outer, 'outer_fold'][known]).to_numpy() != truth.loc[groups[known], 'outer_fold'].to_numpy()
            if mism.any():
                errors.append(f'outer_fold가 공통 Fold 파일과 다른 행 {int(mism.sum())}건 (다른 분할을 썼다)')
        if y is not None and known.any():
            yy = pd.Series(y, index=df.index)[outer][known]
            lab = yy.notna().to_numpy()
            mism = yy.to_numpy()[lab] != truth.loc[groups[known], 'label_major3'].to_numpy()[lab]
            if mism.any():
                errors.append(f"y_true가 공통 정답과 다른 행 {int(mism.sum())}건 (예: {df.loc[outer][known][lab][mism]['sample_id'].unique()[:5].tolist()})")
    summary = {'sensor': sensors[0] if len(sensors) == 1 else None, 'rows': int(len(df)), 'samples': int(df['sample_id'].nunique()),
               'groups': int(df['group_id'].nunique()), 'rows_by_split': split.value_counts().to_dict(),
               'max_repeats_per_sample': int(df[outer].groupby('sample_id').size().max()) if outer.any() else 0}
    return {'ok': not errors, 'errors': errors, 'warnings': warn, 'summary': summary}


def require_valid(df: pd.DataFrame, name: str = '', **kw) -> dict:
    report = validate_predictions(df, **kw)
    if not report['ok']:
        raise FusionInputError(f"{name or '예측 파일'} 검증 실패: " + ' / '.join(report['errors']))
    return report


def aggregate_repeats(df: pd.DataFrame, split: str = SPLIT_OUTER, for_outer_fold: int | None = None) -> pd.DataFrame:
    """반복 측정 행을 시료 단위로 줄인다: 확률의 산술 평균 뒤 합이 1이 되게 다시 나눈다. sample_id를 색인으로 돌려준다.
    센서마다 반복 횟수가 달라도(예: 분광 1, 현미경 5, 유전율 3) 시료당 한 행으로 맞춘다."""
    s = df['split'].fillna(SPLIT_OUTER) if 'split' in df.columns else pd.Series(SPLIT_OUTER, index=df.index)
    m = s == split
    if for_outer_fold is not None:
        m &= pd.to_numeric(df['for_outer_fold'], errors='coerce') == for_outer_fold
    d = df[m]
    agg = {**{c: 'mean' for c in PROB_COLUMNS}, 'group_id': 'first'}
    for c in ('outer_fold', 'y_true'):
        if c in d.columns:
            agg[c] = 'first'
    out = d.groupby('sample_id', sort=True).agg(agg)
    out['n_repeats'] = d.groupby('sample_id', sort=True).size()
    P = out[list(PROB_COLUMNS)].to_numpy(dtype=float)
    out[list(PROB_COLUMNS)] = P / P.sum(axis=1, keepdims=True)
    return out


def coverage_report(tables: dict[str, pd.DataFrame]) -> dict:
    """센서별(시료 단위 표) 시료 수, 공통(교집합) 시료 수, 센서별로 빠진 ID."""
    ids = {s: set(t.index) for s, t in tables.items()}
    union = set().union(*ids.values()) if ids else set()
    common = set.intersection(*ids.values()) if ids else set()
    return {'sensors': sorted(ids), 'n_by_sensor': {s: len(v) for s, v in ids.items()}, 'n_union': len(union), 'n_common': len(common),
            'missing_by_sensor': {s: sorted(union - v) for s, v in ids.items()},
            'n_missing_by_sensor': {s: len(union - v) for s, v in ids.items()}}


def check_cross_sensor(tables: dict[str, pd.DataFrame]) -> list[str]:
    """센서 사이의 불일치(같은 시료의 그룹·Fold·정답이 다름)를 찾는다."""
    errors = []
    for a, b in itertools.combinations(sorted(tables), 2):
        common = tables[a].index.intersection(tables[b].index)
        for col, what in (('group_id', '그룹'), ('outer_fold', 'Outer Fold'), ('y_true', '정답')):
            if col in tables[a].columns and col in tables[b].columns:
                va, vb = tables[a].loc[common, col], tables[b].loc[common, col]
                both = va.notna() & vb.notna()
                diff = (va[both].astype(str) != vb[both].astype(str))
                if col == 'outer_fold':
                    diff = pd.to_numeric(va[both]) != pd.to_numeric(vb[both])
                if col == 'y_true':
                    diff = pd.Series(normalize_labels(va[both]), index=va[both].index) != pd.Series(normalize_labels(vb[both]), index=vb[both].index)
                if diff.any():
                    errors.append(f'{a}와 {b}의 {what} 불일치 {int(diff.sum())}건 (예: {diff[diff].index[:5].tolist()})')
    return errors


# ----------------------------------------------------------------------------- 확률 수준(Late) 융합

def _clip_log(P: np.ndarray) -> np.ndarray:
    return np.log(np.clip(P, 1e-6, 1.0))


def equal_weight(probas: list[np.ndarray]) -> np.ndarray:
    """확률의 산술 평균."""
    return np.mean(np.stack(probas), axis=0)


def weighted_average(probas: list[np.ndarray], weights) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return np.tensordot(w, np.stack(probas), axes=1)


def available_average(probas: list[np.ndarray | None], weights=None) -> np.ndarray:
    """누락 센서 처리(재정규화): None인 센서를 빼고 남은 센서의 가중치를 합이 1이 되게 다시 나눈다."""
    keep = [i for i, p in enumerate(probas) if p is not None]
    if not keep:
        raise FusionInputError('쓸 수 있는 센서가 하나도 없다')
    w = np.ones(len(probas)) if weights is None else np.asarray(weights, dtype=float)
    return weighted_average([probas[i] for i in keep], w[keep])


def simplex_grid(n: int, step: float = 0.1) -> np.ndarray:
    k = int(round(1 / step))
    return np.array([c for c in itertools.product(range(k + 1), repeat=n) if sum(c) == k], dtype=float) / k


def fit_late_weights(probas: list[np.ndarray], y: np.ndarray, step: float = 0.1) -> np.ndarray:
    """학습 쪽 OOF 확률에서 로그 손실이 가장 작은 가중치(단순체 격자). y는 0..K-1 정수. 동률이면 균등에 가까운 쪽."""
    stack, y = np.stack(probas), np.asarray(y)
    grid = simplex_grid(len(probas), step)
    loss = np.array([-np.mean(np.log(np.clip(np.tensordot(w, stack, axes=1)[np.arange(len(y)), y], 1e-9, 1))) for w in grid])
    spread = np.abs(grid - 1 / len(probas)).sum(axis=1)
    return grid[np.lexsort((spread, np.round(loss, 10)))[0]]


def fit_stacking_lr(probas: list[np.ndarray], y: np.ndarray, C: float = 1.0):
    """센서별 로그 확률을 이어 붙인 것에 다항 로지스틱 회귀를 적합한다(학습 쪽 OOF로만). C는 고정값이다."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=2000).fit(np.hstack([_clip_log(p) for p in probas]), y)


def predict_stacking_lr(model, probas: list[np.ndarray], n_classes: int = len(CLASSES)) -> np.ndarray:
    out = np.zeros((len(probas[0]), n_classes))
    out[:, np.asarray(model.classes_).astype(int)] = model.predict_proba(np.hstack([_clip_log(p) for p in probas]))
    return out


# ----------------------------------------------------------------------------- 특징 수준 융합

class _Standardizer:
    def fit(self, X):
        self.mu_, self.sd_ = X.mean(axis=0), X.std(axis=0)
        self.sd_ = np.where(self.sd_ > 0, self.sd_, 1.0)
        return self

    def transform(self, X):
        return ((X - self.mu_) / self.sd_).astype(np.float32)


class FeatureFusionClassifier:
    """특징 수준 융합 3종. X는 {센서: (n, d_s) 배열}이고 mask는 {센서: (n,) bool}(False = 그 시료에 그 센서가 없음)다.

    kind='concat_mlp' : 표준화한 특징(없는 센서는 0)과 센서 존재 표시를 이어 붙여 MLP.
    kind='gated'      : 센서별 작은 분류기의 로짓을, 전체 특징(맥락)을 보는 게이트의 softmax 가중치로 섞는다(Context-aware Gated Fusion).
    kind='gmu'        : Gated Multimodal Unit(Arevalo et al., 2017)을 센서 3개로 넓힌 형태. h_s = tanh(W_s x_s),
                        z = softmax_s(W_z [x_1..x_S]) (은닉 차원별), h = Σ z_s h_s → 선형 분류기.
    없는 센서는 게이트에서 −inf로 가려 가중치 0이 된다. 표준화와 조기 종료용 검증 세트(그룹 단위)는 fit에 들어온 행만 쓴다.
    """

    def __init__(self, kind: str = 'gmu', hidden: int = 32, lr: float = 3e-3, weight_decay: float = 1e-3, max_epochs: int = 300,
                 patience: int = 30, batch_size: int = 128, val_fraction: float = 0.2, seed: int = 0, device: str = 'cpu'):
        if kind not in FEATURE_METHODS:
            raise KeyError(kind)
        self.kind, self.hidden, self.lr, self.weight_decay, self.max_epochs = kind, hidden, lr, weight_decay, max_epochs
        self.patience, self.batch_size, self.val_fraction, self.seed, self.device = patience, batch_size, val_fraction, seed, device

    def _net(self, dims: list[int], n_classes: int):
        import torch
        import torch.nn as nn
        kind, hidden, S = self.kind, self.hidden, len(dims)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                total = sum(dims) + S
                if kind == 'concat_mlp':
                    self.body = nn.Sequential(nn.Linear(total, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, n_classes))
                elif kind == 'gated':
                    self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, n_classes)) for d in dims])
                    self.gate = nn.Sequential(nn.Linear(total, hidden), nn.GELU(), nn.Linear(hidden, S))
                else:
                    self.enc = nn.ModuleList([nn.Linear(d, hidden) for d in dims])
                    self.gate = nn.Linear(total, hidden * S)
                    self.head = nn.Linear(hidden, n_classes)

            def forward(self, xs, mask):                      # xs: 센서별 (n, d_s), mask: (n, S) 0/1
                ctx = torch.cat([*xs, mask], dim=1)
                if kind == 'concat_mlp':
                    return self.body(ctx), mask / mask.sum(dim=1, keepdim=True).clamp(min=1)
                neg = (1 - mask) * -1e9
                if kind == 'gated':
                    w = torch.softmax(self.gate(ctx) + neg, dim=1)                          # (n, S)
                    logits = torch.stack([e(x) for e, x in zip(self.experts, xs)], dim=1)   # (n, S, K)
                    return (w[:, :, None] * logits).sum(dim=1), w
                h = torch.stack([torch.tanh(e(x)) for e, x in zip(self.enc, xs)], dim=1)    # (n, S, H)
                z = torch.softmax(self.gate(ctx).view(-1, S, hidden) + neg[:, :, None], dim=1)
                return self.head((z * h).sum(dim=1)), z.mean(dim=2)
        return Net()

    def _tensors(self, X: dict, mask: dict | None, rows=None):
        import torch
        n = len(next(iter(X.values())))
        rows = np.arange(n) if rows is None else rows
        xs, ms = [], []
        for s in self.sensors_:
            m = np.ones(n, bool) if mask is None or s not in mask else np.asarray(mask[s], bool)
            x = self.scalers_[s].transform(np.nan_to_num(np.asarray(X[s], dtype=float)))
            x[~m] = 0.0
            xs.append(torch.tensor(x[rows], device=self.device))
            ms.append(m[rows])
        return xs, torch.tensor(np.stack(ms, axis=1).astype(np.float32), device=self.device)

    def fit(self, X: dict, y, groups, mask: dict | None = None):
        import torch

        from .models import group_validation_split
        torch.manual_seed(self.seed)
        y, groups = np.asarray(y), np.asarray(groups)
        self.sensors_ = [s for s in SENSORS if s in X] + sorted(set(X) - set(SENSORS))
        self.classes_ = np.unique(y)
        fit_idx, val_idx = group_validation_split(y, groups, self.val_fraction, self.seed)
        if len(val_idx) == 0:
            raise FusionInputError('그룹 단위 검증 세트를 만들 수 없다(클래스당 그룹이 2개 이상 필요)')
        self.fit_groups_, self.val_groups_ = set(groups[fit_idx]), set(groups[val_idx])
        self.scalers_ = {}
        for s in self.sensors_:
            m = np.ones(len(y), bool) if mask is None or s not in mask else np.asarray(mask[s], bool)
            self.scalers_[s] = _Standardizer().fit(np.asarray(X[s], dtype=float)[fit_idx][m[fit_idx]])
        net = self._net([np.asarray(X[s]).shape[1] for s in self.sensors_], len(self.classes_)).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        code = {c: i for i, c in enumerate(self.classes_)}
        yt = torch.tensor(np.array([code[v] for v in y]), device=self.device)
        xs_f, m_f = self._tensors(X, mask, fit_idx)
        xs_v, m_v = self._tensors(X, mask, val_idx)
        gen = torch.Generator(device='cpu').manual_seed(self.seed)
        best, state, wait = np.inf, None, 0
        for _ in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(fit_idx), generator=gen).to(self.device)
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                torch.nn.functional.cross_entropy(net([x[b] for x in xs_f], m_f[b])[0], yt[fit_idx][b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                loss = float(torch.nn.functional.cross_entropy(net(xs_v, m_v)[0], yt[val_idx]))
            if loss < best - 1e-4:
                best, wait, state = loss, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.load_state_dict(state)
        self.net_ = net.eval()
        return self

    def _forward(self, X: dict, mask: dict | None):
        import torch
        with torch.no_grad():
            logits, w = self.net_(*self._tensors(X, mask))
            return torch.softmax(logits, dim=1).cpu().numpy(), w.cpu().numpy()

    def predict_proba(self, X: dict, mask: dict | None = None) -> np.ndarray:
        return self._forward(X, mask)[0]

    def gate_weights(self, X: dict, mask: dict | None = None) -> np.ndarray:
        """시료별 센서 가중치(센서 순서는 sensors_). 어떤 센서를 얼마나 믿었는지의 기술용 값이다."""
        return self._forward(X, mask)[1]

    def predict(self, X: dict, mask: dict | None = None) -> np.ndarray:
        return self.classes_[self.predict_proba(X, mask).argmax(axis=1)]


# ----------------------------------------------------------------------------- 7개 조합 평가

def combination_name(combo) -> str:
    return '+'.join(combo)


def _score(y_label, pred_idx, groups, fold, bootstrap: bool) -> dict:
    y_pred = np.array(CLASSES)[pred_idx]
    m = compute_metrics(y_label, y_pred, CLASSES, groups)
    m.pop('per_master_accuracy')
    pf = per_fold_summary(y_label, y_pred, fold, CLASSES)
    out = {'n_samples': m['n'], 'n_groups': m['n_masters'], 'macro_f1': m['macro_f1'], 'balanced_accuracy': m['balanced_accuracy'],
           'accuracy': m['accuracy'], 'master_weighted_macro_f1': m['master_weighted_macro_f1'],
           'macro_f1_fold_mean': pf['macro_f1_mean'], 'macro_f1_fold_sd': pf['macro_f1_sd'],
           **{f'recall_{c}': v for c, v in m['recall'].items()}}
    if bootstrap:
        ci = group_bootstrap_ci(y_label, y_pred, groups, CLASSES, n_boot=1000)
        out.update({'macro_f1_ci_low': ci['macro_f1_ci_low'], 'macro_f1_ci_high': ci['macro_f1_ci_high']})
    return out


def evaluate_combinations(predictions: dict[str, pd.DataFrame], folds: pd.DataFrame, features: dict[str, pd.DataFrame] | None = None,
                          common_set: str = 'all_available', late_methods=LATE_METHODS, feature_methods=FEATURE_METHODS,
                          bootstrap: bool = True, seed: int = 0, device: str = 'cpu') -> tuple[pd.DataFrame, dict]:
    """7개 센서 조합 × 융합 방법을 같은 Outer Fold에서 평가한다. (결과 표, 검증·시료 집합 보고)를 돌려준다.

    predictions: {센서: 스키마를 지킨 예측 표(여러 split 포함 가능)}. 입력이 없는 센서가 낀 조합은 status='입력 없음' 행만 남긴다.
    common_set='all_available': 입력이 있는 모든 센서의 교집합을 모든 조합의 평가 집합으로 쓴다(조합 간 비교가 같은 시료에서 이뤄진다).
    common_set='per_combination': 조합마다 그 조합 센서들의 교집합을 쓴다(조합마다 시료가 달라 서로 직접 비교하면 안 된다).
    정답과 Outer Fold는 공통 Fold 파일(그룹 ID 조인)에서 가져온다."""
    truth = truth_from_folds(folds)
    report = {'validation': {}, 'common_set_rule': common_set, 'class_order': list(CLASS_DISPLAY)}
    tables, inner = {}, {}
    for s, df in predictions.items():
        if s not in SENSORS:
            raise FusionInputError(f'알 수 없는 센서: {s}')
        rep = require_valid(df, s, truth=truth)
        if rep['summary']['sensor'] != s:
            raise FusionInputError(f"{s} 자리에 sensor={rep['summary']['sensor']} 파일이 들어왔다")
        report['validation'][s] = rep
        tables[s] = aggregate_repeats(df)
        has_inner = 'split' in df.columns and (df['split'] == SPLIT_INNER).any()
        inner[s] = {k: aggregate_repeats(df, SPLIT_INNER, k) for k in sorted(truth['outer_fold'].unique())} if has_inner else None
    cross = check_cross_sensor(tables)
    if cross:
        raise FusionInputError('센서 간 불일치: ' + ' / '.join(cross))
    report['coverage'] = coverage_report(tables)
    feat = {}
    for s, df in (features or {}).items():
        cols = [c for c in df.columns if c.startswith(FEATURE_PREFIX)]
        if not cols or df['sample_id'].isna().any():
            raise FusionInputError(f'{s} 특징 파일에 {FEATURE_PREFIX}* 열이 없거나 sample_id가 비었다')
        feat[s] = df.groupby('sample_id')[cols].mean()            # 반복은 시료 단위 평균
    all_common = sorted(set.intersection(*[set(t.index) for t in tables.values()])) if tables else []
    report['n_common_all_available'] = len(all_common)
    rows = []
    for combo in COMBINATIONS:
        name = combination_name(combo)
        base = {'combination': name, 'combination_ko': '+'.join(SENSOR_KO[s] for s in combo), 'n_sensors': len(combo)}
        absent = [s for s in combo if s not in tables]
        if absent:
            rows.append({**base, 'method': '-', 'status': '입력 없음', 'missing_inputs': '|'.join(absent)})
            continue
        ids = all_common if common_set == 'all_available' else sorted(set.intersection(*[set(tables[s].index) for s in combo]))
        if not ids:
            rows.append({**base, 'method': '-', 'status': '공통 시료 없음'})
            continue
        groups = tables[combo[0]].loc[ids, 'group_id'].astype(str).to_numpy()
        y_label = truth.loc[groups, 'label_major3'].to_numpy()
        y = np.array([CLASSES.index(v) for v in y_label])
        fold = truth.loc[groups, 'outer_fold'].to_numpy()
        P = {s: tables[s].loc[ids, list(PROB_COLUMNS)].to_numpy(dtype=float) for s in combo}
        common = {**base, 'status': 'ok', 'evaluation_set': common_set, 'n_eval_samples': len(ids)}
        if len(combo) == 1:
            rows.append({**common, 'method': 'single', 'meta_fit': '-', **_score(y_label, P[combo[0]].argmax(axis=1), groups, fold, bootstrap)})
            continue
        strict = all(inner[s] is not None for s in combo)
        for method in late_methods:
            pred, detail = np.full(len(ids), -1), []
            for k in sorted(set(fold)):
                te = fold == k
                if method == 'equal_weight':
                    pred[te] = equal_weight([P[s][te] for s in combo]).argmax(axis=1)
                    continue
                if strict:                                          # Fold k 학습 세트 안의 Inner OOF로 적합
                    tr_ids = sorted(set.intersection(*[set(inner[s][k].index) for s in combo]))
                    Ptr = [inner[s][k].loc[tr_ids, list(PROB_COLUMNS)].to_numpy(dtype=float) for s in combo]
                    gtr = inner[combo[0]][k].loc[tr_ids, 'group_id'].astype(str).to_numpy()
                    if set(gtr) & set(groups[te]):
                        raise FusionInputError(f'Inner OOF(Outer {k})에 평가 그룹이 섞여 있다')
                    ytr = np.array([CLASSES.index(v) for v in truth.loc[gtr, 'label_major3']])
                else:                                               # 나머지 Outer Fold의 OOF로 적합(교차 적합 근사)
                    Ptr, ytr = [P[s][~te] for s in combo], y[~te]
                    assert not set(groups[~te]) & set(groups[te])
                if method == 'weighted':
                    w = fit_late_weights(Ptr, ytr)
                    detail.append(np.round(w, 2).tolist())
                    pred[te] = weighted_average([P[s][te] for s in combo], w).argmax(axis=1)
                else:
                    pred[te] = predict_stacking_lr(fit_stacking_lr(Ptr, ytr), [P[s][te] for s in combo]).argmax(axis=1)
            rows.append({**common, 'method': method, 'meta_fit': '-' if method == 'equal_weight' else ('inner_oof(엄밀)' if strict else 'cross_fitted_outer_oof(근사)'),
                         'weights_by_fold': str(detail) if detail else '', **_score(y_label, pred, groups, fold, bootstrap)})
        if all(s in feat for s in combo):
            f_ids = [i for i in ids if all(i in feat[s].index for s in combo)]
            if len(f_ids) != len(ids):
                rows.append({**common, 'method': 'feature_level', 'status': f'특징 파일에 평가 시료 {len(ids) - len(f_ids)}개 없음'})
                continue
            X = {s: feat[s].loc[ids].to_numpy(dtype=float) for s in combo}
            for method in feature_methods:
                pred = np.full(len(ids), -1)
                for k in sorted(set(fold)):
                    tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        clf = FeatureFusionClassifier(method, seed=seed, device=device).fit({s: X[s][tr] for s in combo}, y[tr], groups[tr])
                    assert not (clf.fit_groups_ | clf.val_groups_) & set(groups[te])
                    pred[te] = clf.predict({s: X[s][te] for s in combo})
                rows.append({**common, 'method': method, 'meta_fit': 'outer_train_features', **_score(y_label, pred, groups, fold, bootstrap)})
        else:
            rows.append({**common, 'method': 'feature_level', 'status': '특징 파일 없음', 'missing_inputs': '|'.join(s for s in combo if s not in feat)})
    return pd.DataFrame(rows), report


def apply_late_fusion_external(fabric: dict[str, pd.DataFrame], external: dict[str, pd.DataFrame], folds: pd.DataFrame,
                               combo, method: str = 'equal_weight') -> pd.DataFrame:
    """원단 OOF 전체로 정한 융합 규칙을 외부 행(의류 등, split='external')에 그대로 적용한다. 외부 행은 적합에 쓰지 않는다.
    한 센서에 외부 예측이 없는 시료는 남은 센서로 재정규화하지 않고 뺀다(교집합). sample_id 색인의 확률 표를 돌려준다."""
    truth = truth_from_folds(folds)
    ext = {s: aggregate_repeats(external[s], SPLIT_EXTERNAL) for s in combo}
    ids = sorted(set.intersection(*[set(t.index) for t in ext.values()]))
    Pe = [ext[s].loc[ids, list(PROB_COLUMNS)].to_numpy(dtype=float) for s in combo]
    if method == 'equal_weight' or len(combo) == 1:
        out = equal_weight(Pe)
    else:
        fab = {s: aggregate_repeats(fabric[s]) for s in combo}
        fid = sorted(set.intersection(*[set(t.index) for t in fab.values()]))
        Pf = [fab[s].loc[fid, list(PROB_COLUMNS)].to_numpy(dtype=float) for s in combo]
        y = np.array([CLASSES.index(v) for v in truth.loc[fab[combo[0]].loc[fid, 'group_id'].astype(str), 'label_major3']])
        out = weighted_average(Pe, fit_late_weights(Pf, y)) if method == 'weighted' else predict_stacking_lr(fit_stacking_lr(Pf, y), Pe)
    res = pd.DataFrame(out, index=pd.Index(ids, name='sample_id'), columns=list(PROB_COLUMNS))
    res.insert(0, 'group_id', ext[combo[0]].loc[ids, 'group_id'].to_numpy())
    return res
