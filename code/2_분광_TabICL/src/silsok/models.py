"""모델 후보 16종의 등록부: 기본 설정, 탐색 공간, 신호 조합 집합, 실행 장치.

모든 추정기는 정수로 인코딩된 정답(0..K-1)을 받는다. 숨은 스케일러는 넣지 않는다(전처리는 실행기가 명시적으로 적용).
조기 종료가 필요한 신경망(RealMLP, TabM, 1D-CNN)은 GroupValidation으로 감싸 검증 세트를 MASTER 단위로 떼어 낸다.
무작위로 떼면 같은 MASTER의 색상이 적합과 검증에 나뉘어 조기 종료가 낙관적으로 작동한다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from . import preprocessing as pp


# ----------------------------------------------------------------------------- 보조 추정기

class PLSDA(BaseEstimator, ClassifierMixin):
    """PLS-DA: 원-핫 정답에 PLS 회귀를 적합하고 가장 큰 출력을 고른다. X는 중심화만 한다(scale=False)."""

    def __init__(self, n_components: int = 5):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        Y = (np.asarray(y)[:, None] == self.classes_[None, :]).astype(float)
        n = int(min(self.n_components, X.shape[1], X.shape[0] - 1))
        self.model_ = PLSRegression(n_components=n, scale=False, max_iter=1000).fit(X, Y)
        return self

    def decision_function(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        s = self.decision_function(X)
        s = np.exp(s - s.max(axis=1, keepdims=True))
        return s / s.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def group_validation_split(y, groups, fraction: float, seed: int):
    """클래스마다 그룹의 약 fraction(최소 1개)을 검증용으로 뽑는다. 반환: (적합 인덱스, 검증 인덱스)."""
    y, groups = np.asarray(y), np.asarray(groups)
    rng = np.random.default_rng(seed)
    val_groups = []
    for c in np.unique(y):
        gs = np.unique(groups[y == c])
        if len(gs) < 2:
            continue
        k = int(min(max(1, round(fraction * len(gs))), len(gs) - 1))
        val_groups.extend(rng.choice(gs, size=k, replace=False))
    is_val = np.isin(groups, val_groups)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


class GroupValidation(BaseEstimator, ClassifierMixin):
    """fit(X, y, groups)에서 그룹 단위 검증 세트를 만들어 base.fit(X, y, X_val, y_val)로 넘긴다."""

    def __init__(self, base, val_fraction: float = 0.2, seed: int = 0):
        self.base, self.val_fraction, self.seed = base, val_fraction, seed

    def fit(self, X, y, groups):
        fit_idx, val_idx = group_validation_split(y, groups, self.val_fraction, self.seed)
        self.fit_groups_, self.val_groups_ = set(np.asarray(groups)[fit_idx]), set(np.asarray(groups)[val_idx])
        self.base.fit(X[fit_idx], np.asarray(y)[fit_idx], X[val_idx], np.asarray(y)[val_idx])
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return self.base.predict_proba(X)

    def predict(self, X):
        return np.asarray(self.base.predict(X))


class TinyCNN1D(BaseEstimator, ClassifierMixin):
    """경량 1D-CNN. 18채널을 길이 18의 1차원 신호로 본다. 입력은 전체 평균·표준편차 하나로만 표준화한다
    (채널별 표준화는 스펙트럼 모양을 없애므로 쓰지 않는다). 검증 손실로 조기 종료한다."""

    def __init__(self, channels: int = 32, dropout: float = 0.1, lr: float = 3e-3, weight_decay: float = 1e-4,
                 max_epochs: int = 300, patience: int = 30, batch_size: int = 128, device: str = 'cuda:0', random_state: int = 0):
        self.channels, self.dropout, self.lr, self.weight_decay = channels, dropout, lr, weight_decay
        self.max_epochs, self.patience, self.batch_size, self.device, self.random_state = max_epochs, patience, batch_size, device, random_state

    def _net(self, n_classes: int):
        import torch.nn as nn
        c = self.channels

        class Net(nn.Module):
            def __init__(self, p):
                super().__init__()
                self.conv = nn.Sequential(nn.Conv1d(1, c, 3, padding=1), nn.GELU(), nn.Conv1d(c, c, 3, padding=1), nn.GELU(),
                                          nn.Conv1d(c, 2 * c, 3, padding=1), nn.GELU())
                self.head = nn.Sequential(nn.Dropout(p), nn.Linear(4 * c, n_classes))

            def forward(self, x):
                import torch
                h = self.conv(x[:, None, :])
                return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))
        return Net(self.dropout)

    def fit(self, X, y, X_val, y_val):
        import torch
        torch.manual_seed(self.random_state)
        dev = torch.device(self.device)
        self.classes_ = np.unique(np.concatenate([y, y_val]))
        self.mu_, self.sd_ = float(np.mean(X)), float(np.std(X)) or 1.0
        to = lambda a: torch.tensor((np.asarray(a, dtype=np.float32) - self.mu_) / self.sd_, device=dev)  # noqa: E731
        Xt, Xv = to(X), to(X_val)
        yt, yv = torch.tensor(np.asarray(y), device=dev), torch.tensor(np.asarray(y_val), device=dev)
        net = self._net(len(self.classes_)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        gen = torch.Generator(device='cpu').manual_seed(self.random_state)
        best, best_state, wait = np.inf, None, 0
        for _ in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(Xt), generator=gen).to(dev)
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                torch.nn.functional.cross_entropy(net(Xt[b]), yt[b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                loss = float(torch.nn.functional.cross_entropy(net(Xv), yv))
            if loss < best - 1e-4:
                best, wait = loss, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net_ = net.eval()
        return self

    def predict_proba(self, X):
        import torch
        with torch.no_grad():
            x = torch.tensor((np.asarray(X, dtype=np.float32) - self.mu_) / self.sd_, device=torch.device(self.device))
            return torch.softmax(self.net_(x), dim=1).cpu().numpy()

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ----------------------------------------------------------------------------- 등록부

@dataclass
class ModelSpec:
    key: str
    name: str
    build: Callable            # (params, seed, device) -> estimator
    defaults: dict = field(default_factory=dict)
    space: Callable | None = None       # (trial) -> params
    signals: tuple = pp.SIGNALS_SCALED
    n_trials: int = 30
    gpu: bool = False
    uses_groups: bool = False


def _threads() -> int:
    return int(os.environ.get('SILSOK_MODEL_THREADS', '1'))


def _cw(trial):
    return trial.suggest_categorical('class_weight', [None, 'balanced'])


def _realmlp(p, seed, device):
    from pytabkit import RealMLP_TD_Classifier
    return GroupValidation(RealMLP_TD_Classifier(device=device, random_state=seed, n_cv=1, n_refit=0, n_threads=_threads(),
                                                 val_metric_name='cross_entropy', **p), seed=seed)


def _tabm(p, seed, device):
    from pytabkit import TabM_D_Classifier
    return GroupValidation(TabM_D_Classifier(device=device, random_state=seed, n_cv=1, n_refit=0, n_threads=_threads(),
                                             val_metric_name='cross_entropy', **p), seed=seed)


def _tabpfn(p, seed, device):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=device, random_state=seed, **p)


def _tabicl(p, seed, device):
    from tabicl import TabICLClassifier
    return TabICLClassifier(device=device, random_state=seed, allow_auto_download=True, **p)


def _xgb(p, seed, device):
    from xgboost import XGBClassifier
    return XGBClassifier(tree_method='hist', device='cpu', n_jobs=_threads(), random_state=seed, verbosity=0, **p)


def _lgbm(p, seed, device):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_jobs=_threads(), random_state=seed, verbose=-1, subsample_freq=1, **p)


def _catboost(p, seed, device):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(thread_count=_threads(), random_seed=seed, verbose=False, allow_writing_files=False, **p)


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec('dummy', 'Dummy', lambda p, s, d: DummyClassifier(strategy='prior'), signals=(('refl', 'original'),), n_trials=0),
    ModelSpec('logreg', 'Logistic Regression',
              lambda p, s, d: LogisticRegression(max_iter=3000, **p), {'C': 1.0, 'class_weight': None},
              lambda t: {'C': t.suggest_float('C', 1e-3, 1e3, log=True), 'class_weight': _cw(t)}, n_trials=20),
    ModelSpec('plsda', 'PLS-DA', lambda p, s, d: PLSDA(**p), {'n_components': 8},
              lambda t: {'n_components': t.suggest_int('n_components', 2, 17)}, n_trials=16),
    ModelSpec('knn', 'KNN', lambda p, s, d: KNeighborsClassifier(**p), {'n_neighbors': 5, 'weights': 'uniform', 'p': 2},
              lambda t: {'n_neighbors': t.suggest_int('n_neighbors', 1, 40, log=True),
                         'weights': t.suggest_categorical('weights', ['uniform', 'distance']), 'p': t.suggest_categorical('p', [1, 2])}),
    ModelSpec('svm_rbf', 'SVM-RBF',
              lambda p, s, d: SVC(kernel='rbf', probability=False, random_state=s, **p), {'C': 1.0, 'gamma': 'scale', 'class_weight': None},
              lambda t: {'C': t.suggest_float('C', 1e-2, 1e3, log=True), 'gamma': t.suggest_float('gamma', 1e-5, 1e1, log=True),
                         'class_weight': _cw(t)}),
    ModelSpec('rf', 'Random Forest',
              lambda p, s, d: RandomForestClassifier(n_estimators=300, n_jobs=_threads(), random_state=s, **p),
              {'max_features': 'sqrt', 'min_samples_leaf': 1, 'class_weight': None},
              lambda t: {'max_features': t.suggest_categorical('max_features', ['sqrt', 0.5, 1.0]),
                         'min_samples_leaf': t.suggest_int('min_samples_leaf', 1, 10), 'class_weight': _cw(t)},
              signals=pp.SIGNALS_INVARIANT, n_trials=15),
    ModelSpec('extratrees', 'Extra Trees',
              lambda p, s, d: ExtraTreesClassifier(n_estimators=300, n_jobs=_threads(), random_state=s, **p),
              {'max_features': 'sqrt', 'min_samples_leaf': 1, 'class_weight': None},
              lambda t: {'max_features': t.suggest_categorical('max_features', ['sqrt', 0.5, 1.0]),
                         'min_samples_leaf': t.suggest_int('min_samples_leaf', 1, 10), 'class_weight': _cw(t)},
              signals=pp.SIGNALS_INVARIANT, n_trials=15),
    ModelSpec('xgboost', 'XGBoost', _xgb, {'n_estimators': 300, 'learning_rate': 0.1, 'max_depth': 6},
              lambda t: {'n_estimators': t.suggest_int('n_estimators', 100, 600, step=50),
                         'learning_rate': t.suggest_float('learning_rate', 0.01, 0.3, log=True),
                         'max_depth': t.suggest_int('max_depth', 2, 8), 'subsample': t.suggest_float('subsample', 0.5, 1.0),
                         'colsample_bytree': t.suggest_float('colsample_bytree', 0.4, 1.0),
                         'min_child_weight': t.suggest_float('min_child_weight', 0.5, 10, log=True),
                         'reg_lambda': t.suggest_float('reg_lambda', 1e-2, 10, log=True)},
              signals=pp.SIGNALS_INVARIANT, n_trials=15),
    ModelSpec('lightgbm', 'LightGBM', _lgbm, {'n_estimators': 300, 'learning_rate': 0.1, 'num_leaves': 31},
              lambda t: {'n_estimators': t.suggest_int('n_estimators', 100, 600, step=50),
                         'learning_rate': t.suggest_float('learning_rate', 0.01, 0.3, log=True),
                         'num_leaves': t.suggest_int('num_leaves', 4, 64, log=True),
                         'min_child_samples': t.suggest_int('min_child_samples', 5, 50),
                         'subsample': t.suggest_float('subsample', 0.5, 1.0),
                         'colsample_bytree': t.suggest_float('colsample_bytree', 0.4, 1.0),
                         'reg_lambda': t.suggest_float('reg_lambda', 1e-2, 10, log=True), 'class_weight': _cw(t)},
              signals=pp.SIGNALS_INVARIANT, n_trials=15),
    ModelSpec('catboost', 'CatBoost', _catboost, {'iterations': 300, 'learning_rate': 0.1, 'depth': 6},
              lambda t: {'iterations': t.suggest_int('iterations', 150, 500, step=50),
                         'learning_rate': t.suggest_float('learning_rate', 0.02, 0.3, log=True),
                         'depth': t.suggest_int('depth', 3, 7), 'l2_leaf_reg': t.suggest_float('l2_leaf_reg', 1, 10, log=True),
                         'auto_class_weights': t.suggest_categorical('auto_class_weights', [None, 'Balanced'])},
              signals=pp.SIGNALS_INVARIANT, n_trials=8),
    ModelSpec('mlp', 'MLP',
              lambda p, s, d: MLPClassifier(max_iter=400, random_state=s, **{**p, 'hidden_layer_sizes': tuple(p['hidden_layer_sizes'])}),
              {'hidden_layer_sizes': [128], 'alpha': 1e-4, 'learning_rate_init': 1e-3},
              lambda t: {'hidden_layer_sizes': {'64': [64], '128': [128], '64x64': [64, 64], '128x64': [128, 64]}[
                             t.suggest_categorical('hidden', ['64', '128', '64x64', '128x64'])],
                         'alpha': t.suggest_float('alpha', 1e-6, 1e-1, log=True),
                         'learning_rate_init': t.suggest_float('learning_rate_init', 2e-4, 1e-2, log=True)},
              n_trials=15),
    ModelSpec('realmlp', 'RealMLP', _realmlp, {},
              lambda t: {'lr': t.suggest_float('lr', 0.01, 0.2, log=True), 'p_drop': t.suggest_categorical('p_drop', [0.0, 0.15, 0.3]),
                         'wd': t.suggest_categorical('wd', [0.0, 0.02])},
              signals=pp.SIGNALS_MINIMAL, n_trials=4, gpu=True, uses_groups=True),
    ModelSpec('tabm', 'TabM', _tabm, {},
              lambda t: {'lr': t.suggest_float('lr', 3e-4, 1e-2, log=True), 'dropout': t.suggest_categorical('dropout', [0.0, 0.1, 0.25]),
                         'weight_decay': t.suggest_categorical('weight_decay', [0.0, 1e-3, 1e-2])},
              signals=pp.SIGNALS_REDUCED, n_trials=6, gpu=True, uses_groups=True),
    ModelSpec('tabpfn', 'TabPFN (v2)', _tabpfn, {}, None, signals=pp.SIGNALS_INTERNAL_SCALING, n_trials=0, gpu=True),
    ModelSpec('tabicl', 'TabICL', _tabicl, {}, None, signals=pp.SIGNALS_INTERNAL_SCALING, n_trials=0, gpu=True),
    ModelSpec('cnn1d', '1D-CNN',
              lambda p, s, d: GroupValidation(TinyCNN1D(device=d, random_state=s, **p), seed=s), {},
              lambda t: {'lr': t.suggest_float('lr', 3e-4, 1e-2, log=True), 'channels': t.suggest_categorical('channels', [16, 32, 64]),
                         'dropout': t.suggest_categorical('dropout', [0.0, 0.1, 0.3]),
                         'weight_decay': t.suggest_categorical('weight_decay', [0.0, 1e-4, 1e-2])},
              signals=pp.SIGNALS_REDUCED, n_trials=8, gpu=True, uses_groups=True),
]}
