"""Phase 2 P1·추가 연구의 모델 도구: 계층 분류, 열 선택, Calibration 보정, Prototype, 신경망(대조·Multi-task·Consistency).

모든 것은 호출한 쪽이 넘긴 학습 행으로만 적합한다. 여기의 모델은 `predict_proba(X)`와 `classes_`를 가져
`phase2.Context.outer_eval`에 그대로 들어간다(X = FeatureBuilder가 만든 특징 행렬).
"""
from __future__ import annotations

import copy
import tomllib

import numpy as np

from . import config
from . import phase2 as p2

CONFIG_FILE = config.CONFIG_DIR / 'phase2_p1.toml'
MAJOR_OF = {'cotton': 'natural', 'polyester': 'synthetic', 'nylon': 'synthetic', 'cotton_nylon': 'blend', 'cotton_polyester': 'blend'}
MAJOR_CLASSES = ('natural', 'synthetic', 'blend')
COMPONENTS = ('cotton', 'polyester', 'nylon')


def load_config() -> dict:
    with CONFIG_FILE.open('rb') as f:
        return tomllib.load(f)


def major_index(minor_classes) -> np.ndarray:
    """소분류 클래스 순서 → 대분류 번호(MAJOR_CLASSES 순서)."""
    return np.array([MAJOR_CLASSES.index(MAJOR_OF[c]) for c in minor_classes])


# ----------------------------------------------------------------------------- 계층 분류

class HierModel:
    """1단계 대분류, 2단계 대분류 안의 소분류. routing = 'hard' | 'soft'."""

    def __init__(self, key: str, device: str, major_of: np.ndarray, routing: str = 'soft'):
        self.key, self.device, self.major_of, self.routing = key, device, np.asarray(major_of), routing
        self.classes_ = np.arange(len(self.major_of))
        self.n_major = int(self.major_of.max()) + 1

    def fit(self, X, y):
        y = np.asarray(y)
        self.m1 = p2.fit_model(self.key, X, self.major_of[y], self.device)
        self.sub = {}
        for g in range(self.n_major):
            minors = np.flatnonzero(self.major_of == g)
            if len(minors) > 1:
                rows = np.isin(y, minors)
                local = np.searchsorted(minors, y[rows])
                self.sub[g] = (minors, p2.fit_model(self.key, np.asarray(X)[rows], local, self.device))
        return self

    def with_routing(self, routing: str) -> 'HierModel':
        m = copy.copy(self)
        m.routing = routing
        return m

    def stage1_proba(self, X) -> np.ndarray:
        return p2.proba(self.m1, X, self.n_major)

    def conditional(self, X) -> np.ndarray:
        """P(소분류 | 그 소분류의 대분류)."""
        cond = np.ones((len(X), len(self.major_of)))
        for minors, m in self.sub.values():
            cond[:, minors] = p2.proba(m, X, len(minors))
        return cond

    def predict_proba(self, X) -> np.ndarray:
        p1, cond = self.stage1_proba(X), self.conditional(X)
        if self.routing == 'soft':
            return cond * p1[:, self.major_of]
        if self.routing == 'hard':
            return cond * (self.major_of[None, :] == p1.argmax(axis=1)[:, None])
        raise KeyError(self.routing)


# ----------------------------------------------------------------------------- 열 선택

class ColumnModel:
    """특징 행렬의 일부 열만 쓰는 모델."""

    def __init__(self, model, cols):
        self.model, self.cols = model, np.asarray(cols)
        self.classes_ = model.classes_

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X)[:, self.cols])


def forward_select(score, n_features: int, max_features: int) -> tuple[list[int], list[dict]]:
    """score(열 목록) -> float. 한 번에 한 열씩 더한다. 경로에서 점수가 가장 높은 지점(동점이면 앞)의 열 목록을 돌려준다."""
    chosen, path = [], []
    while len(chosen) < min(max_features, n_features):
        best, best_s = None, -np.inf
        for f in range(n_features):
            if f in chosen:
                continue
            s = score(chosen + [f])
            if s > best_s:
                best, best_s = f, s
        chosen = chosen + [best]
        path.append({'columns': list(chosen), 'score': float(best_s)})
    stop = int(np.argmax([p['score'] for p in path]))
    return path[stop]['columns'], path


# ----------------------------------------------------------------------------- Calibration 보정

def _chip_cols() -> list[np.ndarray]:
    from . import features as ft
    return [np.array([i for i, w in enumerate(ft.W) if ft.CHIP_OF[w] == c]) for c in ft.CHIPS]


def fit_correction(method: str, new: np.ndarray, old: np.ndarray, ridge_lambda: float = 1.0) -> dict:
    """new(재측정)·old(원래 측정)은 같은 시료의 기준 신호 (n, 18). new를 old 쪽으로 옮기는 보정을 적합한다."""
    lr = np.log(old) - np.log(new)
    if method == 'none':
        return {'method': method}
    if method == 'global_gain':
        return {'method': method, 'gain': np.full(new.shape[1], np.exp(np.median(lr)))}
    if method == 'chip_gain':
        g = np.ones(new.shape[1])
        for cols in _chip_cols():
            g[cols] = np.exp(np.median(lr[:, cols]))
        return {'method': method, 'gain': g}
    if method == 'channel_gain':
        return {'method': method, 'gain': np.exp(np.median(lr, axis=0))}
    if method == 'slope_bias':
        xm, ym = new.mean(axis=0), old.mean(axis=0)
        sxx = ((new - xm) ** 2).sum(axis=0)
        sxy = ((new - xm) * (old - ym)).sum(axis=0)
        a = (sxy + ridge_lambda * sxx) / ((1.0 + ridge_lambda) * sxx)      # λ→∞ 이면 기울기 1
        return {'method': method, 'slope': a, 'bias': ym - a * xm}
    raise KeyError(method)


def correction_gain(corr: dict, new: np.ndarray) -> np.ndarray:
    """보정을 행별 배율 (n, 18)로 바꾼다(Source에 apply_gain으로 건다)."""
    if corr['method'] == 'none':
        return np.ones_like(new)
    if 'gain' in corr:
        return np.repeat(corr['gain'][None, :], len(new), axis=0)
    return np.clip((corr['slope'] * new + corr['bias']) / new, 0.2, 5.0)


# ----------------------------------------------------------------------------- Prototype

class ProtoModel:
    """kind = 'class'(클래스 평균) | 'master'(MASTER 평균). embed(X) -> 공간 좌표."""

    def __init__(self, kind: str, embed, n_classes: int):
        self.kind, self.embed, self.classes_ = kind, embed, np.arange(n_classes)

    def fit(self, X, y, groups):
        E, y, groups = self.embed(X), np.asarray(y), np.asarray(groups)
        keys = y if self.kind == 'class' else groups
        ids = np.unique(keys)
        self.protos = np.stack([E[keys == i].mean(axis=0) for i in ids])
        self.proto_class = np.array([y[keys == i][0] for i in ids])
        own = np.array([np.flatnonzero(ids == k)[0] for k in keys])
        self.scale = float(np.mean(((E - self.protos[own]) ** 2).sum(axis=1))) or 1.0
        return self

    def predict_proba(self, X):
        E = self.embed(X)
        d2 = ((E[:, None, :] - self.protos[None, :, :]) ** 2).sum(axis=2)
        s = np.full((len(E), len(self.classes_)), np.inf)
        for c in self.classes_:
            if (self.proto_class == c).any():
                s[:, c] = d2[:, self.proto_class == c].min(axis=1)
        z = -s / self.scale
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)


class MeanProba:
    """여러 모델의 확률 평균(시드 앙상블)."""

    def __init__(self, models):
        self.models, self.classes_ = list(models), models[0].classes_

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


# ----------------------------------------------------------------------------- 신경망

PK_ARMS = ('ce_pk', 'master_con', 'master_con_fnmask', 'supcon', 'ce_supcon', 'triplet')
PROBE_ARMS = ('master_con', 'master_con_fnmask', 'supcon', 'triplet')       # 임베딩만 학습 → 로지스틱 회귀를 얹는다
NN_ARMS = PK_ARMS + ('ce', 'multi_cls', 'multi_cls_comp', 'ce_bright', 'ce_consistency')


def supcon_loss(z, pos, valid, temperature: float):
    """z: 정규화된 임베딩. pos[i, j] = j가 i의 Positive. valid[i, j] = j를 i의 분모에 넣는다(Positive는 항상 들어간다)."""
    import torch
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = pos & ~eye
    valid = (valid | pos) & ~eye
    sim = (z @ z.T / temperature).masked_fill(~valid, float('-inf'))
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(dim=1)
    has = n_pos > 0
    if not has.any():
        return z.sum() * 0.0
    return -(logp.masked_fill(~pos, 0.0).sum(dim=1)[has] / n_pos[has]).mean()


def triplet_loss(z, y, margin: float):
    """Batch-all Triplet: 배치 안의 모든 (기준, 같은 소재, 다른 소재) 조합 중 Loss가 0보다 큰 것의 평균.
    Batch-hard는 시험 실행(Fold 0)에서 임베딩이 한 점으로 무너져 쓰지 않는다(PHASE2_EXPERIMENT_LOG에 기록)."""
    import torch
    d = torch.cdist(z, z)
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    valid = (same & ~eye)[:, :, None] & (~same)[:, None, :]
    loss = torch.relu(d[:, :, None] - d[:, None, :] + margin)[valid]
    active = loss > 0
    if not active.any():
        return z.sum() * 0.0
    return loss[active].mean()


def pk_batches(groups: np.ndarray, n_groups: int, n_samples: int, steps: int, rng):
    ids = np.unique(groups)
    rows_of = {g: np.flatnonzero(groups == g) for g in ids}
    for _ in range(steps):
        gs = rng.choice(ids, size=min(n_groups, len(ids)), replace=False)
        yield np.concatenate([rng.choice(rows_of[g], size=n_samples, replace=len(rows_of[g]) < n_samples) for g in gs])


def train_net(arm: str, X: np.ndarray, labels: dict, cfg: dict, seed: int, device: str, views: np.ndarray | None = None):
    """X: 표준화된 학습 특징 (n, d). labels: y(목표), major, minor, groups(정수), comp (n, 3; 없는 행은 NaN).
    views: 밝기 증강본 (V, n, d). 돌려주는 것: 학습된 torch 모듈(enc, heads)."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    assert arm in NN_ARMS, arm
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    n, d = X.shape
    heads = {'main': int(labels['y'].max()) + 1}
    if arm.startswith('multi'):
        heads = {'major': int(labels['major'].max()) + 1, 'minor': int(labels['minor'].max()) + 1}
        if arm == 'multi_cls_comp':
            heads['comp'] = 3

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            h, e = cfg['hidden'], cfg['embedding']
            self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(cfg['dropout']), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, e))
            self.heads = nn.ModuleDict({k: nn.Linear(e, m) for k, m in heads.items()})

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)  # noqa: E731
    Xt, yt = T(X), T(labels['y'], torch.long)
    gt = T(labels['groups'], torch.long)
    major, minor = T(labels['major'], torch.long), T(labels['minor'], torch.long)
    comp = T(np.nan_to_num(labels['comp'], nan=0.0))
    comp_ok = T(~np.isnan(labels['comp']).any(axis=1), torch.bool)
    Vt = None if views is None else T(views)
    steps = int(np.ceil(n / cfg['batch_size']))
    net.train()
    for _ in range(cfg['epochs']):
        if arm in PK_ARMS:
            batches = pk_batches(labels['groups'], cfg['pk_groups'], cfg['pk_samples'], steps, rng)
        else:
            perm = rng.permutation(n)
            batches = (perm[i * cfg['batch_size']:(i + 1) * cfg['batch_size']] for i in range(steps))
        for b in batches:
            b = torch.as_tensor(b, device=dev)
            e = net.enc(Xt[b])
            z = F.normalize(e, dim=1)
            same_y, same_g = yt[b][:, None] == yt[b][None, :], gt[b][:, None] == gt[b][None, :]
            everyone = torch.ones_like(same_y)
            if arm in ('ce', 'ce_pk'):
                loss = F.cross_entropy(net.heads['main'](e), yt[b])
            elif arm == 'master_con':
                loss = supcon_loss(z, same_g, everyone, cfg['temperature'])
            elif arm == 'master_con_fnmask':
                loss = supcon_loss(z, same_g, ~(same_y & ~same_g), cfg['temperature'])
            elif arm == 'supcon':
                loss = supcon_loss(z, same_y, everyone, cfg['temperature'])
            elif arm == 'ce_supcon':
                loss = F.cross_entropy(net.heads['main'](e), yt[b]) + cfg['supcon_weight'] * supcon_loss(z, same_y, everyone, cfg['temperature'])
            elif arm == 'triplet':
                loss = triplet_loss(z, yt[b], cfg['triplet_margin'])
            elif arm.startswith('multi'):
                loss = F.cross_entropy(net.heads['major'](e), major[b]) + F.cross_entropy(net.heads['minor'](e), minor[b])
                if arm == 'multi_cls_comp' and comp_ok[b].any():
                    ok = comp_ok[b]
                    loss = loss + cfg['comp_weight'] * -(comp[b][ok] * F.log_softmax(net.heads['comp'](e[ok]), dim=1)).sum(dim=1).mean()
            else:                                                      # ce_bright, ce_consistency
                v = torch.as_tensor(rng.integers(len(Vt), size=len(b)), device=dev)
                logit, logit_aug = net.heads['main'](e), net.heads['main'](net.enc(Vt[v, b]))
                loss = F.cross_entropy(logit, yt[b])
                if arm == 'ce_bright':
                    loss = loss + F.cross_entropy(logit_aug, yt[b])
                else:
                    loss = loss + cfg['consistency_weight'] * F.kl_div(F.log_softmax(logit_aug, dim=1), F.softmax(logit, dim=1).detach(),
                                                                       reduction='batchmean')
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


class NetModel:
    """표준화 → 인코더 → (머리 | 임베딩에 얹은 로지스틱 회귀). 한 시드의 모델."""

    def __init__(self, scaler, net, device: str, n_classes: int, head: str | None = None):
        self.scaler, self.net, self.device, self.head = scaler, net, device, head
        self.classes_ = np.arange(n_classes)
        self.probe = None

    def _run(self, X, head: str | None):
        import torch
        with torch.no_grad():
            e = self.net.enc(torch.as_tensor(self.scaler.transform(np.asarray(X, dtype=float)), dtype=torch.float32, device=self.device))
            if head is None:
                return torch.nn.functional.normalize(e, dim=1).cpu().numpy().astype(float)
            return torch.softmax(self.net.heads[head](e), dim=1).cpu().numpy().astype(float)

    def embed(self, X) -> np.ndarray:
        return self._run(X, None)

    def fit_probe(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.probe = LogisticRegression(C=1.0, max_iter=3000).fit(self.embed(X), y)
        return self

    def predict_proba(self, X):
        if self.probe is not None:
            out = np.zeros((len(X), len(self.classes_)))
            out[:, self.probe.classes_.astype(int)] = self.probe.predict_proba(self.embed(X))
            return out
        return self._run(X, self.head)

    def composition(self, X) -> np.ndarray:
        return self._run(X, 'comp')
