"""통합 추론 인터페이스 SpectralPredictor.

패키지 구성(이 파일의 두 단계 위가 패키지 루트다. 절대 경로를 쓰지 않는다)
  models/registry.json                                  모델·학습 범위·목표 목록, 파장 순서, 공통 White 기준값
  models/<model_id>/<train_scope>/<target>/artifact.json 그 모델의 설정, 확률 보정(Temperature), 판정 보류 임계값, 학습 행 수와 해시
  models/<model_id>/<train_scope>/<target>/model.txt     LightGBM Booster(텍스트 형식). TabICL에는 없다
  reference/train_reference.csv                         학습 참조 데이터(TabICL은 추론 때 학습 데이터 전체가 필요하다)
  reference/common_white_reference.csv                  공통 White 기준값(White − Dark, 18채널)
  checkpoints/tabicl-classifier-v2-20260212.ckpt        TabICL 공개 사전학습 가중치

TabICL은 "학습"이 없는 In-Context 모델이다. fit은 학습 데이터를 기억하고 내부 정규화 통계를 계산할 뿐이고,
predict 때마다 학습 데이터 전체와 새 시료를 사전학습 Transformer에 함께 넣는다. 그래서 저장하는 것은
(1) 공개 체크포인트 (2) 학습 참조 데이터 (3) 생성자 설정·시드 세 가지이고, 로딩할 때 fit을 다시 부른다.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np

from . import preprocess as pre
from .constants import (CSV_PREFIX, DISPLAY, DISPLAY_KO, INPUT_KINDS, MAJOR3_OF_MINOR5, REFLECTANCE_MAX, TARGETS, WAVELENGTHS)
from .errors import SpectralInputError, SpectralPackageError

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_K = len(WAVELENGTHS)


# ----------------------------------------------------------------------------- 패키지 파일

def _root(package_root=None) -> Path:
    return PACKAGE_ROOT if package_root is None else Path(package_root)


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise SpectralPackageError('missing_file', f'패키지 파일이 없다: {path.name} (위치: {path.parent.name}/)')
    return json.loads(path.read_text(encoding='utf-8'))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def package_info(package_root=None) -> dict:
    """registry.json 전체(모델 목록, 파장 순서, 칩 구성, 클래스 순서, 공통 White 기준값, 라이브러리 버전)."""
    return _read_json(_root(package_root) / 'models' / 'registry.json')


def list_models(package_root=None) -> dict:
    """{model_id: {'description', 'backend', 'feature', 'needs', 'train_scopes', 'targets'}}"""
    reg = package_info(package_root)
    return {k: {kk: v[kk] for kk in ('description', 'backend', 'feature', 'device', 'train_scopes', 'targets')} for k, v in reg['models'].items()}


def _load_reference(root: Path, scope_sources: list[str]):
    """학습 참조 데이터를 표준 라이브러리 csv로 읽는다(ID는 문자열 그대로). 반환: dict of arrays."""
    import csv
    path = root / 'reference' / 'train_reference.csv'
    if not path.exists():
        raise SpectralPackageError('missing_file', '학습 참조 데이터 reference/train_reference.csv 가 없다')
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['source'] in scope_sources]
    if not rows:
        raise SpectralPackageError('empty_reference', f'학습 참조 데이터에 {scope_sources} 행이 없다')
    num = lambda prefix: np.array([[float(r[f'{prefix}{w}']) for w in WAVELENGTHS] for r in rows], dtype=float)  # noqa: E731
    return {'sample_id': [r['sample_id'] for r in rows], 'refl': num('refl_'), 'wmd': num('wmd_'),
            'label_major3': [r['label_major3'] for r in rows], 'label_minor5': [r['label_minor5'] for r in rows]}


def reference_content_hash(ref: dict, target: str) -> str:
    """학습 행의 내용 해시(ID, 정답, 반사율, White − Dark). artifact.json의 값과 대조해 참조 데이터가 바뀌지 않았는지 본다."""
    h = hashlib.sha256()
    h.update('\n'.join(ref['sample_id']).encode())
    h.update('\n'.join(ref[f'label_{target}']).encode())
    h.update(np.ascontiguousarray(ref['refl'], dtype='<f8').tobytes())
    h.update(np.ascontiguousarray(ref['wmd'], dtype='<f8').tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- 모델 뒷단

class TabICLBackend:
    """공개 체크포인트 + 학습 참조 데이터로 TabICL을 복원한다. 인터넷에 접속하지 않는다(allow_auto_download=False)."""

    def __init__(self, params: dict, checkpoint: Path, device: str, n_classes: int):
        try:
            from tabicl import TabICLClassifier
        except ImportError as e:                                   # pragma: no cover
            raise SpectralPackageError('missing_dependency', f'tabicl 패키지가 없다. env/requirements-*.txt 로 설치한다 ({e})')
        if not Path(checkpoint).exists():
            raise SpectralPackageError('missing_checkpoint', f'TabICL 체크포인트가 없다: checkpoints/{Path(checkpoint).name}. '
                                       'README의 "체크포인트" 절에 내려받는 방법과 SHA-256이 있다')
        self.n_classes = n_classes
        self.model = TabICLClassifier(**params, model_path=str(checkpoint), allow_auto_download=False, device=device)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'TabICLBackend':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.model.fit(np.asarray(X, dtype=np.float32), np.asarray(y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            p = np.asarray(self.model.predict_proba(np.asarray(X, dtype=np.float32)), dtype=float)
        out = np.zeros((len(X), self.n_classes))
        out[:, np.asarray(self.model.classes_).astype(int)] = p
        return out


class LightGBMBackend:
    """저장된 Booster(텍스트 형식)를 읽는다. 학습 참조 데이터가 필요 없다."""

    def __init__(self, model_file: Path, n_classes: int):
        try:
            import lightgbm
        except ImportError as e:                                   # pragma: no cover
            raise SpectralPackageError('missing_dependency', f'lightgbm 패키지가 없다 ({e})')
        if not Path(model_file).exists():
            raise SpectralPackageError('missing_model', f'LightGBM 모델 파일이 없다: {Path(model_file).name}')
        self.n_classes = n_classes
        self.model = lightgbm.Booster(model_file=str(model_file))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.asarray(self.model.predict(np.asarray(X, dtype=np.float32)), dtype=float)
        if p.ndim == 1:
            p = np.column_stack([1 - p, p])
        if p.shape[1] != self.n_classes:
            raise SpectralPackageError('model_mismatch', f'LightGBM 출력 클래스 수 {p.shape[1]} != {self.n_classes}')
        return p


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    """Temperature Scaling: p^(1/T)를 다시 정규화한다. 순위(예측 클래스)는 바뀌지 않는다."""
    L = np.log(np.clip(P, 1e-12, None)) / float(T)
    L -= L.max(axis=1, keepdims=True)
    Q = np.exp(L)
    return Q / Q.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------- 입력 검증

def _as_matrix(X, what: str) -> np.ndarray:
    try:
        A = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise SpectralInputError('not_numeric', f'{what}에 숫자가 아닌 값이 있다')
    if A.ndim == 1:
        A = A[None, :]
    if A.ndim != 2 or A.shape[1] != _K:
        raise SpectralInputError('bad_shape', f'{what}의 모양이 {np.shape(X)}이다. (18,) 또는 (n, 18)이어야 한다')
    if A.shape[0] == 0:
        raise SpectralInputError('empty_input', f'{what}에 행이 없다')
    return A


def _reorder(A: np.ndarray, wavelengths, what: str) -> np.ndarray:
    """wavelengths가 표준 순서와 같으면 그대로, 18개 파장의 순열이면 표준 순서로 다시 놓는다. 그 밖에는 거부한다."""
    if wavelengths is None:
        raise SpectralInputError('wavelengths_required', f'NumPy 입력({what})에는 열의 파장 순서 wavelengths를 반드시 넘겨야 한다. '
                                 f'표준 순서는 {list(WAVELENGTHS)} (SpectralPredictor.wavelengths)')
    try:
        ws = [int(w) for w in wavelengths]
    except (TypeError, ValueError):
        raise SpectralInputError('bad_wavelengths', 'wavelengths는 정수 파장(nm) 18개여야 한다')
    if len(ws) != _K or sorted(ws) != list(WAVELENGTHS):
        raise SpectralInputError('bad_wavelengths', f'wavelengths가 AS7265x 18채널과 다르다: {ws}. 필요한 파장: {list(WAVELENGTHS)}')
    if tuple(ws) == WAVELENGTHS:
        return A
    return A[:, [ws.index(w) for w in WAVELENGTHS]]


def _calib_vector(v, n: int, wavelengths, what: str) -> np.ndarray:
    A = _as_matrix(v, what)
    A = _reorder(A, wavelengths, what)
    if A.shape[0] not in (1, n):
        raise SpectralInputError('bad_shape', f'{what}는 (18,) 또는 시료 수와 같은 (n, 18)이어야 한다')
    if not np.isfinite(A).all():
        raise SpectralInputError('calibration_not_finite', f'{what}에 NaN 또는 무한대가 있다')
    return np.broadcast_to(A, (n, _K)).astype(float)


class SpectralPredictor:
    """배포 모델 하나(대분류·소분류)를 불러와 예측한다.

    model_id     list_models()의 키. 예: 'tabicl_batch_white', 'tabicl_common_white', 'tabicl_robust',
                 'lightgbm_common_white', 'lightgbm_batch_diff'
    train_scope  'fabric'(원단 1,678개만 학습, 기본) 또는 'fabric_garment6'(원단 + 추가 학습용 의류 6벌 30조각)
    device       'cpu', 'cuda', 'cuda:0' … 또는 'auto'(CUDA가 있으면 cuda). LightGBM은 항상 CPU다
    targets      ('major3', 'minor5') 중 불러올 목표
    verify       True면 체크포인트·참조 데이터의 해시를 artifact.json과 대조한다
    """

    def __init__(self, model_id: str, train_scope: str = 'fabric', device: str = 'cpu', targets=('major3', 'minor5'),
                 package_root=None, verify: bool = True, n_jobs: int | None = None):
        t0 = time.perf_counter()
        self.root = _root(package_root)
        self.registry = package_info(self.root)
        if model_id not in self.registry['models']:
            raise SpectralInputError('unknown_model', f'알 수 없는 모델: {model_id}. 가능한 값: {sorted(self.registry["models"])}')
        self.model_id, self.cfg = model_id, self.registry['models'][model_id]
        if train_scope not in self.cfg['train_scopes']:
            raise SpectralInputError('unknown_train_scope', f'알 수 없는 학습 범위: {train_scope}. 가능한 값: {self.cfg["train_scopes"]}')
        self.train_scope = train_scope
        for t in targets:
            if t not in TARGETS:
                raise SpectralInputError('unknown_target', f'알 수 없는 목표: {t}. 가능한 값: {list(TARGETS)}')
        if list(self.registry['wavelengths']) != list(WAVELENGTHS):
            raise SpectralPackageError('registry_mismatch', 'registry.json의 파장 순서가 코드와 다르다')
        self.targets = tuple(targets)
        self.wavelengths = WAVELENGTHS
        self.base, self.transform = pre.parse_feature(self.cfg['feature'])
        self.common_wmd = np.asarray(self.registry['common_white_minus_dark'], dtype=float)
        self.backend_name = self.cfg['backend']
        self.device = self._resolve_device(device)
        self.artifacts, self.backends = {}, {}
        ref_cache = None
        for t in self.targets:
            adir = self.root / 'models' / model_id / train_scope / t
            art = _read_json(adir / 'artifact.json')
            if art['classes'] != list(TARGETS[t]) or art['feature'] != self.cfg['feature']:
                raise SpectralPackageError('artifact_mismatch', f'{model_id}/{train_scope}/{t}의 클래스 순서 또는 특징 정의가 코드와 다르다')
            if self.backend_name == 'tabicl':
                ckpt = self.root / self.registry['tabicl']['checkpoint']
                if verify and ckpt.exists() and sha256_file(ckpt) != self.registry['tabicl']['checkpoint_sha256']:
                    raise SpectralPackageError('checkpoint_hash', 'TabICL 체크포인트의 SHA-256이 registry.json과 다르다')
                verify_ckpt_done = True  # noqa: F841  (목표가 둘이어도 파일은 하나다. 해시는 한 번만 계산해도 되지만 단순하게 둔다)
                if ref_cache is None:
                    ref_cache = _load_reference(self.root, self.registry['train_scopes'][train_scope]['sources'])
                if verify and reference_content_hash(ref_cache, t) != art['train_content_sha256']:
                    raise SpectralPackageError('reference_hash', '학습 참조 데이터가 모델을 만들 때와 다르다(train_reference.csv 변경됨)')
                if len(ref_cache['sample_id']) != art['n_train']:
                    raise SpectralPackageError('reference_rows', '학습 참조 데이터의 행 수가 artifact.json과 다르다')
                Xtr = self._features(ref_cache['refl'], ref_cache['wmd'])
                y = np.array([TARGETS[t].index(v) for v in ref_cache[f'label_{t}']])
                params = dict(art['backend_params'])
                if n_jobs is not None:
                    params['n_jobs'] = n_jobs
                self.backends[t] = TabICLBackend(params, ckpt, self.device, len(TARGETS[t])).fit(Xtr, y)
            elif self.backend_name == 'lightgbm':
                mf = adir / 'model.txt'
                if verify and mf.exists() and sha256_file(mf) != art['model_file_sha256']:
                    raise SpectralPackageError('model_hash', f'{model_id}/{train_scope}/{t}/model.txt의 SHA-256이 artifact.json과 다르다')
                self.backends[t] = LightGBMBackend(mf, len(TARGETS[t]))
            else:
                raise SpectralPackageError('unknown_backend', f'알 수 없는 뒷단: {self.backend_name}')
            self.artifacts[t] = art
        self.load_seconds = time.perf_counter() - t0

    # ------------------------------------------------------------------ 내부

    def _resolve_device(self, device: str) -> str:
        if self.backend_name == 'lightgbm':
            return 'cpu'
        if device == 'auto':
            try:
                import torch
                return 'cuda' if torch.cuda.is_available() else 'cpu'
            except ImportError:                                    # pragma: no cover
                return 'cpu'
        return device

    def _features(self, refl_batch, wmd) -> np.ndarray:
        """(배치별 White 반사율, White − Dark) → 이 모델의 특징. 연구 코드 silsok.features.FeatureBuilder와 같은 계산이다."""
        X = refl_batch if self.base == 'refl_batch' else pre.to_common(refl_batch, wmd, self.common_wmd)
        return pre.transform(X, self.transform)

    def feature_names(self) -> list[str]:
        return pre.feature_names(self.base, self.transform)

    def describe(self) -> dict:
        return {'model_id': self.model_id, 'train_scope': self.train_scope, 'backend': self.backend_name, 'device': self.device,
                'feature': self.cfg['feature'], 'feature_names': self.feature_names(), 'wavelengths': list(WAVELENGTHS),
                'targets': {t: {'classes': list(TARGETS[t]), 'temperature': self.artifacts[t]['calibration']['temperature'],
                                'abstain': self.artifacts[t]['abstain'], 'n_train': self.artifacts[t]['n_train']} for t in self.targets},
                'package_version': self.registry['package_version'], 'load_seconds': round(self.load_seconds, 3)}

    def _prepare(self, X, input_kind, wavelengths, dark, white, white_minus_dark):
        """입력을 이 모델의 기준 신호로 바꾼다. 반환: (기준 신호 (n,18), 행별 오류 목록, 호출 수준 경고)."""
        if input_kind not in INPUT_KINDS:
            raise SpectralInputError('input_kind_required', f'input_kind를 지정해야 한다. 가능한 값: {list(INPUT_KINDS)}. '
                                     '입력 종류를 자동으로 추정하지 않는다')
        A = _reorder(_as_matrix(X, '입력'), wavelengths, '입력')
        n = len(A)
        notes = []
        wmd = None
        if white_minus_dark is not None and (dark is not None or white is not None):
            raise SpectralInputError('calibration_ambiguous', 'white_minus_dark와 dark/white를 함께 넘기지 않는다(둘 중 한 가지만)')
        if input_kind == 'raw':
            if dark is None or white is None:
                raise SpectralInputError('calibration_required', "input_kind='raw'에는 같은 Calibration의 dark와 white(Raw 카운트 18채널)가 필요하다")
            D, Wh = _calib_vector(dark, n, wavelengths, 'dark'), _calib_vector(white, n, wavelengths, 'white')
            wmd = Wh - D
        elif white_minus_dark is not None:
            wmd = _calib_vector(white_minus_dark, n, wavelengths, 'white_minus_dark')
        elif dark is not None or white is not None:
            if dark is None or white is None:
                raise SpectralInputError('calibration_required', 'dark와 white는 함께 넘겨야 한다')
            wmd = _calib_vector(white, n, wavelengths, 'white') - _calib_vector(dark, n, wavelengths, 'dark')
        if wmd is not None:
            if (wmd <= 0).any():
                raise SpectralInputError('calibration_invalid', 'White − Dark가 0 이하인 채널이 있다. White와 Dark가 바뀌었거나 Calibration이 잘못됐다')
            ratio = wmd / self.common_wmd
            if (ratio < 0.5).any() or (ratio > 2.0).any():
                notes.append({'code': 'white_far_from_training', 'message': 'White − Dark가 학습 때의 기준값(1~4차 평균)의 0.5~2배 범위를 벗어난 채널이 있다. '
                              f'비율 범위 {ratio.min():.2f}~{ratio.max():.2f}. 광원·거리·적분 시간이 학습 때와 다르면 결과를 믿을 수 없다'})
        row_err: list[dict | None] = [None] * n
        finite = np.isfinite(A).all(axis=1)
        for i in np.flatnonzero(~finite):
            row_err[i] = {'code': 'not_finite', 'message': '입력에 NaN 또는 무한대가 있다'}
        A_safe = np.where(np.isfinite(A), A, 1.0)
        if input_kind == 'raw':
            for i in np.flatnonzero(finite & (A < 0).any(axis=1)):
                row_err[i] = {'code': 'negative_raw', 'message': 'Raw 카운트가 음수인 채널이 있다'}
            refl_b, _ = pre.reflectance_batch_from_raw(A_safe, D, Wh)
            base = refl_b if self.base == 'refl_batch' else pre.to_common(refl_b, wmd, self.common_wmd)
        elif input_kind == 'reflectance_batch':
            if self.base == 'refl_batch':
                base = A_safe
            elif wmd is None:
                raise SpectralInputError('calibration_required', f"모델 {self.model_id}는 공통 White 반사율을 쓴다. input_kind='reflectance_batch'이면 "
                                         '그 반사율을 만들 때 쓴 Calibration의 white_minus_dark(또는 dark와 white)를 함께 넘겨야 공통 White 기준으로 바꿀 수 있다')
            else:
                base = pre.to_common(A_safe, wmd, self.common_wmd)
        else:                                                      # reflectance_common
            if self.base == 'refl_common':
                base = A_safe
            elif wmd is None:
                raise SpectralInputError('calibration_required', f"모델 {self.model_id}는 배치별 White 반사율을 쓴다. input_kind='reflectance_common'이면 "
                                         '그 측정의 white_minus_dark(또는 dark와 white)를 함께 넘겨야 배치별 White 기준으로 바꿀 수 있다')
            else:
                base = pre.to_batch(A_safe, wmd, self.common_wmd)
        for i in range(n):
            if row_err[i] is not None:
                continue
            if (base[i] <= 0).any():
                row_err[i] = {'code': 'nonpositive_reflectance', 'message': '반사율이 0 이하인 채널이 있다(Raw ≤ Dark 이거나 입력 종류가 틀렸다)'}
            elif (base[i] > REFLECTANCE_MAX).any():
                row_err[i] = {'code': 'reflectance_too_large', 'message': f'반사율이 {REFLECTANCE_MAX:.0f}%를 넘는 채널이 있다. '
                              'Raw 카운트를 반사율로 넘겼거나 White 기준이 틀렸을 가능성이 크다(input_kind 확인)'}
        return base, row_err, notes

    def _range_warnings(self, base_row: np.ndarray, target: str) -> list[dict]:
        rng = self.artifacts[target].get('train_base_range')
        if not rng:
            return []
        lo, hi = np.asarray(rng['min']), np.asarray(rng['max'])
        out = (base_row < lo * 0.5) | (base_row > hi * 2.0)
        if out.any():
            ws = [int(w) for w, o in zip(WAVELENGTHS, out) if o]
            return [{'code': 'outside_training_range', 'message': f'학습 데이터 범위(최솟값의 0.5배~최댓값의 2배)를 벗어난 채널: {ws}'}]
        return []

    # ------------------------------------------------------------------ 예측

    def predict_proba(self, X, target: str, input_kind: str = None, wavelengths=None, dark=None, white=None,
                      white_minus_dark=None, calibrated: bool = True) -> np.ndarray:
        """(n, K) 확률 행렬. 열 순서는 constants.TARGETS[target]. 유효하지 않은 행은 NaN이다(융합 쪽에서 '분광 없음'으로 처리)."""
        if target not in self.targets:
            raise SpectralInputError('unknown_target', f'불러오지 않은 목표: {target}')
        base, row_err, _ = self._prepare(X, input_kind, wavelengths, dark, white, white_minus_dark)
        return self._proba(base, row_err, target, calibrated)

    def _proba(self, base, row_err, target, calibrated=True):
        ok = np.array([e is None for e in row_err])
        K = len(TARGETS[target])
        P = np.full((len(base), K), np.nan)
        if ok.any():
            p = self.backends[target].predict_proba(pre.transform(base[ok], self.transform))
            p = p / p.sum(axis=1, keepdims=True)
            P[ok] = apply_temperature(p, self.artifacts[target]['calibration']['temperature']) if calibrated else p
        return P

    def predict(self, X, input_kind: str = None, wavelengths=None, dark=None, white=None, white_minus_dark=None,
                sample_ids=None, abstain_rule: str | None = 'default', abstain_threshold: float | dict | None = None,
                include_uncalibrated: bool = False) -> dict:
        """여러 시료(또는 한 시료)를 예측해 JSON으로 바꿀 수 있는 dict를 돌려준다.

        abstain_rule       'default'(artifact의 기본 규칙), 'acc95', 'cov80', 또는 None(보류하지 않음)
        abstain_threshold  직접 정한 임계값(0~1). 숫자 하나 또는 {'major3': .., 'minor5': ..}. 주면 abstain_rule보다 우선한다
        형식 오류는 SpectralInputError를 던진다. 예외 대신 dict로 받으려면 predict_safe를 쓴다.
        행 단위 값 오류(NaN, 0 이하 반사율 등)는 그 행의 status='invalid_input'으로 표시하고 나머지 행은 예측한다.
        """
        t0 = time.perf_counter()
        base, row_err, notes = self._prepare(X, input_kind, wavelengths, dark, white, white_minus_dark)
        n = len(base)
        if sample_ids is None:
            ids = [None] * n
        else:
            ids = [None if s is None else str(s) for s in (sample_ids if not isinstance(sample_ids, str) else [sample_ids])]
            if len(ids) != n:
                raise SpectralInputError('bad_sample_ids', f'sample_ids의 길이 {len(ids)}가 시료 수 {n}과 다르다')
        thr = {}
        for t in self.targets:
            ab = self.artifacts[t]['abstain']
            if abstain_threshold is not None:
                v = abstain_threshold[t] if isinstance(abstain_threshold, dict) else abstain_threshold
                if not (0.0 <= float(v) <= 1.0):
                    raise SpectralInputError('bad_threshold', 'abstain_threshold는 0~1이어야 한다')
                thr[t] = {'rule': 'custom', 'threshold': float(v)}
            elif abstain_rule is None:
                thr[t] = {'rule': None, 'threshold': None}
            else:
                rule = ab['default_rule'] if abstain_rule == 'default' else abstain_rule
                if rule not in ab['thresholds']:
                    raise SpectralInputError('bad_abstain_rule', f'알 수 없는 보류 규칙: {abstain_rule}. 가능한 값: {list(ab["thresholds"])}, None')
                thr[t] = {'rule': rule, 'threshold': float(ab['thresholds'][rule])}
        Pc = {t: self._proba(base, row_err, t, True) for t in self.targets}
        Pu = {t: self._proba(base, row_err, t, False) for t in self.targets} if include_uncalibrated else {}
        results = []
        for i in range(n):
            r = {'index': i, 'sample_id': ids[i], 'status': 'ok' if row_err[i] is None else 'invalid_input', 'error': row_err[i], 'warnings': []}
            if row_err[i] is None:
                r['warnings'] = self._range_warnings(base[i], self.targets[0])
                for t in self.targets:
                    cls = TARGETS[t]
                    p = Pc[t][i]
                    j = int(np.argmax(p))
                    conf = float(p[j])
                    block = {'label': cls[j], 'label_index': j, 'display': DISPLAY[cls[j]], 'display_ko': DISPLAY_KO[cls[j]], 'confidence': conf,
                             'abstain': bool(thr[t]['threshold'] is not None and conf < thr[t]['threshold']),
                             'probabilities': {c: float(v) for c, v in zip(cls, p)}}
                    if include_uncalibrated:
                        block['probabilities_uncalibrated'] = {c: float(v) for c, v in zip(cls, Pu[t][i])}
                    r[t] = block
                if 'major3' in r and 'minor5' in r:
                    r['major3_minor5_consistent'] = MAJOR3_OF_MINOR5[r['minor5']['label']] == r['major3']['label']
            else:
                for t in self.targets:
                    r[t] = None
            results.append(r)
        dt = time.perf_counter() - t0
        return {'ok': True, 'error': None, 'model_id': self.model_id, 'train_scope': self.train_scope,
                'package_version': self.registry['package_version'], 'backend': self.backend_name, 'device': self.device,
                'input_kind': input_kind, 'feature': self.cfg['feature'], 'probabilities_calibrated': True,
                'class_order': {t: list(TARGETS[t]) for t in self.targets}, 'abstain': thr,
                'n_samples': n, 'n_valid': int(sum(e is None for e in row_err)), 'inference_seconds': round(dt, 6),
                'seconds_per_sample': round(dt / n, 6), 'warnings': notes, 'results': results}

    def predict_one(self, x, **kw) -> dict:
        """시료 하나. predict의 결과에서 results[0]을 꺼내 호출 정보와 함께 돌려준다."""
        A = np.asarray(x, dtype=float) if not isinstance(x, np.ndarray) else x
        if A.ndim != 1:
            raise SpectralInputError('bad_shape', 'predict_one에는 길이 18의 1차원 값을 넘긴다')
        if 'sample_id' in kw:
            kw['sample_ids'] = [kw.pop('sample_id')]
        out = self.predict(A, **kw)
        res = out.pop('results')[0]
        return {**out, **res}

    def predict_safe(self, X, **kw) -> dict:
        """predict와 같지만 형식 오류·패키지 오류를 예외 대신 {'ok': False, 'error': {code, message}}로 돌려준다."""
        try:
            return self.predict(X, **kw)
        except (SpectralInputError, SpectralPackageError) as e:
            return {'ok': False, 'error': e.to_dict(), 'model_id': self.model_id, 'train_scope': self.train_scope, 'results': []}

    # ------------------------------------------------------------------ CSV

    def predict_csv(self, path, input_kind: str = None, calibration_csv=None, id_column: str = 'sample_id', **kw) -> dict:
        """CSV 파일을 예측한다. 열 이름으로 파장을 찾으므로 열 순서는 상관없다. 필요한 열(input_kind별 접두사):
             raw → raw_410 … raw_940,  reflectance_batch → refl_410 …,  reflectance_common → refl_common_410 …
           calibration_csv: 열 wavelength, dark_raw, white_raw (18행). raw 입력에는 필수, 반사율 입력에서 기준을 바꿀 때도 쓴다.
        """
        X, ids = read_input_csv(path, input_kind, id_column)
        if calibration_csv is not None:
            if kw.get('dark') is not None or kw.get('white') is not None or kw.get('white_minus_dark') is not None:
                raise SpectralInputError('calibration_ambiguous', 'calibration_csv와 dark/white/white_minus_dark를 함께 넘기지 않는다')
            kw['dark'], kw['white'] = read_calibration_csv(calibration_csv)
        return self.predict(X, input_kind=input_kind, wavelengths=WAVELENGTHS, sample_ids=ids, **kw)


def read_input_csv(path, input_kind: str, id_column: str = 'sample_id'):
    """반환: (X (n, 18) 표준 파장 순서, sample_id 목록 또는 None). ID는 문자열 그대로 읽는다."""
    import csv
    if input_kind not in INPUT_KINDS:
        raise SpectralInputError('input_kind_required', f'input_kind를 지정해야 한다. 가능한 값: {list(INPUT_KINDS)}')
    path = Path(path)
    if not path.exists():
        raise SpectralInputError('file_not_found', f'입력 파일이 없다: {path.name}')
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = list(reader)
    prefix = CSV_PREFIX[input_kind]
    need = [f'{prefix}{w}' for w in WAVELENGTHS]
    missing = [c for c in need if c not in header]
    if missing:
        other = [k for k, p in CSV_PREFIX.items() if k != input_kind and all(f'{p}{w}' in header for w in WAVELENGTHS)]
        hint = f" 이 파일에는 input_kind='{other[0]}'용 열이 있다. input_kind가 맞는지 확인한다." if other else ''
        raise SpectralInputError('missing_columns', f"input_kind='{input_kind}'에 필요한 열이 없다: {missing[:4]}{' …' if len(missing) > 4 else ''} "
                                 f'(필요한 열: {need[0]} … {need[-1]}).{hint}')
    if not rows:
        raise SpectralInputError('empty_input', '입력 파일에 데이터 행이 없다')

    def num(v):
        v = (v or '').strip()
        if v == '':
            return np.nan
        try:
            return float(v)
        except ValueError:
            raise SpectralInputError('not_numeric', f'숫자가 아닌 값이 있다: {v!r}')
    X = np.array([[num(r[c]) for c in need] for r in rows], dtype=float)
    ids = [r[id_column] for r in rows] if id_column in header else None
    return X, ids


def read_calibration_csv(path):
    """열 wavelength, dark_raw, white_raw → (dark, white) 표준 파장 순서의 (18,) 배열."""
    import csv
    path = Path(path)
    if not path.exists():
        raise SpectralInputError('file_not_found', f'Calibration 파일이 없다: {path.name}')
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    try:
        d = {int(float(r['wavelength'])): (float(r['dark_raw']), float(r['white_raw'])) for r in rows}
    except (KeyError, ValueError):
        raise SpectralInputError('bad_calibration_file', 'Calibration 파일에는 열 wavelength, dark_raw, white_raw가 숫자로 있어야 한다')
    if sorted(d) != list(WAVELENGTHS) or len(rows) != _K:
        raise SpectralInputError('bad_calibration_file', f'Calibration 파일의 파장이 18채널과 다르다: {sorted(d)}')
    return np.array([d[w][0] for w in WAVELENGTHS]), np.array([d[w][1] for w in WAVELENGTHS])
