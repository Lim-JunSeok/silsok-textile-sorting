"""White 기준값이 배치 지문으로 쓰였는지 점검한다. 산출물: reports/confound_v1/white_reference_*.csv

배경: 상대 반사율 = (Raw − Dark) / (White − Dark) × 100 이고 White 기준값은 Calibration 배치마다 다르다
(1차 대비 최대 +3.95% @860 nm, −3.69% @900 nm, 4차 배치). 소재가 배치와 겹치므로, 모델이 소재가 아니라
배치별 White 기준값의 차이(지문)를 읽었을 가능성이 있다. 채널 제거에서 900·860 nm가 가장 중요하게 나왔다.

D1. 공통 White로 다시 계산한 반사율로 학습·평가한다. 배치별 White를 네 배치의 평균 White로 바꾼다(Dark는 그대로).
    점수가 크게 떨어지면 배치별 White가 구분에 기여했다는 뜻이다(지문이든, 실제 장비 변화의 보정이든).
    점수가 유지되면 모델은 배치별 White 차이에 기대지 않는다.
D2. 지문 옮겨 붙이기: 원래 반사율로 학습한 모델에, 평가 시료만 "다른 배치의 White로 나눈 것처럼" 바꿔 넣는다.
    예측이 그 배치의 클래스 쪽으로 옮겨 가면 모델이 White 지문을 읽는다는 뜻이다.

설정은 고정이다(D-032와 같음). TabICL(L2)은 Nested CV 내부 Fold가 고른 조합이라 참고용이다.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from silsok import config
from silsok import preprocessing as pp
from silsok.experiment import Data
from silsok.models import MODELS
from silsok.splits import outer_splits

OUT = config.REPORTS_DIR / 'confound_v1'
CONFIGS = [('logreg', ('refl', 'standard'), 'prespecified'), ('lightgbm', ('refl', 'original'), 'prespecified'),
           ('tabicl', ('refl', 'original'), 'prespecified'), ('tabicl', ('refl', 'l2'), 'reference_inner_selected')]
BATCH_CLASSES = {'minor5': {1: ['cotton'], 2: ['polyester', 'nylon'], 3: ['nylon'], 4: ['cotton_nylon', 'cotton_polyester']},
                 'major3': {1: ['natural'], 2: ['synthetic'], 3: ['synthetic'], 4: ['blend']}}


def white_minus_dark() -> pd.DataFrame:
    refs = pd.read_csv(config.REPORTS_DIR / 'eda_v1' / 'calibration_references.csv')
    return refs.pivot(index='batch_no', columns='wavelength', values='white_minus_dark')[list(config.WAVELENGTHS)]


def _fit(spec, signal, X, y, train, device):
    pre = pp.make_preprocessor(signal[1]).fit(X[train])
    model = spec.build(dict(spec.defaults), 0, device if spec.gpu else 'cpu')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(np.asarray(pre.transform(X[train]), dtype=np.float32), y[train])
    return pre, model


def _predict(pre, model, X):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(model.predict(np.asarray(pre.transform(X), dtype=np.float32))).astype(int).ravel()


def _f1(data, pred):
    return float(f1_score(data.y, pred, labels=list(range(len(data.classes))), average='macro', zero_division=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    wmd = white_minus_dark()
    d1, d2 = [], []
    for target in ('major3', 'minor5'):
        data = Data(target)
        refl = data.X['refl']
        own = wmd.loc[data.batch].to_numpy()                       # 시료마다 자기 배치의 White − Dark
        common = wmd.to_numpy().mean(axis=0)
        variants = {'per_batch_white(original)': refl, 'common_white': refl * own / common}
        for model_key, signal, kind in CONFIGS:
            spec = MODELS[model_key]
            preds = {name: np.full(len(data.y), -1) for name in variants}
            moved = {t: np.full(len(data.y), -1) for t in (1, 2, 3, 4)}
            for _, train, test in outer_splits(data.groups, data.folds):
                for name, X in variants.items():
                    pre, model = _fit(spec, signal, X, data.y, train, a.device)
                    preds[name][test] = _predict(pre, model, X[test])
                    if name.startswith('per_batch'):
                        for t in moved:                             # 평가 시료만 배치 t의 White로 나눈 것처럼 바꾼다
                            moved[t][test] = _predict(pre, model, (refl * own / wmd.loc[t].to_numpy())[test])
            base = preds['per_batch_white(original)']
            for name, p in preds.items():
                d1.append({'target': target, 'model': model_key, 'signal': pp.signal_name(signal), 'config_kind': kind, 'reflectance': name,
                           'macro_f1': _f1(data, p), 'accuracy': float((p == data.y).mean()),
                           'predictions_changed_vs_original': float((p != base).mean())})
                print(d1[-1], flush=True)
            for t, p in moved.items():
                other = data.batch != t                              # 자기 배치로 바꾸는 것은 변화가 없다
                target_classes = [data.classes.index(c) for c in BATCH_CLASSES[target][t]]
                to_t = np.isin(p, target_classes)
                d2.append({'target': target, 'model': model_key, 'signal': pp.signal_name(signal), 'config_kind': kind,
                           'white_of_batch': t, 'n_samples_from_other_batches': int(other.sum()),
                           'accuracy_original': float((base[other] == data.y[other]).mean()),
                           'accuracy_after': float((p[other] == data.y[other]).mean()),
                           'predictions_changed': float((p[other] != base[other]).mean()),
                           'predicted_as_that_batch_class_before': float(np.isin(base[other], target_classes).mean()),
                           'predicted_as_that_batch_class_after': float(to_t[other].mean())})
                print(d2[-1], flush=True)
            pd.DataFrame(d1).to_csv(OUT / 'white_reference_common.csv', index=False, encoding='utf-8-sig')
            pd.DataFrame(d2).to_csv(OUT / 'white_reference_transfer.csv', index=False, encoding='utf-8-sig')
    print(pd.DataFrame(d1).round(3).to_string(index=False))
    print(pd.DataFrame(d2).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
