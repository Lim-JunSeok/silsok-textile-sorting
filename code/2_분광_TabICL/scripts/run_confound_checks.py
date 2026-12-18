"""소재-배치 교란 점검(모델 비교 뒤). 산출물: reports/confound_v1/

A. 같은 배치 안의 소재 구분(배치 교란이 없는 유일한 비교)
   - 4차 배치: 면·나일론(MASTER 8) 대 면·폴리(MASTER 5)
   - 2차 배치: 폴리에스터(MASTER 7) 대 나일론(MASTER 3)
   그 배치의 시료만으로 MASTER 하나씩 빼며(LOGO) 이진 분류한다. MASTER 단위로 정답을 바꿔 붙인 귀무분포와 비교한다.
B. 배치와 소재가 충돌하는 시험
   - 2차 배치 나일론 MASTER 3개를 모두 빼고 학습한다. 학습 데이터에서 2차 배치의 클래스는 폴리에스터뿐이다.
     빼 둔 나일론을 모델이 '나일론'(소재)으로 부르는지 '폴리에스터'(같은 배치)로 부르는지 본다.
   - 3차 배치 나일론 MASTER 13개를 모두 빼고 학습해 같은 것을 본다(학습의 나일론은 2차 배치 3개뿐).
C. Nested CV 예측의 오류 구조(소분류): 오답이 같은 배치의 클래스로 가는지, 다른 배치의 클래스로 가는지.

A·B의 설정은 Nested CV 결과와 무관하게 고정했다: 상대 반사율에 로지스틱 회귀(StandardScaler), LightGBM(Original), TabICL(Original), 기본값.
참고용으로 TabICL(L2)도 함께 낸다. 이 조합은 Nested CV의 내부 Fold가 5번 모두 고른 것이라 사전 지정이 아니다.
"""
from __future__ import annotations

import argparse
import itertools
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from silsok import config
from silsok import preprocessing as pp
from silsok.experiment import Data, fit_predict
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'confound_v1'
CONFIGS = [('logreg', ('refl', 'standard'), 'prespecified'), ('lightgbm', ('refl', 'original'), 'prespecified'),
           ('tabicl', ('refl', 'original'), 'prespecified'), ('tabicl', ('refl', 'l2'), 'reference_inner_selected')]
BATCH_OF_CLASS = {'cotton': {1}, 'polyester': {2}, 'nylon': {2, 3}, 'cotton_nylon': {4}, 'cotton_polyester': {4}}


def _fit_predict_binary(model_key, signal, X, y, train, test, device):
    spec = MODELS[model_key]
    pre = pp.make_preprocessor(signal[1]).fit(X[train])
    model = spec.build(dict(spec.defaults), 0, device if spec.gpu else 'cpu')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(np.asarray(pre.transform(X[train]), dtype=np.float32), y[train])
        return np.asarray(model.predict(np.asarray(pre.transform(X[test]), dtype=np.float32))).astype(int).ravel()


def _logo(model_key, signal, X, y, groups, device):
    pred = np.full(len(y), -1)
    for g in np.unique(groups):
        test = groups == g
        pred[test] = _fit_predict_binary(model_key, signal, X, y, np.flatnonzero(~test), np.flatnonzero(test), device)
    return pred


def within_batch(data: Data, batch: int, positive: str, negative: str, device: str, n_null: int, null_models: set) -> list[dict]:
    rows = np.flatnonzero((data.batch == batch) & np.isin(data.minor5, [positive, negative]))
    groups, labels = data.groups[rows], data.minor5[rows]
    y = (labels == positive).astype(int)
    masters = np.unique(groups)
    is_pos = np.array([labels[groups == g][0] == positive for g in masters])
    n_pos = int(is_pos.sum())
    out = []
    for model_key, signal, kind in CONFIGS:
        X = data.X[signal[0]][rows]
        pred = _logo(model_key, signal, X, y, groups, device)
        ba = float(balanced_accuracy_score(y, pred))
        per_master = {g: float((pred[groups == g] == y[groups == g]).mean()) for g in masters}
        rec = {'check': 'within_batch', 'batch': batch, 'positive': positive, 'negative': negative, 'model': model_key,
               'signal': pp.signal_name(signal), 'config_kind': kind, 'n_samples': int(len(rows)),
               'n_masters_positive': n_pos, 'n_masters_negative': int(len(masters) - n_pos), 'balanced_accuracy': ba,
               'recall_positive': float(pred[y == 1].mean()), 'recall_negative': float(1 - pred[y == 0].mean()),
               'masters_majority_correct': int(sum(v > 0.5 for v in per_master.values())), 'n_masters': int(len(masters)),
               'per_master_accuracy': per_master}
        if (model_key, kind) in null_models:
            combos = list(itertools.combinations(range(len(masters)), n_pos))
            actual = tuple(np.flatnonzero(is_pos))
            exact = len(combos) <= n_null
            if not exact:
                rng = np.random.default_rng(0)
                combos = [combos[i] for i in rng.choice(len(combos), size=n_null, replace=False)]
            null = []
            for c in combos:
                if c == actual:
                    continue
                y_null = np.isin(groups, masters[list(c)]).astype(int)
                null.append(balanced_accuracy_score(y_null, _logo(model_key, signal, X, y_null, groups, device)))
            null = np.array(null)
            rec.update({'null_kind': 'exact_all_master_relabelings' if exact else 'random_master_relabelings', 'null_n': int(len(null)),
                        'null_median': float(np.median(null)), 'null_p95': float(np.quantile(null, 0.95)), 'null_max': float(null.max()),
                        'p_value': float((1 + (null >= ba).sum()) / (1 + len(null)))})
        out.append(rec)
        print({k: v for k, v in rec.items() if k != 'per_master_accuracy'}, flush=True)
    return out


def leave_nylon_batch_out(data: Data, batch: int, device: str) -> list[dict]:
    held = (data.minor5 == 'nylon') & (data.batch == batch)
    train, test = np.flatnonzero(~held), np.flatnonzero(held)
    out = []
    for model_key, signal, kind in CONFIGS:
        spec = MODELS[model_key]
        pred, _ = fit_predict(spec, spec.defaults, signal, data, train, test, 0, device if spec.gpu else 'cpu')
        names = np.array(data.classes)[pred]
        share = {c: float((names == c).mean()) for c in data.classes}
        per_master = {g: {c: int(((names == c) & (data.groups[test] == g)).sum()) for c in data.classes if ((names == c) & (data.groups[test] == g)).any()}
                      for g in np.unique(data.groups[test])}
        rec = {'check': 'leave_nylon_batch_out', 'held_out_batch': batch, 'model': model_key, 'signal': pp.signal_name(signal),
               'config_kind': kind, 'n_held_out_samples': int(len(test)), 'n_held_out_masters': int(len(per_master)),
               'nylon_masters_left_in_training': int(len(np.unique(data.groups[train][data.minor5[train] == 'nylon']))),
               **{f'predicted_{c}': v for c, v in share.items()}, 'per_master_predictions': per_master}
        out.append(rec)
        print({k: v for k, v in rec.items() if k != 'per_master_predictions'}, flush=True)
    return out


def error_structure(data: Data) -> pd.DataFrame:
    rows = []
    batch_of = dict(zip(data.sample_id, data.batch))
    for path in sorted((config.REPORTS_DIR / 'nested_v1').glob('*__minor5__all18__predictions.csv')):
        p = pd.read_csv(path, dtype={'sample_id': str, 'group_id': str})
        b = p['sample_id'].map(batch_of).to_numpy()
        yt, yp = p['y_true'].to_numpy(), p['y_pred'].to_numpy()
        wrong = yt != yp
        same_batch = np.array([bi in BATCH_OF_CLASS[c] for bi, c in zip(b, yp)])
        m2, m4 = (b == 2) & np.isin(yp, ['polyester', 'nylon']), (b == 4) & np.isin(yp, ['cotton_nylon', 'cotton_polyester'])
        rows.append({'model': path.name.split('__')[0], 'accuracy': float((~wrong).mean()), 'n_errors': int(wrong.sum()),
                     'errors_to_class_of_other_batch': int((wrong & ~same_batch).sum()),
                     'errors_to_class_of_same_batch': int((wrong & same_batch).sum()),
                     'share_of_errors_crossing_batch': float((wrong & ~same_batch).sum() / max(wrong.sum(), 1)),
                     'prediction_consistent_with_batch': float(same_batch.mean()),
                     'batch2_poly_vs_nylon_accuracy': float((yt[m2] == yp[m2]).mean()),
                     'batch4_cn_vs_cp_accuracy': float((yt[m4] == yp[m4]).mean())})
    return pd.DataFrame(rows).sort_values('accuracy', ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--n-null', type=int, default=300)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = Data('minor5')
    err = error_structure(data)
    err.to_csv(OUT / 'error_structure_minor5.csv', index=False, encoding='utf-8-sig')
    print(err.round(3).to_string(index=False), flush=True)
    null_models = {('logreg', 'prespecified'), ('tabicl', 'prespecified')}
    results = []
    results += leave_nylon_batch_out(data, 2, a.device)
    results += leave_nylon_batch_out(data, 3, a.device)
    results += within_batch(data, 2, 'nylon', 'polyester', a.device, a.n_null, null_models)
    results += within_batch(data, 4, 'cotton_polyester', 'cotton_nylon', a.device, a.n_null, {('logreg', 'prespecified')})
    (OUT / 'confound_checks.json').write_text(json.dumps({'configs': [[m, list(s), k] for m, s, k in CONFIGS], 'results': results,
                                                          **data.provenance}, ensure_ascii=False, indent=1), encoding='utf-8')
    flat = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in results])
    flat.to_csv(OUT / 'confound_checks.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
