"""분할 민감도 점검: 확정 Fold가 아닌 다른 그룹 분할에서도 점수가 비슷한가(O-005).

확정 Fold(`splits/folds_v1_master.csv`)는 바꾸지 않는다. 같은 설계 규칙(소분류 × 배치 그룹 층화)에 시드만 바꾼
대체 분할을 메모리에서 만들어, 미리 고정한 설정 3개를 외부 5-Fold로 평가한다. 선택이 없으므로 내부 Fold는 쓰지 않는다.
설정은 Nested CV 결과를 보기 전에 정했다: 상대 반사율에 로지스틱 회귀(StandardScaler), LightGBM(Original), TabICL(Original), 모두 기본값.
산출물: reports/split_sensitivity_v1/
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from silsok import config
from silsok.dataset import load_samples, training_pool
from silsok.experiment import Data, fit_predict
from silsok.folds import assign_folds, group_table
from silsok.metrics import compute_metrics
from silsok.models import MODELS
from silsok.splits import outer_splits

OUT = config.REPORTS_DIR / 'split_sensitivity_v1'
CONFIGS = [('logreg', ('refl', 'standard')), ('lightgbm', ('refl', 'original')), ('tabicl', ('refl', 'original'))]
SEEDS = list(range(1, 11))


def evaluate(model_key, signal, data: Data, folds: pd.DataFrame, device: str) -> dict:
    spec = MODELS[model_key]
    pred = np.full(len(data.y), -1)
    for _, train, test in outer_splits(data.groups, folds):
        pred[test], _ = fit_predict(spec, spec.defaults, signal, data, train, test, 0, device if spec.gpu else 'cpu')
    m = compute_metrics(data.y_label, np.array(data.classes)[pred], data.classes, data.groups)
    return {'macro_f1': m['macro_f1'], 'accuracy': m['accuracy'], 'master_weighted_macro_f1': m['master_weighted_macro_f1']}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / 'split_sensitivity.csv'
    rows = pd.read_csv(out).to_dict('records') if out.exists() else []
    seen = {(r['split'], r['model'], r['target']) for r in rows}
    groups = group_table(training_pool(load_samples('v1')))
    splits = {'frozen': None}
    for seed in SEEDS:
        fold_of, _ = assign_folds(groups, config.N_OUTER_FOLDS, seed, n_candidates=1000)
        splits[f'seed{seed}'] = pd.DataFrame({'group_id': groups['group_id'].astype(str), 'outer_fold': fold_of})
    for target in ('major3', 'minor5'):
        data = Data(target)
        frozen = data.folds[['group_id', 'outer_fold']]
        for name, folds in splits.items():
            folds = frozen if folds is None else folds
            for model_key, signal in CONFIGS:
                if (name, model_key, target) in seen:
                    continue
                rows.append({'split': name, 'model': model_key, 'target': target, 'signal': '|'.join(signal),
                             **evaluate(model_key, signal, data, folds, a.device)})
                pd.DataFrame(rows).to_csv(out, index=False, encoding='utf-8-sig')
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    alt = df[df['split'] != 'frozen'].groupby(['target', 'model'])['macro_f1'].agg(['mean', 'std', 'min', 'max', 'count'])
    fr = df[df['split'] == 'frozen'].set_index(['target', 'model'])['macro_f1'].rename('frozen')
    summary = alt.join(fr).round(3).reset_index()
    summary.to_csv(OUT / 'summary.csv', index=False, encoding='utf-8-sig')
    (OUT / 'summary.json').write_text(json.dumps({'seeds': SEEDS, 'n_candidates': 1000, 'configs': [[m, list(s)] for m, s in CONFIGS],
                                                  'rows': summary.to_dict('records')}, ensure_ascii=False, indent=1), encoding='utf-8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
