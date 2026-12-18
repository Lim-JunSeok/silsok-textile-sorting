"""E-022 추가 모델(LDA, QDA)의 Nested Grouped CV. `experiment.run_nested`와 같은 절차를 등록부만 바꿔 수행한다.

절차(D-027과 동일): Outer Fold마다 (A) 기본 설정으로 모든 신호 조합의 Inner 3-Fold 점수 → 상위 3개,
(B) 그 안에서 Optuna TPE로 하이퍼파라미터·신호 조합 탐색, 외부 학습 세트 전체로 다시 학습해 외부 평가 세트를 한 번 예측.
선택은 Inner Fold 점수로만 한다. 산출물: reports/nested_v1_extra/ (배치별 White), reports/nested_v1_extra_commonwhite/ (공통 White).
기존 16종의 결과 폴더(nested_v1, nested_v1_commonwhite)에는 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from silsok import config
from silsok import preprocessing as pp
from silsok.experiment import Data, _macro_f1, _tune_outer_fold, fit_predict, git_commit, summarize
from silsok.extra_models import EXTRA_MODELS
from silsok.splits import outer_splits

OUT = {'per_batch': config.REPORTS_DIR / 'nested_v1_extra', 'common': config.REPORTS_DIR / 'nested_v1_extra_commonwhite'}


def run(model_key: str, target: str, white: str, seed: int = 0, top_signals: int = 3) -> dict:
    spec, data = EXTRA_MODELS[model_key], Data(target, 'all18', white=white)
    out_dir = OUT[white]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{model_key}__{target}__all18'
    result_path = out_dir / f'{stem}.json'
    if result_path.exists():
        return json.loads(result_path.read_text(encoding='utf-8'))
    t0 = time.time()
    pred = np.full(len(data.y), -1)
    proba = np.full((len(data.y), len(data.classes)), np.nan)
    folds = []
    for k, train, test in outer_splits(data.groups, data.folds):
        tf = time.time()
        rec = _tune_outer_fold(spec, data, k, seed, 'cpu', spec.n_trials, top_signals)
        p, pr = fit_predict(spec, rec['best']['params'], pp.parse_signal(rec['best']['signal']), data, train, test, seed, 'cpu')
        pred[test] = p
        if pr is not None:
            proba[test] = pr
        folds.append({'outer_fold': k, **rec['best'], 'outer_macro_f1': _macro_f1(data, test, p), 'n_trials_done': rec['n_trials_done'],
                      'seconds': round(time.time() - tf, 1), 'stage_a_top3': dict(sorted(rec['stage_a'].items(), key=lambda kv: -kv[1])[:3])})
        print(f"[{stem} {white}] fold {k}: {rec['best']['signal']} inner {rec['best']['inner_macro_f1']:.3f} -> outer {folds[-1]['outer_macro_f1']:.3f}", flush=True)
    preds = pd.DataFrame({'sample_id': data.sample_id, 'group_id': data.groups, 'outer_fold': data.outer_fold,
                          'y_true': data.y_label, 'y_pred': np.array(data.classes)[pred]})
    for i, c in enumerate(data.classes):
        preds[f'proba_{c}'] = proba[:, i]
    preds.to_csv(out_dir / f'{stem}__predictions.csv', index=False, encoding='utf-8-sig')
    result = {'model': model_key, 'model_name': spec.name, 'target': target, 'region': 'all18', 'seed': seed, 'device': 'cpu',
              'n_trials_per_fold': spec.n_trials, 'top_signals': top_signals, 'signals_searched': [pp.signal_name(s) for s in spec.signals],
              'selection_data': 'inner 3-fold of each outer training set only', 'metrics': summarize(data, pred),
              'inner_macro_f1_mean': float(np.mean([f['inner_macro_f1'] for f in folds])), 'folds': folds,
              'seconds': round(time.time() - t0, 1), 'git_commit': git_commit(),
              'finished_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), **data.provenance}
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=list(EXTRA_MODELS))
    ap.add_argument('--whites', nargs='*', default=['per_batch', 'common'])
    a = ap.parse_args()
    rows = []
    for white in a.whites:
        for target in ('major3', 'minor5'):
            for m in a.models:
                r = run(m, target, white)
                mm = r['metrics']
                rows.append({'white': white, 'target': target, 'model': m, 'macro_f1': mm['macro_f1'],
                             'macro_f1_ci_low': mm['bootstrap']['macro_f1_ci_low'], 'macro_f1_ci_high': mm['bootstrap']['macro_f1_ci_high'],
                             'macro_f1_fold_mean': mm['per_fold']['macro_f1_mean'], 'macro_f1_fold_sd': mm['per_fold']['macro_f1_sd'],
                             'balanced_accuracy': mm['balanced_accuracy'], 'accuracy': mm['accuracy'],
                             'master_weighted_macro_f1': mm['master_weighted_macro_f1'], 'inner_macro_f1_mean': r['inner_macro_f1_mean'],
                             'signals_selected': '|'.join(sorted({f['signal'].replace('|', ':') for f in r['folds']})), 'seconds': r['seconds']})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(config.REPORTS_DIR / 'nested_v1_extra' / 'summary_extra_models.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
