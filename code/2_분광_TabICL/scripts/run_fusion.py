"""E-027 센서별 예측 파일을 받아 검증하고 7개 조합 × 융합 방법을 같은 Fold·같은 공통 시료 집합에서 평가한다.

예) 분광만 있을 때(지금 상태):
  python scripts/run_fusion.py --name spectral_tabicl_per_batch \
      --spectral reports/fusion_v1/spectral_oof_major3__tabicl__per_batch.csv
예) 세 센서가 모두 있을 때:
  python scripts/run_fusion.py --name all3 --spectral <분광.csv> --microscope <현미경.csv> --dielectric <유전율.csv> \
      [--features-spectral reports/fusion_v1/spectral_features__per_batch.csv --features-microscope <…> --features-dielectric <…>] \
      [--external-spectral reports/fusion_v1/spectral_garments_major3__tabicl__per_batch.csv --external-microscope <…>]

입력이 없는 센서가 낀 조합은 '입력 없음'으로 남는다. 값을 지어내지 않는다. 산출물: reports/fusion_v1/runs/<name>/
외부(의류) 평가는 원단 OOF 전체로 정한 융합 규칙을 그대로 적용한 기술용 결과다. 시험용 의류로 방법·가중치를 고르지 않는다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from silsok import config, external, fusion, plotting
from silsok.experiment import git_commit
from silsok.source_verify import sha256_file
from silsok.splits import load_folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    for s in fusion.SENSORS:
        ap.add_argument(f'--{s}', type=Path, help=f'{fusion.SENSOR_KO[s]} 예측 파일(공통 스키마)')
        ap.add_argument(f'--features-{s}', type=Path, help=f'{fusion.SENSOR_KO[s]} 특징 파일(f_* 열)')
        ap.add_argument(f'--external-{s}', type=Path, help=f'{fusion.SENSOR_KO[s]} 외부(의류) 예측 파일, split=external')
    ap.add_argument('--common-set', choices=['all_available', 'per_combination'], default='all_available')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--no-bootstrap', action='store_true')
    a = ap.parse_args()
    out = config.REPORTS_DIR / 'fusion_v1' / 'runs' / a.name
    out.mkdir(parents=True, exist_ok=True)
    folds = load_folds('v1')
    preds = {s: fusion.read_table(getattr(a, s)) for s in fusion.SENSORS if getattr(a, s)}
    feats = {s: fusion.read_table(getattr(a, f'features_{s}')) for s in fusion.SENSORS if getattr(a, f'features_{s}')}
    if not preds:
        raise SystemExit('센서 예측 파일이 하나도 없다')
    table, report = fusion.evaluate_combinations(preds, folds, feats or None, common_set=a.common_set, bootstrap=not a.no_bootstrap, device=a.device)
    table.to_csv(out / 'fusion_results.csv', index=False, encoding='utf-8-sig')
    report.update({'experiment_id': 'E-027', 'name': a.name, 'git_commit': git_commit(),
                   'inputs': {s: {'path': str(getattr(a, s)), 'sha256': sha256_file(getattr(a, s))} for s in preds},
                   'feature_inputs': {s: str(getattr(a, f'features_{s}')) for s in feats},
                   'sensors_without_input': [s for s in fusion.SENSORS if s not in preds],
                   'folds_sha256': sha256_file(config.SPLITS_DIR / 'folds_v1_master.csv')})

    # 외부(의류) 적용: 원단 OOF로 정한 규칙을 그대로 쓴다
    ext = {s: fusion.read_table(getattr(a, f'external_{s}')) for s in fusion.SENSORS if getattr(a, f'external_{s}')}
    if ext:
        for s, df in ext.items():
            fusion.require_valid(df, f'external-{s}', require_fold=False)
        gar = external.load_garments()
        truth = gar.groupby('group_id')['label_major3'].first()
        test_ids = set(gar.loc[np.isin(gar['group_id'], ['G3', 'G4', 'G5', 'G7', 'G8', 'G10', 'G12', 'G14']), 'group_id'])
        rows = []
        for combo in fusion.COMBINATIONS:
            if not all(s in ext and s in preds for s in combo):
                rows.append({'combination': fusion.combination_name(combo), 'method': '-', 'status': '입력 없음'})
                continue
            for method in (('single',) if len(combo) == 1 else fusion.LATE_METHODS):
                p = fusion.apply_late_fusion_external(preds, ext, folds, combo, 'equal_weight' if method == 'single' else method)
                p = p[p['group_id'].isin(truth.index)]
                g = p.groupby('group_id')[list(fusion.PROB_COLUMNS)].mean()
                g_pred = np.array(fusion.CLASSES)[g.to_numpy().argmax(axis=1)]
                ok = g_pred == truth.loc[g.index].to_numpy()
                is_test = np.array([i in test_ids for i in g.index])
                piece_ok = np.array(fusion.CLASSES)[p[list(fusion.PROB_COLUMNS)].to_numpy().argmax(axis=1)] == truth.loc[p['group_id']].to_numpy()
                rows.append({'combination': fusion.combination_name(combo), 'method': method, 'status': 'ok', 'n_pieces': len(p), 'piece_accuracy': float(piece_ok.mean()),
                             'n_garments': len(g), 'garments_correct': int(ok.sum()), 'n_test_garments': int(is_test.sum()),
                             'test_garments_correct': int(ok[is_test].sum())})
        pd.DataFrame(rows).to_csv(out / 'fusion_external_garments.csv', index=False, encoding='utf-8-sig')
        report['external_note'] = '원단 OOF 전체로 정한 융합 규칙을 의류에 그대로 적용한 기술용 결과. 시험용 8벌로 방법·가중치를 고르지 않는다.'
    external.write_json(out / 'fusion_report.json', report)

    ok = table[table['status'] == 'ok'].copy()
    if 'macro_f1' in ok.columns and len(ok):
        ok = ok[ok['macro_f1'].notna()]
        plotting.setup()
        methods = [m for m in ('single', *fusion.LATE_METHODS, *fusion.FEATURE_METHODS) if m in set(ok['method'])]
        combos = [fusion.combination_name(c) for c in fusion.COMBINATIONS]
        fig, ax = plotting.new_figure(9.5, 4.2)
        width = 0.8 / max(len(methods), 1)
        for i, m in enumerate(methods):
            d = ok[ok['method'] == m].set_index('combination')
            x = [combos.index(c) + (i - (len(methods) - 1) / 2) * width for c in d.index]
            ax.bar(x, d['macro_f1'], width=width * 0.92, color=plotting.SERIES[i], label=m)
            if 'macro_f1_ci_low' in d.columns:
                ax.vlines(x, d['macro_f1_ci_low'], d['macro_f1_ci_high'], color=plotting.INK2, lw=1)
        for j, c in enumerate(combos):
            if c not in set(ok['combination']):
                ax.text(j, 0.03, '입력\n없음', ha='center', va='bottom', fontsize=8, color=plotting.INK2)
        ax.set_xticks(range(len(combos)), ['+'.join(fusion.SENSOR_KO[s] for s in c) for c in fusion.COMBINATIONS], fontsize=8)
        ax.set_xlim(-0.6, len(combos) - 0.4); ax.set_ylim(0, 1.0); ax.set_ylabel('대분류 3종 Macro F1 (Outer 5-Fold OOF)')
        plotting.top_legend(ax, f'센서 조합별 성능 — {a.name}', ncol=min(len(methods), 6))
        n = int(ok['n_eval_samples'].iloc[0])
        plotting.caption(fig, f"공통 평가 시료 {n}개({a.common_set}). 세로선은 MASTER 단위 부트스트랩 95% 구간. '입력 없음'은 그 센서의 예측 파일이 아직 없다는 뜻이며 값은 만들지 않았다.\n"
                              '소재와 Calibration 배치가 겹쳐 있어 이 교차검증 점수를 소재 분류 성능으로 읽으면 안 된다(D-009).')
        plotting.save_all(fig, out / 'fig_fusion_combinations.png', data=table)
    pd.set_option('display.width', 250)
    cols = [c for c in ('combination', 'method', 'status', 'meta_fit', 'n_eval_samples', 'macro_f1', 'macro_f1_ci_low', 'macro_f1_ci_high', 'accuracy') if c in table.columns]
    print(table[cols].round(3).to_string(index=False))
    print(json.dumps({'coverage': {k: v for k, v in report['coverage'].items() if k != 'missing_by_sensor'}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
