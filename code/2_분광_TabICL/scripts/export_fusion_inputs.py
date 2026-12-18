"""E-027 분광 쪽 융합 입력을 공통 스키마(silsok.fusion)로 내보낸다. 새 학습은 하지 않는다. 산출물: reports/fusion_v1/

  spectral_oof_major3__<모델>__<white>.csv    원단 1,678개의 Outer Fold OOF 대분류 확률 [Cotton, Single Synthetic, Blend]
  spectral_oof_minor5__<모델>__<white>.csv    같은 예측의 소분류 5종 확률(융합 스키마 밖의 참고 파일)
  spectral_garments_major3__<모델>__<white>.csv  의류 70조각에 대한 고정 원단 모델(다섯 Fold 모델 평균)의 확률, split=external
  spectral_remeasured_major3__<모델>__<white>.csv 재현성 재측정 10건(그 MASTER가 학습에 없던 Fold 모델), split=external
  spectral_features__<white>.csv              특징 수준 융합용 분광 특징(f_refl_410 … f_refl_940, 상대 반사율 %)
  common_folds_master.csv / common_folds_samples.csv  팀 공유용 공통 Fold 분할표(splits/의 사본)
  schema.json, export_manifest.json

Inner OOF(엄밀한 Stacking·가중 융합용)는 scripts/run_ensemble.py가 만든 것을 --with-inner 로 덧붙인다.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tomllib

import numpy as np
import pandas as pd

from silsok import config, external, fusion
from silsok.experiment import git_commit
from silsok.source_verify import sha256_file

OUT = config.REPORTS_DIR / 'fusion_v1'
MODELS = ('tabicl', 'tabpfn', 'logreg', 'lightgbm')
WHITES = ('per_batch', 'common')
INNER_DIR = config.REPORTS_DIR / 'ensemble_v1' / 'inner_oof'


def _oof(model: str, target: str, white: str) -> pd.DataFrame:
    return external.stored_predictions(model, target, white)


def export_oof(model: str, white: str, with_inner: bool) -> dict:
    p = _oof(model, 'major3', white)
    P = p[[f'proba_{c}' for c in config.MAJOR3_CLASSES]].to_numpy(dtype=float)
    assert np.isfinite(P).all(), f'{model}: 확률 없음'
    P = P / P.sum(axis=1, keepdims=True)                        # 저장 때 소수 5자리로 반올림돼 합이 1에서 조금 벗어난다
    out = pd.DataFrame({'sensor': 'spectral', 'sample_id': p['sample_id'], 'group_id': p['group_id'], 'outer_fold': p['outer_fold'],
                        **dict(zip(fusion.PROB_COLUMNS, P.T)), 'y_true': p['y_true'], 'split': fusion.SPLIT_OUTER,
                        'for_outer_fold': np.nan, 'model': model})
    n_inner = 0
    inner_file = INNER_DIR / f'{model}__major3__{white}.csv'
    if with_inner and inner_file.exists():
        q = pd.read_csv(inner_file, dtype={'sample_id': str, 'group_id': str})
        Q = q[[f'proba_{c}' for c in config.MAJOR3_CLASSES]].to_numpy(dtype=float)
        Q = Q / Q.sum(axis=1, keepdims=True)
        fold_of = dict(zip(p['sample_id'], p['outer_fold']))
        inner = pd.DataFrame({'sensor': 'spectral', 'sample_id': q['sample_id'], 'group_id': q['group_id'],
                              'outer_fold': q['sample_id'].map(fold_of), **dict(zip(fusion.PROB_COLUMNS, Q.T)), 'y_true': q['y_true'],
                              'split': fusion.SPLIT_INNER, 'for_outer_fold': q['for_outer_fold'], 'model': model})
        out, n_inner = pd.concat([out, inner], ignore_index=True), len(inner)
    path = OUT / f'spectral_oof_major3__{model}__{white}.csv'
    out.to_csv(path, index=False, encoding='utf-8-sig')
    m5 = _oof(model, 'minor5', white)
    m5 = m5.rename(columns={f'proba_{c}': f'p_{c}' for c in config.MINOR5_CLASSES}).assign(sensor='spectral', model=model)
    m5.to_csv(OUT / f'spectral_oof_minor5__{model}__{white}.csv', index=False, encoding='utf-8-sig')
    return {'file': path.name, 'rows_outer_oof': int(len(p)), 'rows_inner_oof': int(n_inner)}


def export_external(model: str, white: str, gar: pd.DataFrame, role: np.ndarray) -> dict:
    rec = json.loads((config.REPORTS_DIR / 'frozen_models_v2_cache' / f'{model}__major3__{white}.json').read_text(encoding='utf-8'))
    assert rec['classes'] == list(config.MAJOR3_CLASSES) and rec['garment_sample_id'] == gar['sample_id'].tolist() and rec['has_proba']
    P = np.array(rec['garment_proba_by_fold']).mean(axis=0)
    P = P / P.sum(axis=1, keepdims=True)
    g = pd.DataFrame({'sensor': 'spectral', 'sample_id': gar['sample_id'], 'group_id': gar['group_id'], 'outer_fold': np.nan,
                      **dict(zip(fusion.PROB_COLUMNS, P.T)), 'y_true': gar['label_major3'], 'split': fusion.SPLIT_EXTERNAL,
                      'model': model, 'data_role': role,
                      'note': 'GARMENT_ID 그룹. 다섯 Outer Fold 원단 모델의 확률 평균. 라벨 버전 ' + gar['label_version'].iloc[0]})
    g.to_csv(OUT / f'spectral_garments_major3__{model}__{white}.csv', index=False, encoding='utf-8-sig')
    r = pd.DataFrame(rec['reproducibility'])
    Pr = np.array(r['proba_remeasured'].tolist())
    Pr = Pr / Pr.sum(axis=1, keepdims=True)
    rr = pd.DataFrame({'sensor': 'spectral', 'sample_id': r['sample_id'], 'group_id': [s.rsplit('-', 1)[0] for s in r['sample_id']],
                       'outer_fold': np.nan, **dict(zip(fusion.PROB_COLUMNS, Pr.T)), 'y_true': r['y_true'], 'split': fusion.SPLIT_EXTERNAL,
                       'model': model, 'data_role': config.ROLE_REPRODUCIBILITY,
                       'note': '5차 Calibration 재측정. 그 MASTER가 학습에 없던 Outer Fold ' + r['outer_fold'].astype(str) + ' 모델'})
    return {'garments': len(g), 'remeasured': len(rr), '_rr': rr}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--with-inner', action='store_true', help='reports/ensemble_v1/inner_oof/ 의 Inner OOF를 덧붙인다')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(config.SPLITS_DIR / 'folds_v1_master.csv', dtype={'group_id': str}, encoding='utf-8-sig')
    truth = fusion.truth_from_folds(folds)
    gar = external.load_garments()
    proto = tomllib.loads((config.CONFIG_DIR / 'garment_adaptation_protocol_v2.toml').read_text(encoding='utf-8'))
    role = external.assign_roles(gar, proto['primary_split']['adapt'], proto['primary_split']['test'])
    fabric = external.fabric_data('major3', 'per_batch')
    group_of = dict(zip(fabric.sample_id, fabric.groups))
    manifest = {'experiment_id': 'E-027', 'git_commit': git_commit(), 'class_order': list(fusion.CLASS_DISPLAY),
                'folds_sha256': sha256_file(config.SPLITS_DIR / 'folds_v1_master.csv'), 'garment_label_version': gar['label_version'].iloc[0],
                'models': list(MODELS), 'whites': list(WHITES), 'files': {}, 'validation': {}}
    for white in WHITES:
        for model in MODELS:
            info = export_oof(model, white, args.with_inner)
            df = fusion.read_table(OUT / info['file'])
            rep = fusion.require_valid(df, info['file'], truth=truth)
            assert (df.loc[df['split'] == fusion.SPLIT_OUTER, 'sample_id'].map(group_of) == df.loc[df['split'] == fusion.SPLIT_OUTER, 'group_id']).all()
            ext = export_external(model, white, gar, role)
            rr = ext.pop('_rr')
            assert (rr['sample_id'].map(group_of) == rr['group_id']).all()         # 그룹은 접두사가 아니라 데이터셋의 MASTER와 대조한다
            rr.to_csv(OUT / f'spectral_remeasured_major3__{model}__{white}.csv', index=False, encoding='utf-8-sig')
            for name in (f'spectral_garments_major3__{model}__{white}.csv', f'spectral_remeasured_major3__{model}__{white}.csv'):
                fusion.require_valid(fusion.read_table(OUT / name), name, require_fold=False)
            manifest['files'][info['file']] = {**info, **ext, 'sha256': sha256_file(OUT / info['file'])}
            manifest['validation'][info['file']] = rep['summary']
        data = external.fabric_data('major3', white)
        feat = pd.DataFrame(data.X['refl'], columns=[f'{fusion.FEATURE_PREFIX}refl_{w}' for w in config.WAVELENGTHS])
        feat.insert(0, 'group_id', data.groups); feat.insert(0, 'sample_id', data.sample_id); feat.insert(0, 'sensor', 'spectral')
        feat.to_csv(OUT / f'spectral_features__{white}.csv', index=False, encoding='utf-8-sig')
        manifest['files'][f'spectral_features__{white}.csv'] = {'rows': len(feat), 'features': 18, 'sha256': sha256_file(OUT / f'spectral_features__{white}.csv'),
                                                               'definition': '상대 반사율(%) 18채널. per_batch=배치별 White, common=1~4차 평균 White'}
    shutil.copyfile(config.SPLITS_DIR / 'folds_v1_master.csv', OUT / 'common_folds_master.csv')
    shutil.copyfile(config.SPLITS_DIR / 'folds_v1_samples.csv', OUT / 'common_folds_samples.csv')
    manifest['fold_table'] = {'groups': int(len(folds)), 'groups_per_outer_fold': folds['outer_fold'].value_counts().sort_index().to_dict(),
                              'samples_per_outer_fold': folds.groupby('outer_fold')['n_samples'].sum().to_dict(),
                              'classes_per_outer_fold': folds.groupby(['outer_fold', 'label_major3']).size().unstack(fill_value=0).to_dict(orient='index')}
    external.write_json(OUT / 'schema.json', fusion.SCHEMA)
    external.write_json(OUT / 'export_manifest.json', manifest)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'sha256'} for k, v in manifest['files'].items()}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
