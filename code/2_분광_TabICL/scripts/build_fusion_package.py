"""B. 멀티모달 학습·융합용 패키지: ~/silsok-transfer/SILSOK_SPECTRAL_FUSION.zip

담는 것: ID 대응표(COLOR_ID·MASTER_ID·GARMENT_ID), 공통 Outer/Inner Fold, 18채널 분광 값, 모델별 전처리 특징,
        배포 모델 다섯 조합의 Outer OOF(보정 전후)·Inner OOF, 의류·재측정 예측(탐색적), 클래스 매핑, QC·측정 메타데이터,
        결합·융합 예제와 가이드.
규칙:   OOF 파일에는 Fold 모델의 예측만 넣는다. 전체 데이터로 학습한 배포 모델의 예측은 의류(Fold 밖)에만 쓴다.
        Inner OOF[k]는 Outer Fold k의 학습 영역 안에서만 만든 것이다(scripts/build_deploy_artifacts.py의 assert).
        새 모델을 학습하지 않는다. reports/deploy_v1/의 결과를 표로 옮길 뿐이다.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_common as pc                                           # noqa: E402

from silsok import config, external, phase2                           # noqa: E402
from silsok import features as ft                                     # noqa: E402
from silsok.experiment import git_commit                              # noqa: E402
from silsok.source_verify import sha256_file                          # noqa: E402

sys.path.insert(0, str(pc.ROOT / 'deploy'))
from silsok_spectral import predictor as dep_pred                     # noqa: E402

NAME = 'SILSOK_SPECTRAL_FUSION'
SRC = pc.ROOT / 'handoff' / 'fusion'
REP = config.REPORTS_DIR / 'deploy_v1'
W = list(config.WAVELENGTHS)
# 대분류 확률 열 이름은 E-027 스키마(팀 공통 표기 [Cotton, Single Synthetic, Blend])를 그대로 쓴다
PCOL = {'major3': ['p_cotton', 'p_single_synthetic', 'p_blend'], 'minor5': [f'p_{c}' for c in config.MINOR5_CLASSES]}
SPECTRAL = tuple(f'{b}_' for b in ('raw', 'cal', 'refl'))


def csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8-sig')


def spectral_table(ids: pd.DataFrame, src: ft.Source) -> pd.DataFrame:
    out = ids.reset_index(drop=True).copy()
    common = ft.base_signal(src, 'refl_common')
    for name, A in (('raw', src.raw), ('refl', src.refl), ('refl_common', common), ('wmd', src.wmd)):
        for i, w in enumerate(W):
            out[f'{name}_{w}'] = A[:, i]
    return out


def feature_table(ids: pd.DataFrame, src: ft.Source, feature: str) -> pd.DataFrame:
    fb = ft.FeatureBuilder(feature).fit(src)                         # 세 변환 모두 상태가 없다(시료별 연산). fit은 아무 통계도 만들지 않는다
    assert not fb.transformer.stateful
    X = fb.transform(src)
    out = ids.reset_index(drop=True).copy()
    out.insert(0, 'sensor', 'spectral')
    for i, n in enumerate(fb.feature_names()):
        out[f'f_spectral_{n}'] = X[:, i]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-zip', action='store_true')
    args = ap.parse_args()
    cfg = tomllib.loads((config.CONFIG_DIR / 'deploy_v1.toml').read_text(encoding='utf-8'))
    stage = pc.fresh_dir(pc.DIST / NAME)
    shutil.copytree(SRC, stage, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    ctx = {t: phase2.Context(t) for t in cfg['targets']}
    c3 = ctx['major3']
    d, gar, rep = c3.data, c3.gar, c3.rep
    split = phase2.garment_split()
    files = {}

    # ---- ID 대응표
    s = pd.read_parquet(config.DERIVED_DIR / 'v1' / 'samples.parquet').set_index('sample_id').loc[d.sample_id].reset_index()
    fab_ids = pd.DataFrame({'sample_id': d.sample_id, 'group_id': d.groups})
    idmap = s[['sample_id', 'group_id', 'physical_id', 'product_name', 'label_major3', 'label_minor5', 'label_minor5_ko']].copy()
    idmap.columns = ['COLOR_ID(sample_id)', 'MASTER_ID(group_id)', 'HANDWRITTEN_NO(physical_id)', 'product_name', 'label_major3', 'label_minor5', 'label_minor5_ko']
    idmap.insert(0, 'sample_id', d.sample_id); idmap.insert(1, 'group_id', d.groups)
    idmap['outer_fold'] = d.outer_fold
    assert (s['split_group_id'].to_numpy() == d.groups).all()
    csv(idmap, stage / 'ids' / 'fabric_id_map.csv')
    master = pd.read_csv(config.SPLITS_DIR / 'folds_v1_master.csv', dtype={'group_id': str}, encoding='utf-8-sig')
    csv(master[['group_id', 'label_major3', 'label_minor5', 'calibration_batch_no', 'n_samples', 'outer_fold']].rename(columns={'group_id': 'MASTER_ID(group_id)'})
        .assign(group_id=master['group_id']), stage / 'ids' / 'master_id_list.csv')
    role = np.where(np.isin(gar['group_id'], split['adapt']), config.ROLE_GARMENT_ADAPT, config.ROLE_GARMENT_TEST)
    gmap = pd.DataFrame({'sample_id': gar['sample_id'], 'group_id': gar['group_id'], 'GARMENT_ID(group_id)': gar['group_id'], 'piece_id(sample_id)': gar['sample_id'],
                         'meta_piece_no': gar['meta_piece_no'], 'meta_garment_color': gar['meta_garment_color'], 'meta_cut_position': gar['meta_cut_position'],
                         'label_major3': gar['label_major3'], 'label_minor5': gar['label_minor5'], 'label_version': gar['label_version'],
                         'label_status': gar['label_status'], 'label_source': gar['label_source'], 'composition_pct_status': gar['composition_pct_status'],
                         'meta_cotton_pct': gar['meta_cotton_pct'], 'meta_polyester_pct': gar['meta_polyester_pct'], 'meta_nylon_pct': gar['meta_nylon_pct'],
                         'data_role': role, 'calibration_batch_no': gar['calibration_batch_no'].astype(int)})
    csv(gmap, stage / 'ids' / 'garment_id_map.csv')
    gar_ids = gmap[['sample_id', 'group_id']]
    rmap = pd.DataFrame({'sample_id': rep['sample_id'], 'group_id': rep['split_group_id'], 'physical_id': rep['physical_id'],
                         'remeasure_run_id': rep['run_id'], 'label_major3': rep['label_major3'], 'label_minor5': rep['label_minor5'],
                         'original_calibration_batch_no': rep['original_calibration_batch_no'], 'calibration_batch_no': rep['calibration_batch_no'],
                         'outer_fold_of_master': d.outer_fold[c3.rep_row], 'data_role': config.ROLE_REPRODUCIBILITY})
    csv(rmap, stage / 'ids' / 'remeasured_id_map.csv')
    rep_ids = rmap[['sample_id', 'group_id']]

    # ---- 공통 Fold
    (stage / 'folds').mkdir()
    for f in ('folds_v1_master.csv', 'folds_v1_samples.csv', 'folds_v1_manifest.json'):
        shutil.copyfile(config.SPLITS_DIR / f, stage / 'folds' / f.replace('folds_v1', 'common_folds'))
    files['folds_sha256'] = sha256_file(config.SPLITS_DIR / 'folds_v1_master.csv')

    # ---- 18채널 분광 값과 모델별 특징
    csv(spectral_table(fab_ids, c3.src), stage / 'features' / 'spectral_18ch__fabric.csv')
    csv(spectral_table(gar_ids, c3.gar_src), stage / 'features' / 'spectral_18ch__garments.csv')
    csv(spectral_table(rep_ids, c3.rep_src), stage / 'features' / 'spectral_18ch__remeasured.csv')
    fmap = []
    for mid, m in cfg['models'].items():
        tag = phase2.safe(m['feature'])
        for part, ids, src in (('fabric', fab_ids, c3.src), ('garments', gar_ids, c3.gar_src), ('remeasured', rep_ids, c3.rep_src)):
            p = stage / 'features' / f'features__{tag}__{part}.csv'
            if not p.exists():
                csv(feature_table(ids, src, m['feature']), p)
        fmap.append({'model_id': mid, 'backend': m['backend'], 'feature': m['feature'], 'n_features': len(ft.FeatureBuilder(m['feature']).feature_names()),
                     'fabric_file': f'features/features__{tag}__fabric.csv', 'garments_file': f'features/features__{tag}__garments.csv',
                     'remeasured_file': f'features/features__{tag}__remeasured.csv',
                     'stateless': True, 'note': '시료별 연산이라 Fold에 따라 달라지지 않는다. 표준화는 들어 있지 않다(융합 쪽에서 Outer 학습 행으로 적합)'})
    csv(pd.DataFrame(fmap), stage / 'features' / 'model_feature_map.csv')

    # ---- OOF
    summary = []
    for mid, m in cfg['models'].items():
        for t, c in ctx.items():
            cv = np.load(REP / 'cache' / f'{mid}__{t}__cv.npz')
            cal = np.load(REP / 'cache' / f'{mid}__{t}__calibrated.npz')['P_outer_calibrated_strict']
            base = pd.DataFrame({'sensor': 'spectral', 'model': mid, 'sample_id': c.data.sample_id, 'group_id': c.data.groups,
                                 'outer_fold': c.data.outer_fold, 'y_true': c.data.y_label, 'split': 'outer_oof'})
            P = cv['P_outer'] / cv['P_outer'].sum(axis=1, keepdims=True)
            out = base.copy()
            for j, col in enumerate(PCOL[t]):
                out[col] = P[:, j]
            for j, col in enumerate(PCOL[t]):
                out['pcal_' + col[2:]] = cal[:, j]
            out['y_pred'] = np.array(c.classes)[P.argmax(axis=1)]
            csv(out, stage / 'oof' / f'outer_oof__{mid}__{t}.csv')
            rows = []
            for k, (train, test) in c.outer.items():
                Pk = cv['P_inner'][k]
                assert np.isnan(Pk[test]).all() and np.isfinite(Pk[train]).all()
                r = pd.DataFrame({'sensor': 'spectral', 'model': mid, 'sample_id': c.data.sample_id[train], 'group_id': c.data.groups[train],
                                  'for_outer_fold': k, 'inner_fold': cv['inner_fold'][k][train], 'outer_fold': c.data.outer_fold[train],
                                  'y_true': c.data.y_label[train], 'split': 'inner_oof'})
                Pn = Pk[train] / Pk[train].sum(axis=1, keepdims=True)
                for j, col in enumerate(PCOL[t]):
                    r[col] = Pn[:, j]
                assert (r['outer_fold'] != k).all()
                rows.append(r)
            inner = pd.concat(rows, ignore_index=True)
            csv(inner, stage / 'oof' / f'inner_oof__{mid}__{t}.csv')
            # 재측정(탐색적): 그 MASTER가 학습에 없던 Outer Fold 모델
            Pr = cv['P_rep'] / cv['P_rep'].sum(axis=1, keepdims=True)
            rr = pd.DataFrame({'sensor': 'spectral', 'model': mid, 'sample_id': rep['sample_id'].to_numpy(), 'group_id': rep['split_group_id'].to_numpy(),
                               'fold_model': c.data.outer_fold[c.rep_row], 'y_true': rep[f'label_{t}'].to_numpy(), 'split': 'external',
                               'data_role': config.ROLE_REPRODUCIBILITY})
            for j, col in enumerate(PCOL[t]):
                rr[col] = Pr[:, j]
            csv(rr, stage / 'external' / f'remeasured__{mid}__{t}.csv')
            summary.append({'model_id': mid, 'target': t, 'outer_rows': len(out), 'inner_rows': len(inner)})
    # 계층 분류(E-031 Soft Routing)의 Outer OOF: 배포 모델이 아니다. 참고용
    c5 = ctx['minor5']
    H = np.full((len(c5.y), c5.n_cls), np.nan)
    for k in range(config.N_OUTER_FOLDS):
        z = np.load(config.REPORTS_DIR / 'phase2' / 'p1_1' / 'cache' / f'tabicl___refl_batch__identity___minor5___k{k}.npz')
        H[z['test_rows']] = z['soft__P_clean']
    assert np.isfinite(H).all()
    h = pd.DataFrame({'sensor': 'spectral', 'model': 'tabicl_batch_white_hier_soft(E-031, 배포 안 함)', 'sample_id': c5.data.sample_id, 'group_id': c5.data.groups,
                      'outer_fold': c5.data.outer_fold, 'y_true': c5.data.y_label, 'split': 'outer_oof'})
    H = H / H.sum(axis=1, keepdims=True)
    for j, col in enumerate(PCOL['minor5']):
        h[col] = H[:, j]
    csv(h, stage / 'oof' / 'reference_only' / 'outer_oof__tabicl_batch_white_hier_soft__minor5.csv')

    # ---- 의류 예측(탐색적): 전체 데이터 배포 모델. Fold 밖의 대상이라 OOF가 아니라 external이다
    cal_json = json.loads((REP / 'calibration.json').read_text(encoding='utf-8'))
    for t, c in ctx.items():
        rows = []
        for mid in cfg['models']:
            for scope in cfg['train_scopes']:
                f = np.load(REP / 'cache' / f'{mid}__{scope}__{t}__full.npz', allow_pickle=True)
                Pu = f['P_gar'] / f['P_gar'].sum(axis=1, keepdims=True)
                Pc = dep_pred.apply_temperature(Pu, cal_json[f'{mid}/{t}']['temperature_deployed'])
                r = pd.DataFrame({'sensor': 'spectral', 'model': mid, 'train_scope': scope, 'sample_id': gar['sample_id'].to_numpy(),
                                  'group_id': gar['group_id'].to_numpy(), 'y_true': gar[f'label_{t}'].to_numpy(), 'split': 'external', 'data_role': role,
                                  'in_training_data': (scope == 'fabric_garment6') & (role == config.ROLE_GARMENT_ADAPT)})
                for j, col in enumerate(PCOL[t]):
                    r[col] = Pu[:, j]
                for j, col in enumerate(PCOL[t]):
                    r['pcal_' + col[2:]] = Pc[:, j]
                rows.append(r)
        csv(pd.concat(rows, ignore_index=True), stage / 'external' / f'garment_piece_predictions__{t}.csv')
    shutil.copyfile(REP / 'DEPLOY_GARMENT_PREDICTIONS.csv', stage / 'external' / 'garment_level_predictions.csv')
    for f in ('DEPLOY_CV_METRICS.csv', 'DEPLOY_CV_CONFUSION.csv'):
        shutil.copyfile(REP / f, stage / 'oof' / f)

    # ---- 클래스 매핑
    reg = json.loads((REP / 'package_artifacts' / 'models' / 'registry.json').read_text(encoding='utf-8'))
    external.write_json(stage / 'class_mapping.json', {
        'major3': {'classes': list(config.MAJOR3_CLASSES), 'label_index': {c: i for i, c in enumerate(config.MAJOR3_CLASSES)},
                   'probability_columns': PCOL['major3'], 'calibrated_columns': ['pcal_' + c[2:] for c in PCOL['major3']],
                   'display': reg['targets']['major3']['display'], 'display_ko': reg['targets']['major3']['display_ko'],
                   'aliases': {'cotton': 'natural', 'single_synthetic': 'synthetic'}},
        'minor5': {'classes': list(config.MINOR5_CLASSES), 'label_index': {c: i for i, c in enumerate(config.MINOR5_CLASSES)},
                   'probability_columns': PCOL['minor5'], 'calibrated_columns': ['pcal_' + c[2:] for c in PCOL['minor5']],
                   'display': reg['targets']['minor5']['display'], 'display_ko': reg['targets']['minor5']['display_ko']},
        'major3_of_minor5': dict(config.MAJOR3_FROM_MINOR5),
        'rule': '확률 열의 순서는 classes의 순서와 같다. 다른 센서도 같은 열 이름으로 내보내고, 이름으로 열을 골라 쓴다(위치로 고르지 않는다)'})

    # ---- QC·측정 메타데이터
    meta_cols = [c for c in s.columns if not c.startswith(SPECTRAL)]
    csv(s[meta_cols], stage / 'metadata' / 'fabric_measurement_metadata.csv')
    q = pd.read_parquet(config.DERIVED_DIR / 'v1' / 'qc.parquet').set_index('sample_id').loc[d.sample_id].reset_index()
    csv(q, stage / 'metadata' / 'fabric_qc.csv')
    g2 = pd.read_parquet(config.DERIVED_DIR / 'v2' / 'samples.parquet')
    csv(g2[[c for c in g2.columns if not c.startswith(SPECTRAL) and not c.startswith('label') and c not in ('meta_cotton_pct', 'meta_polyester_pct', 'meta_nylon_pct')]],
        stage / 'metadata' / 'garment_measurement_metadata.csv')
    csv(pd.read_parquet(config.DERIVED_DIR / 'v2' / 'qc.parquet'), stage / 'metadata' / 'garment_qc.csv')
    csv(rep[[c for c in rep.columns if not c.startswith(SPECTRAL)]], stage / 'metadata' / 'remeasured_measurement_metadata.csv')
    shutil.copyfile(REP / 'calibration_batches.csv', stage / 'metadata' / 'calibration_batches.csv')
    shutil.copyfile(REP / 'common_white_reference.csv', stage / 'metadata' / 'common_white_reference.csv')
    shutil.copyfile(config.REPORTS_DIR / 'fusion_v1' / 'schema.json', stage / 'schema_E027.json')

    hits = pc.scan_secrets(stage, absolute_path_check=True)
    if hits:
        raise SystemExit(f'민감정보·절대 경로 검사에 걸림: {hits[:5]}')
    man = pc.write_manifest(stage, NAME, {'git_commit': git_commit(), 'folds_sha256': files['folds_sha256'], 'experiment_id': 'E-039',
                                          'garment_label_version': external.DEFAULT_GARMENT_LABEL_VERSION, 'oof_summary': summary})
    print(f'조립: {stage}  파일 {man["n_files"]}개, {man["total_bytes"] / 1e6:.1f} MB')
    if not args.no_zip:
        z = pc.make_zip(stage, NAME)
        external.write_json(REP / 'fusion_zip.json', z)
        print(json.dumps(z, ensure_ascii=False))


if __name__ == '__main__':
    main()
