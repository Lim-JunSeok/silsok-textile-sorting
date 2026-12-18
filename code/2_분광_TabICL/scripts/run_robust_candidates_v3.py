"""E-015 보조: 견고 후보 파이프라인(configs/robust_pipeline_candidates.toml, E-022에서 고정)을 평가용 의류 8벌에 한 번만 적용한다.
프로토콜 v3의 [e015.robust_candidates]. 방식 A(원단만)·B(원단 + 추가 학습용 6벌). 후보·설정을 다시 고르지 않는다.
기존 원단 성능은 Outer 5-Fold에서 학습 쪽에만 30조각을 더해 같은 평가 Fold로 잰다.
산출물: reports/garment_adaptation_v3/robust_candidates/
"""
from __future__ import annotations

import argparse
import importlib.util
import tomllib

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from silsok import config, external, features as ft, robust_pipeline as rp
from silsok.experiment import Data, outer_splits
from silsok.source_verify import sha256_file

PROTOCOL = config.CONFIG_DIR / 'garment_adaptation_protocol_v3.toml'
OUT = config.REPORTS_DIR / 'garment_adaptation_v3' / 'robust_candidates'


def _e016():
    spec = importlib.util.spec_from_file_location('e016', config.PROJECT_ROOT / 'scripts' / 'run_adaptation_all_models.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    proto = tomllib.loads(PROTOCOL.read_text(encoding='utf-8'))
    OUT.mkdir(parents=True, exist_ok=True)
    scores = _e016().garment_scores
    gar = external.load_garments(proto['garment_label_version'])
    external.require_confirmed(gar, 'E-015 robust candidates')
    role = external.assign_roles(gar, proto['primary_split']['adapt'], proto['primary_split']['test'])
    a, t = (role == config.ROLE_GARMENT_ADAPT).to_numpy() if hasattr(role, 'to_numpy') else role == config.ROLE_GARMENT_ADAPT, None
    a = np.asarray(role == config.ROLE_GARMENT_ADAPT)
    t = np.asarray(role == config.ROLE_GARMENT_TEST)
    assert a.sum() == 30 and t.sum() == 40 and not (a & t).any()
    gid = gar['group_id'].to_numpy()
    src_g = ft.source_from_frame(gar)
    rows, preds, ret = [], [], []
    for cand in rp.load_candidates():
        for target in ('major3', 'minor5'):
            data = Data(target)
            cls, n = list(data.classes), len(data.classes)
            src_f = ft.source_from_data(data)
            yg = np.array([cls.index(v) for v in gar[f'label_{target}']])
            idx_a, idx_t = np.flatnonzero(a), np.flatnonzero(t)
            fits = {'A_fabric_only': (src_f, data.y),
                    'B_fabric_plus_adapt': (ft.concat_sources(src_f, src_g.take(idx_a)), np.concatenate([data.y, yg[idx_a]]))}
            base = {'candidate': cand['name'], 'feature': cand['feature'], 'model': cand['model'], 'target': target}
            for arm, (src, y) in fits.items():
                p = rp.RobustPipeline(cand, args.device).fit(src, y).predict_proba(src_g.take(idx_t), n)
                s = scores(yg[idx_t], p, gid[idx_t], cls)
                gp, gt = s.pop('_garment_pred'), s.pop('_garment_true')
                rows.append({**base, 'arm': arm, **s})
                preds += [{**base, 'arm': arm, 'group_id': g, 'label': gt[g], 'pred': gp[g], 'correct': gp[g] == gt[g]} for g in gp]
            pred = {arm: np.full(len(data.y), -1) for arm in fits}
            for k, train, test in outer_splits(data.groups, data.folds):
                for arm in fits:
                    src = src_f.take(train) if arm == 'A_fabric_only' else ft.concat_sources(src_f.take(train), src_g.take(idx_a))
                    y = data.y[train] if arm == 'A_fabric_only' else np.concatenate([data.y[train], yg[idx_a]])
                    pred[arm][test] = rp.RobustPipeline(cand, args.device).fit(src, y).predict_proba(src_f.take(test), n).argmax(axis=1)
            for arm, pr in pred.items():
                assert pr.min() >= 0
                ret.append({**base, 'arm': arm, 'fabric_macro_f1': float(f1_score(data.y, pr, labels=list(range(n)), average='macro', zero_division=0)),
                            'fabric_accuracy': float((pr == data.y).mean())})
            print(f"[완료] {cand['name']} {target}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'results.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(preds).to_csv(OUT / 'garment_predictions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(ret).to_csv(OUT / 'fabric_retention.csv', index=False, encoding='utf-8-sig')
    external.write_json(OUT / 'summary.json', {
        'experiment_id': 'E-015 (robust candidates)', 'protocol_sha256': sha256_file(PROTOCOL),
        'candidates_sha256': sha256_file(rp.CANDIDATES_FILE), 'primary_split': proto['primary_split'],
        'note': '후보는 평가용 8벌을 보기 전에 고정됐다(커밋). 이 평가는 한 번만 했고 결과로 후보를 바꾸지 않는다. 평가용 8벌은 독립 최종 테스트가 아니다.'})
    print(pd.DataFrame(rows)[['candidate', 'target', 'arm', 'garments_correct', 'pieces_correct']].to_string(index=False))
    print(pd.DataFrame(ret).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
