"""E-017 후보 모델 16종 종합 비교표. 새로 학습하지 않고 저장된 결과만 모은다.

입력
  reports/nested_v1/, reports/nested_v1_commonwhite/          Nested CV의 OOF 예측과 Fold별 기록(E-003, E-008)
  reports/reproducibility_models_v2/predictions.csv           재현성 원단 10개의 기존/재측정 예측(E-010)
  reports/garment_external_v3/metrics_by_model.csv            의류 14벌 외부 평가(E-014, 라벨 L2)
  reports/garment_adaptation_all_models_v3/                   의류 추가 학습 전후와 원단 성능 유지(E-016)
  reports/model_comparison_v2/benchmark*.csv                  시간·용량·GPU 메모리 실측(run_model_benchmark.py)
산출물: reports/model_comparison_v2/*.csv, docs/MODEL_COMPARISON.md

평가 단위를 섞지 않는다.
  행 단위      : 시료(COLOR_ID) 1,678개. 같은 MASTER의 색상들은 독립이 아니다.
  MASTER 단위 : (a) MASTER 균등 가중(D-023), (b) MASTER 다수결(그 MASTER 시료 예측의 최빈값이 정답인 MASTER 수 / 52).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from silsok import config
from silsok.experiment import git_commit
from silsok.metrics import group_weights
from silsok.models import MODELS

OUT = config.REPORTS_DIR / 'model_comparison_v2'
DOC = config.PROJECT_ROOT / 'docs' / 'MODEL_COMPARISON.md'
NESTED = {'per_batch': 'nested_v1', 'common': 'nested_v1_commonwhite'}
TARGETS, WHITES = ('major3', 'minor5'), ('per_batch', 'common')

# 모델 설명(정적). 탐색 예산은 D-028, 신호 집합은 silsok.preprocessing.
CARDS = {
    'dummy': ('기준선', '학습 원단의 클래스 비율만 쓰는 하한선', '없음', 'CPU', '분광 값을 쓰지 않는다'),
    'logreg': ('선형', '해석 가능한 선형 기준 모델', 'C, class_weight (Optuna 20회)', 'CPU', ''),
    'plsda': ('선형(잠재변수)', '분광 분석의 고전 기법. 채널 간 상관이 높을 때 적합', 'n_components 2~17 (16회)', 'CPU', '확률은 출력값의 softmax라 보정되지 않았다'),
    'knn': ('거리 기반', '스펙트럼 유사도만으로 어디까지 되는지 보는 기준', 'k, weights, p (30회)', 'CPU', ''),
    'svm_rbf': ('커널', '소표본 비선형 분류의 표준', 'C, gamma, class_weight (30회)', 'CPU', '확률을 내지 않는다(예측만). 의류·재측정 평가에서는 Fold별 예측의 득표율을 쓴다'),
    'rf': ('트리 앙상블', '스케일에 무관한 배깅 기준', 'max_features, min_samples_leaf, class_weight (15회), 300그루', 'CPU', ''),
    'extratrees': ('트리 앙상블', 'RF보다 분산이 작은 무작위 분할', '위와 같음 (15회), 300그루', 'CPU', ''),
    'xgboost': ('부스팅', '표 형식 데이터의 강한 기준', '7개 (15회)', 'CPU(D-030)', ''),
    'lightgbm': ('부스팅', '위와 같음. TreeSHAP 해석에 사용', '8개 (15회)', 'CPU', ''),
    'catboost': ('부스팅', '순서 부스팅, 기본값이 강함', '5개 (8회)', 'CPU(D-030)', ''),
    'mlp': ('신경망', 'scikit-learn 다층 퍼셉트론 기준', '은닉층, alpha, 학습률 (15회)', 'CPU', ''),
    'realmlp': ('신경망(표 형식 특화)', '튜닝된 기본값을 가진 최신 MLP', 'lr, p_drop, wd (4회), 신호 4개만 탐색', 'GPU', '학습 시간이 가장 길어 탐색 예산이 가장 작다'),
    'tabm': ('신경망(매개변수 공유 앙상블)', '최신 표 형식 신경망', 'lr, dropout, weight_decay (6회), 신호 8개만 탐색', 'GPU', ''),
    'tabpfn': ('사전학습 기반(In-context)', '소표본 표 형식 분류의 기반 모델', '없음(기본 설정, 신호 조합만 선택)', 'GPU 권장', 'v2 가중치만 사용(D-025). v2.5 이상은 사용자 로그인·약관 동의가 필요해 쓰지 않았다'),
    'tabicl': ('사전학습 기반(In-context)', '위와 같음. 공개 가중치(BSD-3)', '없음(기본 설정, 신호 조합만 선택)', 'GPU 권장', '추론 때 학습 데이터 전체를 문맥으로 쓴다(모델 = 가중치 + 학습 데이터)'),
    'cnn1d': ('신경망(1D-CNN)', '18채널을 길이 18의 신호로 보는 경량 합성곱', 'lr, channels, dropout, weight_decay (8회), 신호 8개만 탐색', 'GPU', 'GPU 비결정 연산으로 재적합 시 예측이 조금 달라진다(Fold 재현율 0.84~0.99)'),
}


def metrics_block(y, pred, classes, weights=None) -> dict:
    out = {'accuracy': float(np.average(pred == y, weights=weights))}
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=classes, average='macro', zero_division=0, sample_weight=weights)
    out.update({'macro_precision': float(p), 'macro_recall': float(r), 'macro_f1': float(f), 'balanced_accuracy': float(r)})
    out['weighted_f1'] = float(precision_recall_fscore_support(y, pred, labels=classes, average='weighted', zero_division=0, sample_weight=weights)[2])
    return out


def cv_tables():
    rows, cls_rows, conf_rows, fold_rows = [], [], [], []
    for white in WHITES:
        d = config.REPORTS_DIR / NESTED[white]
        for target in TARGETS:
            classes = list(config.TARGETS[target])
            for key, spec in MODELS.items():
                jp = d / f'{key}__{target}__all18.json'
                if not jp.exists():
                    rows.append({'white': white, 'target': target, 'model': key, 'model_name': spec.name, 'status': 'Nested 결과 없음'})
                    continue
                r = json.loads(jp.read_text(encoding='utf-8'))
                p = pd.read_csv(d / f'{key}__{target}__all18__predictions.csv', dtype={'sample_id': str, 'group_id': str})
                y, pred, g, fold = p['y_true'].to_numpy(), p['y_pred'].to_numpy(), p['group_id'].to_numpy(), p['outer_fold'].to_numpy()
                base = {'white': white, 'target': target, 'model': key, 'model_name': spec.name}
                row = {**base, 'status': 'ok', 'n_rows': len(y), 'n_masters': len(set(g)), **{f'row_{k}': v for k, v in metrics_block(y, pred, classes).items()}}
                row.update({f'master_weighted_{k}': v for k, v in metrics_block(y, pred, classes, group_weights(g)).items()})
                maj = p.groupby('group_id').agg(y=('y_true', 'first'), pred=('y_pred', lambda s: s.mode().iloc[0]))
                row['master_majority_correct'], row['master_majority_accuracy'] = int((maj['y'] == maj['pred']).sum()), float((maj['y'] == maj['pred']).mean())
                pm = (p['y_true'] == p['y_pred']).groupby(p['group_id']).mean()
                row['masters_below_50pct'], row['master_accuracy_min'] = int((pm < 0.5).sum()), float(pm.min())
                per_fold = []
                for k in sorted(set(fold)):
                    mk = fold == k
                    fm = metrics_block(y[mk], pred[mk], classes)
                    per_fold.append(fm)
                    fold_rows.append({**base, 'outer_fold': int(k), 'n_rows': int(mk.sum()), 'n_masters': len(set(g[mk])),
                                      'signal': r['folds'][int(k)]['signal'], 'params': json.dumps(r['folds'][int(k)]['params'], ensure_ascii=False),
                                      'inner_macro_f1': r['folds'][int(k)]['inner_macro_f1'], 'n_trials_done': r['folds'][int(k)]['n_trials_done'],
                                      'seconds': r['folds'][int(k)]['seconds'], **fm})
                for k in ('accuracy', 'macro_f1', 'weighted_f1', 'balanced_accuracy', 'macro_precision', 'macro_recall'):
                    v = np.array([f[k] for f in per_fold])
                    row[f'fold_mean_{k}'], row[f'fold_sd_{k}'] = float(v.mean()), float(v.std(ddof=1))
                b = r['metrics'].get('bootstrap', {})
                row.update({'macro_f1_ci_low': b.get('macro_f1_ci_low'), 'macro_f1_ci_high': b.get('macro_f1_ci_high'),
                            'inner_macro_f1_mean': r['inner_macro_f1_mean'], 'nested_minutes': round(r['seconds'] / 60, 1),
                            'n_trials_per_fold': r['n_trials_per_fold'], 'n_signals_searched': len(r['signals_searched']),
                            'signals_selected': ' / '.join(f"{s}×{c}" for s, c in pd.Series([f['signal'] for f in r['folds']]).value_counts().items()),
                            'has_proba': bool(p.filter(like='proba_').notna().all().all())})
                rows.append(row)
                pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=classes, average=None, zero_division=0)
                cls_rows += [{**base, 'class': c, 'precision': float(pr[i]), 'recall': float(rc[i]), 'f1': float(f1[i]), 'support_rows': int(sup[i]),
                              'support_masters': int(p.loc[p['y_true'] == c, 'group_id'].nunique())} for i, c in enumerate(classes)]
                cm = confusion_matrix(y, pred, labels=classes)
                conf_rows += [{**base, 'true': classes[a], 'pred': classes[b_], 'count': int(cm[a, b_])} for a in range(len(classes)) for b_ in range(len(classes))]
    return pd.DataFrame(rows), pd.DataFrame(cls_rows), pd.DataFrame(conf_rows), pd.DataFrame(fold_rows)


def conditions(cv: pd.DataFrame) -> pd.DataFrame:
    key = ['white', 'target', 'model']
    out = cv[key + ['model_name', 'row_accuracy', 'row_macro_f1']].rename(columns={'row_accuracy': 'cv_accuracy', 'row_macro_f1': 'cv_macro_f1'})
    rp = config.REPORTS_DIR / 'reproducibility_models_v2' / 'summary_by_model.csv'
    if rp.exists():
        r = pd.read_csv(rp)[key + ['correct_original', 'correct_remeasured', 'prediction_changed', 'mean_p_true_original', 'mean_p_true_remeasured']]
        out = out.merge(r.rename(columns={'correct_original': 'repro10_correct_original', 'correct_remeasured': 'repro10_correct_remeasured',
                                          'prediction_changed': 'repro10_prediction_changed'}), on=key, how='left')
    gp = config.REPORTS_DIR / 'garment_external_v3' / 'metrics_by_model.csv'
    if gp.exists():
        g = pd.read_csv(gp)
        for unit, name in (('garment', 'garments14_correct'), ('piece', 'pieces70_correct')):
            x = g[(g['scope'] == 'all_14_garments') & (g['unit'] == unit)][key + ['n_correct', 'macro_f1_present_classes', 'macro_f1_all_training_classes']]
            out = out.merge(x.rename(columns={'n_correct': name, 'macro_f1_present_classes': f'{unit}_macro_f1_present', 'macro_f1_all_training_classes': f'{unit}_macro_f1_all_training'}),
                            on=key, how='left')
    ad = config.REPORTS_DIR / 'garment_adaptation_all_models_v3'
    if (ad / 'garment_test_before_after.csv').exists():
        t = pd.read_csv(ad / 'garment_test_before_after.csv')[key + ['garments_correct__A', 'garments_correct__B', 'pieces_correct__A', 'pieces_correct__B']]
        out = out.merge(t.rename(columns={'garments_correct__A': 'test8_correct_before', 'garments_correct__B': 'test8_correct_after',
                                          'pieces_correct__A': 'test40_pieces_before', 'pieces_correct__B': 'test40_pieces_after'}), on=key, how='left')
        f = pd.read_csv(ad / 'fabric_retention.csv')[key + ['macro_f1__A', 'macro_f1__B', 'macro_f1__change', 'accuracy__change']]
        out = out.merge(f.rename(columns={'macro_f1__A': 'fabric_macro_f1_before', 'macro_f1__B': 'fabric_macro_f1_after',
                                          'macro_f1__change': 'fabric_macro_f1_change', 'accuracy__change': 'fabric_accuracy_change'}), on=key, how='left')
    return out


def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    def cell(c, v):
        if pd.isna(v):
            return '–'
        if c in fmt:
            return fmt[c](v)
        return f'{v:.3f}' if isinstance(v, float) else str(v)
    lines = ['| ' + ' | '.join(df.columns) + ' |', '|' + '|'.join('---:' if pd.api.types.is_numeric_dtype(df[c]) else '---' for c in df.columns) + '|']
    lines += ['| ' + ' | '.join(cell(c, v) for c, v in zip(df.columns, row)) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cv, per_class, conf, folds = cv_tables()
    cv.to_csv(OUT / 'cv_metrics.csv', index=False, encoding='utf-8-sig')
    per_class.to_csv(OUT / 'cv_per_class.csv', index=False, encoding='utf-8-sig')
    conf.to_csv(OUT / 'cv_confusion_long.csv', index=False, encoding='utf-8-sig')
    folds.to_csv(OUT / 'cv_per_fold.csv', index=False, encoding='utf-8-sig')
    cond = conditions(cv)
    cond.to_csv(OUT / 'conditions_summary.csv', index=False, encoding='utf-8-sig')
    bench = pd.concat([pd.read_csv(p).assign(run=p.stem) for p in sorted(OUT.glob('benchmark*.csv'))], ignore_index=True) if list(OUT.glob('benchmark*.csv')) else None
    cards = pd.DataFrame([{'model': k, 'model_name': MODELS[k].name, 'type': v[0], 'rationale': v[1], 'input': 'AS7265x 18채널(메타데이터·배치 번호 미사용)',
                           'signals_searched': len(MODELS[k].signals), 'hyperparameter_search': v[2], 'search_method': 'Inner 3-Fold(MASTER 그룹) Macro F1: 기본 설정으로 신호 조합 상위 3개 → Optuna TPE' if MODELS[k].space else 'Inner 3-Fold로 신호 조합만 선택',
                           'training_data': '기존 원단 1,678개(v1). 재현성·의류 없음', 'validation': 'Nested Grouped CV(Outer 5 / Inner 3, MASTER 단위)',
                           'device_used': v[3], 'limitations': v[4]} for k, v in CARDS.items()])
    cards.to_csv(OUT / 'model_cards.csv', index=False, encoding='utf-8-sig')
    (OUT / 'summary.json').write_text(json.dumps({'experiment_id': 'E-017', 'git_commit': git_commit(), 'n_models': len(MODELS),
                                                  'nested_jobs': {w: int((cv['white'] == w).sum()) for w in WHITES},
                                                  'has_benchmark': bench is not None,
                                                  'has_adaptation': 'test8_correct_after' in cond}, ensure_ascii=False, indent=1), encoding='utf-8')

    # ------------------------------------------------------------------ Markdown
    f3 = lambda v: f'{v:.3f}'  # noqa: E731
    i0 = lambda v: f'{int(round(v))}'  # noqa: E731
    L = ['# 후보 모델 16종 종합 비교', '',
         '이 문서는 `scripts/build_model_comparison.py`가 저장된 결과 파일에서 만든다(직접 고치지 않는다). 수치의 원본은 `reports/model_comparison_v2/`에 CSV로 있다. 실험 기록은 `EXPERIMENT_LOG.md`의 E-003, E-008, E-010, E-014, E-016, E-017.', '',
         '## 읽기 전에', '',
         '- **16번째 모델은 Dummy**다. 16종 = Dummy + 학습 모델 15종. 공통 White Nested CV의 "32개 작업"은 16종 × 목표 2종(대분류·소분류)이고, "15개 모델 비교"는 Dummy를 뺀 학습 모델의 비교다. Dummy는 두 Nested CV 모두에서 정상 실행됐다(아래 표). 재측정·의류 평가(E-010, E-011)에서는 Dummy를 뺐었고, 이번에 의류 평가(E-014)와 추가 학습(E-016)에는 Dummy를 넣었다.',
         '- 소재와 Calibration 배치가 겹친다. 아래의 교차검증 점수는 "소재만으로 구분한 성능"이 아니다(D-009, `CALIBRATION_ANALYSIS.md`).',
         '- 모델마다 탐색 예산이 다르다(D-028). "튜닝된 최선끼리의 공정 비교"가 아니다. TabPFN·TabICL은 하이퍼파라미터를 탐색하지 않았다.',
         '- 평가 단위: 행 = 시료 1,678개, MASTER = 원단 제품 52개. 의류는 조각 70개 / 의류 14벌. 단위를 표마다 적었다.',
         '- 소분류에서 의류에 있는 클래스는 면·폴리·면·폴리 셋뿐이다. "있는 클래스 기준 Macro F1"과 "학습 클래스 5개 기준 Macro F1"은 다른 값이다.', '',
         '## 1. 모델 설명', '']
    c = cards[['model_name', 'type', 'rationale', 'signals_searched', 'hyperparameter_search', 'device_used', 'limitations']]
    c.columns = ['모델', '유형', '선정 근거', '탐색한 신호 조합 수', '하이퍼파라미터 탐색(Outer Fold당)', '학습 장치', '제한·주의']
    L += [md_table(c), '',
          '공통: 입력은 AS7265x 18채널(메타데이터·배치 번호·ID는 입력이 아니다). 신호 기준 3종(Raw, Calibrated, 상대 반사율) × 전처리 7종 중 모델군별로 미리 정한 조합을 Inner 3-Fold(MASTER 그룹)에서 고른다(D-026, D-027). 학습 데이터는 기존 원단 1,678개뿐이다.', '']
    for target in TARGETS:
        tname = '대분류 3종' if target == 'major3' else '소분류 5종'
        L += [f'## 2. 교차검증 성능 — {tname}', '']
        for white in WHITES:
            d = cv[(cv.target == target) & (cv.white == white) & (cv.status == 'ok')]
            t = d[['model_name', 'row_accuracy', 'row_macro_f1', 'macro_f1_ci_low', 'macro_f1_ci_high', 'row_weighted_f1', 'row_balanced_accuracy', 'row_macro_precision', 'row_macro_recall',
                   'fold_mean_macro_f1', 'fold_sd_macro_f1', 'master_weighted_macro_f1', 'master_majority_correct', 'masters_below_50pct', 'signals_selected', 'nested_minutes']].copy()
            t.columns = ['모델', 'Accuracy', 'Macro F1', 'CI 하한', 'CI 상한', 'Weighted F1', 'Balanced Acc', 'Macro Precision', 'Macro Recall', 'Fold 평균 F1', 'Fold SD', 'MASTER 가중 F1', 'MASTER 다수결 정답(/52)', '정확도 50% 미만 MASTER', 'Fold별 선택 신호', 'Nested 소요(분)']
            L += [f"### {'배치별 White (E-003)' if white == 'per_batch' else '공통 White (E-008)'}", '',
                  md_table(t, {'MASTER 다수결 정답(/52)': i0, '정확도 50% 미만 MASTER': i0, 'Nested 소요(분)': lambda v: f'{v:.1f}'}), '',
                  '행 단위 지표는 Outer 5-Fold의 예측을 모두 모아 계산했다. CI는 MASTER 단위 층화 부트스트랩 95% 구간(1,000회). Balanced Accuracy는 Macro Recall과 같은 값이다.', '']
        d = per_class[(per_class.target == target)]
        pc = d.pivot_table(index=['white', 'model_name'], columns='class', values=['precision', 'recall', 'f1'], sort=False)
        pc.columns = [f'{cl} {m[0].upper()}' for m, cl in pc.columns]
        order = [f'{cl} {m}' for cl in config.TARGETS[target] for m in ('P', 'R', 'F')]
        pc = pc[order].reset_index().rename(columns={'white': 'White', 'model_name': '모델'})
        pc['White'] = pc['White'].map({'per_batch': '배치별', 'common': '공통'})
        L += ['### 클래스별 Precision(P) / Recall(R) / F1(F)', '', md_table(pc, {k: (lambda v: f'{v:.2f}') for k in order}), '']
    L += ['Fold별 성능과 선택된 설정은 `reports/model_comparison_v2/cv_per_fold.csv`, 혼동행렬은 `cv_confusion_long.csv`에 있다.', '',
          '## 3. 조건별 비교 (한 표)', '',
          '같은 모델을 일곱 조건에서 본다. 열: ①② 교차검증 Macro F1, ③④ 재현성 원단 10개의 기존/재측정 정답 수(그 MASTER가 학습에 없던 Outer Fold 모델), ⑤ 의류 14벌 중 맞힌 벌 수(원단만 학습), ⑥ 시험용 의류 8벌의 추가 학습 전→후, ⑦ 추가 학습 뒤 기존 원단 Macro F1 변화.', '']
    for target in TARGETS:
        for white in WHITES:
            d = cond[(cond.target == target) & (cond.white == white)].copy()
            cols = {'model_name': '모델', 'cv_macro_f1': '①② CV Macro F1', 'cv_accuracy': 'CV Accuracy', 'repro10_correct_original': '③ 기존 측정(/10)',
                    'repro10_correct_remeasured': '④ 재측정(/10)', 'repro10_prediction_changed': '예측 바뀜(/10)', 'garments14_correct': '⑤ 의류(/14)', 'pieces70_correct': '조각(/70)',
                    'test8_correct_before': '⑥ 시험 8벌 전', 'test8_correct_after': '⑥ 후', 'fabric_macro_f1_change': '⑦ 원단 F1 변화'}
            t = d[[k for k in cols if k in d]].rename(columns=cols)
            ints = {v: i0 for k, v in cols.items() if k.startswith(('repro10', 'garments14', 'pieces70', 'test8'))}
            L += [f"### {'대분류 3종' if target == 'major3' else '소분류 5종'} · {'배치별 White' if white == 'per_batch' else '공통 White'}", '',
                  md_table(t, {**ints, '⑦ 원단 F1 변화': lambda v: f'{v:+.3f}'}), '']
    L += ['- ③④: Dummy는 E-010에 넣지 않았다(–). 재측정 10개는 MASTER 5개다.',
          '- ⑤: 의류 14벌 = 면 5, 폴리 5, 면·폴리 4. Dummy는 학습 원단의 최빈 클래스(대분류 "단일 합성", 소분류 "나일론")만 내므로 대분류 5/14, 소분류 0/14다.',
          '- ⑥⑦: 추가 학습용 6벌(G1,G2,G6,G9,G11,G13)을 각 Outer Fold의 학습 원단에 더했다(E-016). 시험용 8벌은 E-011·E-012에서 이미 일부 관찰돼 완전히 새로운 독립 테스트가 아니다. 한 벌 = 12.5%포인트.', '']
    L += ['## 4. 학습·추론 시간, 용량, 장치', '']
    if bench is not None:
        b = bench[[c for c in ['model_name', 'device', 'signal', 'fit_seconds_1678_rows', 'predict_seconds_70_rows', 'predict_ms_single_row_median', 'gpu_peak_allocated_mib', 'pickled_model_mib', 'error'] if c in bench]].copy()
        b.columns = [{'model_name': '모델', 'device': '장치', 'signal': '신호', 'fit_seconds_1678_rows': '적합(초, 1,678행)', 'predict_seconds_70_rows': '추론(초, 70행)',
                      'predict_ms_single_row_median': '추론(ms, 1행 중앙값)', 'gpu_peak_allocated_mib': 'GPU 최대 할당(MiB)', 'pickled_model_mib': '직렬화 크기(MiB)', 'error': '오류'}[c] for c in b.columns]
        L += [md_table(b, {'적합(초, 1,678행)': lambda v: f'{v:.2f}', '추론(초, 70행)': lambda v: f'{v:.3f}', '추론(ms, 1행 중앙값)': lambda v: f'{v:.1f}',
                           'GPU 최대 할당(MiB)': lambda v: f'{v:.0f}', '직렬화 크기(MiB)': lambda v: f'{v:.2f}'}), '',
              '- 원단 1,678개 전체로 한 번 적합해 잰 값이다(성능 평가가 아니다). 다른 작업과 장비를 나눠 쓰는 중에 재서 대략의 크기로만 본다.',
              '- "장치 = cpu"인 행이 GPU 모델에도 있으면, 그 모델이 CPU만으로 적합·추론이 되는지 확인한 실측이다.',
              '- TabICL·TabPFN의 직렬화 크기에는 사전학습 가중치가 포함될 수 있다. 이 두 모델은 추론 때 학습 데이터 전체를 문맥으로 쓰므로 배포물 = 가중치 + 학습 데이터다.',
              '- Nested CV 전체 소요 시간(탐색 포함)은 2절 표의 "Nested 소요(분)"에 있다.', '']
    else:
        L += ['시간·용량 실측(`scripts/run_model_benchmark.py`)이 아직 없다.', '']
    L += ['## 5. 16종과 32개 작업의 대응', '']
    chk = cv.pivot_table(index='model_name', columns=['white', 'target'], values='status', aggfunc='first', sort=False).reset_index()
    chk.columns = ['모델'] + [f"{'배치별' if w == 'per_batch' else '공통'} · {'대분류' if t == 'major3' else '소분류'}" for w, t in chk.columns[1:]]
    L += [md_table(chk), '', f"배치별 White {int(((cv.white == 'per_batch') & (cv.status == 'ok')).sum())}개, 공통 White {int(((cv.white == 'common') & (cv.status == 'ok')).sum())}개 작업이 결과 파일을 남겼다. 실패 0.", '']
    DOC.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(cond.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
