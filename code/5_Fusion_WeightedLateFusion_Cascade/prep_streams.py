"""융합 입력 만들기(스와치, 같은 묶음): 분광(기존 OOF), 현미경(재학습 결과), 대조 NC-S(분광 보정 묶음 번호만)·NC-M(현미경 촬영 순서만). 유전율은 diel_oof.py."""
import glob, numpy as np, pandas as pd
from common import *
T = base(); n = len(T); idx = {s: i for i, s in enumerate(T.sample_id)}
# 분광 5모델 (3종 OOF 그대로, 보정 전 확률)
for m in ['tabicl_robust', 'tabicl_common_white', 'tabicl_batch_white', 'lightgbm_common_white', 'lightgbm_batch_diff']:
    o = pd.read_csv(f'{SF}/oof/outer_oof__{m}__major3.csv', dtype={'sample_id': str}, encoding='utf-8-sig').set_index('sample_id').loc[T.sample_id]
    assert (o.outer_fold.values == T.outer_fold.values).all(); Pout = o[PC].values; Pin = np.full((5, n, 3), np.nan)
    i = pd.read_csv(f'{SF}/oof/inner_oof__{m}__major3.csv', dtype={'sample_id': str}, encoding='utf-8-sig')
    for k in range(5):
        q = i[i.for_outer_fold == k].set_index('sample_id'); r = [idx[s] for s in q.index]; assert (q.inner_fold.values == T[f'inner_fold_outer{k}'].values[r]).all(); Pin[k][r] = q[PC].values
    save_stream(f'spec_{m}', T, Pout / Pout.sum(1, keepdims=True), Pin / Pin.sum(2, keepdims=True)); print('분광', m, 'F1', round(macro_f1(T.y.values, Pout.argmax(1)), 3))
# 현미경
W = f'{R}/fusion_work/micro'; Pout = np.full((n, 3), np.nan); Pin = np.full((5, n, 3), np.nan)
for k in range(5):
    q = pd.read_csv(f'{W}/o{k}.csv', dtype={'sample_id': str}); Pout[[idx[s] for s in q.sample_id]] = q[PC].values
    for j in range(3): q = pd.read_csv(f'{W}/o{k}_i{j}.csv', dtype={'sample_id': str}); Pin[k][[idx[s] for s in q.sample_id]] = q[PC].values
save_stream('micro_yolo11s', T, Pout, Pin); print('현미경 F1', round(macro_f1(T.y.values, Pout.argmax(1)), 3))
# 대조: 한 가지 메타데이터만 쓰는 모델(HGB, 같은 묶음)
from sklearn.ensemble import HistGradientBoostingClassifier as H
log = pd.read_csv(f'{R}/material_code/swatch_log.csv', dtype=str, encoding='utf-8-sig'); log = log[~log.swatch.str.startswith('RULER')].drop_duplicates('swatch', keep='last').set_index('swatch')
order = pd.to_datetime(log.time).rank().reindex(T.handwritten_no).values / n; batch = T.spectral_calibration_batch_no.astype(float).values
def cv(x, name):
    X = x.reshape(-1, 1); y = T.y.values; Pout = np.zeros((n, 3)); Pin = np.full((5, n, 3), np.nan)
    def fp(tr, te):
        m = H(max_iter=200, learning_rate=0.1, class_weight='balanced', early_stopping=False, random_state=0).fit(X[tr], y[tr]); p = np.zeros((te.sum(), 3)); p[:, m.classes_] = m.predict_proba(X[te]); return p
    for k in range(5):
        o = T.outer_fold.values; Pout[o == k] = fp(o != k, o == k); c = T[f'inner_fold_outer{k}'].values
        for j in range(3): Pin[k][c == j] = fp((c >= 0) & (c != j), c == j)
    save_stream(name, T, Pout, Pin); print(name, 'F1', round(macro_f1(y, Pout.argmax(1)), 3))
cv(order, 'nc_micro_order'); cv(batch, 'nc_spec_batch')
