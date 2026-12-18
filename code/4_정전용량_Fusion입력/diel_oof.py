"""유전율 예측을 분광과 같은 묶음(바깥 5 / 안쪽 3)으로 다시 만들기 + 대조(NC1, NC1-순서, NC4). 5종으로 학습한 뒤 3종으로 합침.
기본 하이퍼파라미터(탐색 없음). V3+R3 엄격판·대조는 fold 안 재추정 열을 쓰지 않음. D3x는 foldfeat_job으로 훈련 시료만으로 재추정(탐색용).
실행: 유전율·분광 공용 환경(.env)의 python"""
import sys, numpy as np, pandas as pd
from common import *
sys.path.insert(0, f'{FDC}/src')
from silsok_fdc import modeling as M
from joblib import Parallel, delayed
T = base(); fr = M.frames()['strict']; man = M.manifest(); assert (man.task_id == fr.task_id).all()
pos = pd.Series(np.arange(len(man)), index=man.sample_id.values).reindex(T.sample_id).values; assert not np.isnan(pos).any(); pos = pos.astype(int)   # T 행 → 유전율 프레임 행
y5 = fr.y.to_numpy(); TO3 = np.array([0, 1, 1, 2, 2]); assert (TO3[y5[pos]] == T.y.values).all(), '라벨 불일치'
assert (man.outer_r0.to_numpy()[pos] == T.outer_fold.values).all(), '바깥 묶음 불일치'
n = len(T); nf = len(fr)
def masks():
    out = {}
    for k in range(5):
        o = np.full(nf, -9); o[pos] = T.outer_fold.values; out[f'o{k}'] = (o != k, o == k); c = np.full(nf, -9); c[pos] = T[f'inner_fold_outer{k}'].values
        for j in range(3): out[f'o{k}_i{j}'] = ((c >= 0) & (c != j), c == j)
    return out
MK = masks()
def run(fs, model, use_ff):
    spec = M.FEATURE_SETS[fs]; cols = spec['num'] + spec['cat']
    def job(sid):
        tr, te = MK[sid]
        if use_ff: M.foldfeat_job(f'sp_{sid}', tr)
        X = M.assemble('strict', f'sp_{sid}' if use_ff else None, cols); p = M.fit_predict(model, M.default_params(model), M.seed_of('s9', fs, model, sid), spec, X[tr], y5[tr], X[te], 5)
        return sid, np.stack([p[:, 0], p[:, 1] + p[:, 2], p[:, 3] + p[:, 4]], 1)
    res = dict(Parallel(n_jobs=4)(delayed(job)(s) for s in MK)); Pout = np.zeros((nf, 3)); Pin = np.full((5, nf, 3), np.nan)
    for k in range(5):
        Pout[MK[f'o{k}'][1]] = res[f'o{k}']
        for j in range(3): Pin[k][MK[f'o{k}_i{j}'][1]] = res[f'o{k}_i{j}']
    Pout = Pout[pos]; Pin = Pin[:, pos]; Pout /= Pout.sum(1, keepdims=True); Pin /= Pin.sum(2, keepdims=True)
    name = 'diel_' + fs.replace('+', 'p').replace('-순서', '_order') + '_' + model; save_stream(name, T, Pout, Pin)
    print(name, '3종 F1', round(macro_f1(T.y.values, Pout.argmax(1)), 3), '값 있는 시료', int(M.assemble('strict', None, cols)[spec['num'][0]].notna().iloc[pos].sum()), flush=True)
for fs, model, ff in [('V3+R3', 'HGB', False), ('NC1', 'HGB', False), ('NC1-순서', 'HGB', False), ('NC4', 'HGB', False), ('D3x', 'LGBM', True)]:
    if fs in sys.argv[1:] or len(sys.argv) == 1: run(fs, model, ff)
