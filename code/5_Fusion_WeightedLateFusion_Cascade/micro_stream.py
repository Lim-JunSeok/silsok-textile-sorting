"""s15: 현미경 스트림만 YOLO26m-cls 결과(fusion_work/micro_cand/y26m)로 교체. 이름은 코드 호환을 위해 micro_yolo11s 그대로 둠(내용은 YOLO26m-cls). 2026-12-15"""
import numpy as np, pandas as pd
from common import *
T = base(); n = len(T); idx = {s: i for i, s in enumerate(T.sample_id)}
W = f'{R}/fusion_work/micro_cand/y26m'; Pout = np.full((n, 3), np.nan); Pin = np.full((5, n, 3), np.nan)
for k in range(5):
    q = pd.read_csv(f'{W}/o{k}.csv', dtype={'sample_id': str}); Pout[[idx[s] for s in q.sample_id]] = q[PC].values
    for j in range(3): q = pd.read_csv(f'{W}/o{k}_i{j}.csv', dtype={'sample_id': str}); Pin[k][[idx[s] for s in q.sample_id]] = q[PC].values
save_stream('micro_yolo11s', T, Pout, Pin); print('현미경 YOLO26m-cls F1', round(macro_f1(T.y.values, Pout.argmax(1)), 3), '정확도', round(float((Pout.argmax(1) == T.y.values).mean()), 3))
