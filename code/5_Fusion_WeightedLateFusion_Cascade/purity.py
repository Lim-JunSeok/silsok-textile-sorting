"""s15: Cascade 기준 곡선(t1 × t2) → 작업자 비율, 자동 판정 정확도, 통 순도(면·합성·혼방), 최저. 스와치 바깥 OOF."""
import sys, numpy as np, pandas as pd
from fusion import *
S = {k: load_stream(v, T) for k, v in dict(분광='spec_tabicl_robust', 현미경='micro_yolo11s', 유전율='diel_V3pR3_HGB').items()}
F1, _ = fuse([S['분광'], S['현미경']]); F2, _ = fuse([S['분광'], S['현미경'], S['유전율']]); p1, c1, p2, c2 = F1.argmax(1), F1.max(1), F2.argmax(1), F2.max(1); rows = []
for t1 in np.round(np.arange(0.5, 0.96, 0.05), 2):
    for t2 in np.round(np.arange(0, 1.0, 0.01), 2):
        a1 = c1 >= t1; a2 = ~a1 & (c2 >= t2); auto = a1 | a2; pr = np.where(a1, p1, p2); pu = [float((y[auto & (pr == c)] == c).mean()) if (auto & (pr == c)).any() else np.nan for c in range(3)]
        rows.append(dict(t1=t1, t2=t2, worker=float((~auto).mean()), acc=float((pr == y)[auto].mean()), 면=pu[0], 합성=pu[1], 혼방=pu[2], 최저=float(np.nanmin(pu)), stage1=float(a1.mean()), stage2=float(a2.mean())))
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/s09/purity_curve.csv', index=False, encoding='utf-8-sig')
print(D[(D.t1 == 0.8) & (D.t2 == 0.5)].round(4).to_string(index=False))
ok = D[D.최저 >= 0.95].sort_values('worker'); print('순도 95% 이상 가운데 작업자 최소 5개'); print(ok.head(5).round(4).to_string(index=False))
