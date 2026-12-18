"""S9 추가: 2단계 판정. 1단계 = 분광+현미경, 확신이 t1 미만인 것만 2단계 = 유전율까지 합친 결과를 봄, 그래도 t2 미만이면 작업자.
스와치 바깥 OOF만 사용(옷 미사용). 대조: 2단계의 유전율을 '계측 상태만 쓴 가짜'(NC유전율)·'두께만'(NC두께)로 바꿔 같은 절차.
출력: 50_fusion/s09/cascade.csv"""
import numpy as np, pandas as pd
from fusion import *
S = {k: load_stream(v, T) for k, v in dict(분광='spec_tabicl_robust', 현미경='micro_yolo11s', 유전율='diel_V3pR3_HGB', NC유전율='diel_NC1_HGB', NC두께='diel_NC4_HGB').items()}
F1, _ = fuse([S['분광'], S['현미경']]); p1 = F1.argmax(1); c1 = F1.max(1); rows = []
for d in ['유전율', 'NC유전율', 'NC두께']:
    F2, _ = fuse([S['분광'], S['현미경'], S[d]]); p2 = F2.argmax(1); c2 = F2.max(1)
    for t1 in (0.6, 0.7, 0.8):
        for t2 in (0.5, 0.6, 0.7):
            a1 = c1 >= t1; a2 = ~a1 & (c2 >= t2); w = ~a1 & ~a2; pr = np.where(a1, p1, p2); auto = a1 | a2
            rows.append(dict(second=d, t1=t1, t2=t2, stage1_rate=round(a1.mean(), 3), stage1_acc=round((p1 == y)[a1].mean(), 3), stage2_rate=round(a2.mean(), 3), stage2_acc=round((p2 == y)[a2].mean(), 3) if a2.any() else None,
                             stage2_acc_if_stage1_only=round((p1 == y)[a2].mean(), 3) if a2.any() else None, worker_rate=round(w.mean(), 3), auto_rate=round(auto.mean(), 3), auto_acc=round((pr == y)[auto].mean(), 3),
                             worker_by={KO[c]: round(float(w[y == c].mean()), 2) for c in range(3)}))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/s09/cascade.csv', index=False, encoding='utf-8-sig'); pd.set_option('display.width', 250); print(R.drop(columns='worker_by').to_string(index=False)); print(R[R.second == '유전율'][['t1', 't2', 'worker_by']].to_string(index=False))
