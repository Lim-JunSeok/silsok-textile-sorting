"""S9: 세 센서 합치기(스와치, 처음 보는 원단 기준) → 면 / 합성 / 혼방 / 작업자.  2026-12-13
방법(실행 전에 정함):
 - 센서별 확률을 온도 보정(T) → 가중 평균(가중치 합 1, 0.05 간격, 0 허용) → 최대 확률이 기준(tau) 미만이면 '작업자'
 - T·가중치·tau는 바깥 묶음 k마다 '안쪽 OOF(for_outer_fold=k)'로만 정하고 바깥 k에 적용(누수 없음)
 - 가중치: 안쪽 Macro F1 최대, 같으면 로그 손실 작은 쪽 / tau: 안쪽에서 자동 판정 정확도 >= 목표(0.90)가 되는 가장 작은 값(없으면 격자 최댓값)
 - 대조: 센서 하나를 '메타데이터만 쓴 가짜 모델'로 바꿔 같은 절차 → 진짜 센서의 이득이 가짜보다 큰지(원단 단위 부트스트랩 2,000회)
주 구성: 분광 tabicl_robust + 현미경 + 유전율 V3+R3 엄격판
출력: 50_fusion/s09/*.csv, summary.json"""
import itertools, json, sys, numpy as np, pandas as pd
from common import *
T = base(); y = T.y.values; n = len(T); OF = T.outer_fold.values; mcode = pd.Categorical(T.master_id).codes; NM = mcode.max() + 1
TG = np.exp(np.linspace(np.log(0.25), np.log(8), 29)); TAUS = np.round(np.arange(0.40, 0.991, 0.01), 2); TARGET = 0.90
rng = np.random.default_rng(20261213); BW = rng.multinomial(NM, np.ones(NM) / NM, size=2000)
def temp(P, t): q = np.exp(np.log(np.clip(P, 1e-9, 1)) / t); return q / q.sum(-1, keepdims=True)
def nll(P, yy): return float(-np.log(np.clip(P[np.arange(len(yy)), yy], 1e-9, 1)).mean())
def fit_T(P, yy): return float(TG[int(np.argmin([nll(temp(P, t), yy) for t in TG]))])
def grid(m): return [np.array(w) / 20 for w in itertools.product(range(21), repeat=m) if sum(w) == 20]
def fit_w(Ps, yy):
    best = None
    for w in grid(len(Ps)):
        P = sum(a * p for a, p in zip(w, Ps)); key = (-round(macro_f1(yy, P.argmax(1)), 6), nll(P, yy))
        if best is None or key < best[0]: best = (key, w)
    return best[1]
def fit_tau(P, yy):
    conf = P.max(1); ok = P.argmax(1) == yy
    for t in TAUS:
        a = conf >= t
        if a.sum() >= 30 and ok[a].mean() >= TARGET: return float(t)
    return float(TAUS[-1])
def fuse(streams):
    """streams: [(Pout, Pin)] → 바깥 OOF 융합 확률, fold별 (T, w, tau)"""
    F = np.zeros((n, 3)); info = []
    for k in range(5):
        tr = OF != k; te = OF == k; Ts = [fit_T(pi[k][tr], y[tr]) for _, pi in streams]
        cin = [temp(pi[k][tr], t) for (_, pi), t in zip(streams, Ts)]; w = fit_w(cin, y[tr]) if len(streams) > 1 else np.array([1.0])
        Fin = sum(a * p for a, p in zip(w, cin)); tau = fit_tau(Fin, y[tr])
        F[te] = sum(a * temp(po[te], t) for a, (po, _), t in zip(w, streams, Ts)); info.append(dict(fold=k, T=[round(t, 3) for t in Ts], w=[round(float(a), 2) for a in w], tau=tau))
    return F, info
def mconf(pred, acc=None):
    """원단별 혼동행렬 (NM,3,3). acc가 있으면 자동 판정된 시료만"""
    m = np.zeros((NM, 3, 3)); s = np.ones(n, bool) if acc is None else acc; np.add.at(m, (mcode[s], y[s], pred[s]), 1); return m
def f1c(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1); return (2 * tp / np.maximum(cm.sum(-1) + cm.sum(-2), 1e-9)).mean(-1)
def boot(mc, ref=None):
    b = f1c(np.einsum('bm,mij->bij', BW, mc)); 
    if ref is not None: b = b - f1c(np.einsum('bm,mij->bij', BW, ref))
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]
def fabric(P):
    D = pd.DataFrame(P).groupby(T.master_id.values).mean(); fy = T.groupby('master_id').y.first().loc[D.index].values; pr = D.values.argmax(1)
    return dict(ok=int((pr == fy).sum()), n=len(fy), by={KO[c]: f'{int(((pr == fy) & (fy == c)).sum())}/{int((fy == c).sum())}' for c in range(3)}, wrong=[m for m, a, b in zip(D.index, pr, fy) if a != b])
def report(name, F, info):
    pr = F.argmax(1); conf = F.max(1); tau = np.array([info[k]['tau'] for k in OF]); a = conf >= tau; fb = fabric(F)
    r = dict(name=name, acc=round(float((pr == y).mean()), 3), macro_f1=round(macro_f1(y, pr), 3), f1_ci=boot(mconf(pr)), logloss=round(nll(F, y), 3),
             recall={KO[c]: round(float((pr[y == c] == c).mean()), 3) for c in range(3)}, fabric=f"{fb['ok']}/{fb['n']}", fabric_by=fb['by'], fabric_wrong=fb['wrong'],
             auto_rate=round(float(a.mean()), 3), auto_acc=round(float((pr == y)[a].mean()), 3) if a.any() else None, worker_rate=round(float(1 - a.mean()), 3),
             auto_recall={KO[c]: round(float(((pr == y) & a)[y == c].sum() / max(1, (a & (y == c)).sum())), 3) for c in range(3)}, worker_by={KO[c]: round(float((~a)[y == c].mean()), 3) for c in range(3)},
             wrong_auto_rate=round(float(((pr != y) & a).mean()), 3), folds=info)
    return r
if __name__ == '__main__':
    S = {k: load_stream(v, T) for k, v in dict(분광='spec_tabicl_robust', 현미경='micro_yolo11s', 유전율='diel_V3pR3_HGB', 분광_배치='spec_tabicl_batch_white', 분광_공통='spec_tabicl_common_white', 유전율_D3x='diel_D3x_LGBM',
                                               NC분광='nc_spec_batch', NC현미경='nc_micro_order', NC유전율='diel_NC1_HGB', NC유전율_순서='diel_NC1_order_HGB', NC두께='diel_NC4_HGB').items()}
    main = ['분광', '현미경', '유전율']; combos = [list(c) for r in (1, 2, 3) for c in itertools.combinations(main, r)]
    extra = [['NC분광'], ['NC현미경'], ['NC유전율'], ['NC유전율_순서'], ['NC두께'], ['유전율_D3x'], ['분광_배치'], ['분광_공통'],
             ['분광', '현미경', 'NC유전율'], ['분광', '현미경', 'NC두께'], ['분광', 'NC현미경', '유전율'], ['NC분광', '현미경', '유전율'], ['분광', 'NC현미경'], ['NC분광', '현미경'], ['분광', 'NC유전율'], ['현미경', 'NC유전율'],
             ['분광', '현미경', '유전율_D3x'], ['분광_배치', '현미경', '유전율'], ['분광_공통', '현미경', '유전율'], ['NC분광', 'NC현미경', 'NC유전율']]
    res = {}; FP = {}
    for c in combos + extra:
        name = '+'.join(c); F, info = fuse([S[s] for s in c]); FP[name] = F; res[name] = report(name, F, info); r = res[name]
        print(f"{name:28s} F1 {r['macro_f1']:.3f} {r['f1_ci']} 정확도 {r['acc']:.3f} 원단 {r['fabric']} {r['fabric_by']} | 자동 {r['auto_rate']*100:.0f}% 중 정확 {r['auto_acc']} | w {[i['w'] for i in info]}", flush=True)
    # 차이의 구간(원단 부트스트랩)
    def diff(a, b): return dict(a=a, b=b, diff=round(res[a]['macro_f1'] - res[b]['macro_f1'], 3), ci=boot(mconf(FP[a].argmax(1)), mconf(FP[b].argmax(1))))
    full = '분광+현미경+유전율'; D = [diff(full, x) for x in ['분광', '현미경', '유전율', '분광+현미경', '분광+유전율', '현미경+유전율', '분광+현미경+NC유전율', '분광+NC현미경+유전율', 'NC분광+현미경+유전율', 'NC분광+NC현미경+NC유전율']]
    D += [diff('분광+현미경', '분광'), diff('분광+현미경', '현미경'), diff('분광+현미경', '분광+NC현미경'), diff('분광+현미경', 'NC분광+현미경'), diff('분광+유전율', '분광'), diff('분광+유전율', '분광+NC유전율'), diff('현미경+유전율', '현미경'), diff('현미경+유전율', '현미경+NC유전율')]
    for d in D: print(f"  {d['a']}  −  {d['b']}: {d['diff']:+.3f} {d['ci']}")
    # 작업자 기준 곡선(기술용: 바깥 OOF에서 기준을 바꿔 가며)
    cur = []
    for name in [full, '분광+현미경', '현미경', '분광']:
        F = FP[name]; pr = F.argmax(1); cf = F.max(1)
        for t in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            a = cf >= t; cur.append(dict(name=name, tau=t, auto_rate=round(float(a.mean()), 3), auto_acc=round(float((pr == y)[a].mean()), 3) if a.any() else None))
    json.dump(dict(results=res, diffs=D, tau_curve=cur, target_auto_acc=TARGET), open(f'{OUT}/s09/summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    pd.DataFrame([{k: v for k, v in r.items() if k != 'folds'} for r in res.values()]).to_csv(f'{OUT}/s09/results.csv', index=False, encoding='utf-8-sig'); pd.DataFrame(D).to_csv(f'{OUT}/s09/diffs.csv', index=False, encoding='utf-8-sig'); pd.DataFrame(cur).to_csv(f'{OUT}/s09/tau_curve.csv', index=False, encoding='utf-8-sig')
    o = T[['sample_id', 'master_id', 'outer_fold']].copy(); o['y_true'] = [C[i] for i in y]
    for name in combos: o[['+'.join(name) + '__' + c for c in C]] = FP['+'.join(name)]
    o.to_csv(f'{OUT}/s09/fused_outer_oof.csv', index=False, encoding='utf-8-sig'); print('S9_DONE')
