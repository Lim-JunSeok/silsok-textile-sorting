"""S9 추가(연구계획 CORE v2.0 2절의 모델 비교): 스와치만, 옷 미사용. 센서별 확률(바깥 OOF)을 합치는 방법들을 같은 묶음에서 비교.  2026-12-13
누수 방지: 바깥 묶음 k의 보정(T)·가중치·쌓기 모델·게이트 값은 모두 '안쪽 OOF(for_outer_fold=k)'로만 정하고 바깥 k에 적용.
 B-1 다수 클래스 / B0 단일 센서 / F0 다수결 / F1 동일 가중 / F2 가중 평균 / F3 로지스틱 쌓기(L2) / F4 RF·GBDT 쌓기 / F6 MLP 쌓기 / F10 확신 기반 게이트 / F12 뎀프스터-셰이퍼
 하지 않은 것: F5·F9(특징 연결: 현미경 특징을 묶음별로 다시 뽑아야 함), F7(품질 지표 미정리), F8·F11·F13(자료 규모)
 하이퍼파라미터는 실행 전에 고정(F3 C=1, F4 RF 300그루·HGB 기본, F6 은닉 16), F10의 지수만 안쪽 OOF로 고름
출력: 50_fusion/s09/model_comparison.csv, model_diffs.csv"""
import warnings, numpy as np, pandas as pd; warnings.filterwarnings('ignore')
from fusion import *
from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier; from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import balanced_accuracy_score
S = {k: load_stream(v, T) for k, v in dict(S='spec_tabicl_robust', M='micro_yolo11s', D='diel_V3pR3_HGB', NC1='diel_NC1_HGB', NC4='diel_NC4_HGB').items()}
L = pd.read_csv(f'{PKG}/10_common/sample_sensor_link_1748.csv', dtype=str, encoding='utf-8-sig').set_index('sample_id').loc[T.sample_id]; VAL = (L.fdc_V3_strict_available.astype(str).str.lower() == 'true').values; print('유전율 값 있는 시료', VAL.sum(), '/', n)
lg = lambda Ps: np.log(np.clip(np.hstack(Ps), 1e-4, 1)); norm = lambda F: F / F.sum(1, keepdims=True)
def m_equal(Ci, yt, Co): return sum(Co) / len(Co)
def m_vote(Ci, yt, Co): V = sum(np.eye(3)[p.argmax(1)] for p in Co) + sum(Co) / (10 * len(Co)); return norm(V)
def m_weight(Ci, yt, Co): w = fit_w(Ci, yt) if len(Ci) > 1 else [1.0]; return sum(a * p for a, p in zip(w, Co))
def m_lr(Ci, yt, Co): return LogisticRegression(C=1.0, max_iter=5000).fit(lg(Ci), yt).predict_proba(lg(Co))
def m_rf(Ci, yt, Co): return RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=2).fit(np.hstack(Ci), yt).predict_proba(np.hstack(Co))
def m_gb(Ci, yt, Co): return HistGradientBoostingClassifier(random_state=0).fit(np.hstack(Ci), yt).predict_proba(np.hstack(Co))
def m_mlp(Ci, yt, Co): return make_pipeline(StandardScaler(), MLPClassifier((16,), alpha=1e-2, max_iter=2000, random_state=0)).fit(lg(Ci), yt).predict_proba(lg(Co))
def gate(Ps, g): W = np.stack([p.max(1) ** g for p in Ps], 1); W = W / W.sum(1, keepdims=True); return sum(W[:, [i]] * p for i, p in enumerate(Ps))
def m_gate(Ci, yt, Co): g = min((0, 1, 2, 4, 8), key=lambda g: (-round(macro_f1(yt, gate(Ci, g).argmax(1)), 6), nll(gate(Ci, g), yt))); return gate(Co, g)
def ds(Ps, al):
    m = np.hstack([al[0] * Ps[0], np.full((len(Ps[0]), 1), 1 - al[0])])
    for p, a in zip(Ps[1:], al[1:]):
        q = np.hstack([a * p, np.full((len(p), 1), 1 - a)]); s = m[:, :3] * q[:, :3] + m[:, :3] * q[:, 3:] + m[:, 3:] * q[:, :3]; th = m[:, 3:] * q[:, 3:]; z = s.sum(1, keepdims=True) + th; m = np.hstack([s / z, th / z])
    return norm(m[:, :3] + m[:, 3:] / 3)
def m_ds(Ci, yt, Co): return ds(Co, [float((p.argmax(1) == yt).mean()) for p in Ci])   # 신뢰도 = 안쪽 OOF 정확도
MODELS = {'F0 다수결': m_vote, 'F1 동일 가중': m_equal, 'F2 가중 평균': m_weight, 'F3 로지스틱 쌓기': m_lr, 'F4 RF 쌓기': m_rf, 'F4 GBDT 쌓기': m_gb, 'F6 MLP 쌓기': m_mlp, 'F10 확신 게이트': m_gate, 'F12 뎀프스터-셰이퍼': m_ds}
def run(fn, keys):
    F = np.zeros((n, 3))
    for k in range(5):
        tr = OF != k; te = OF == k; Ts = [fit_T(S[s][1][k][tr], y[tr]) for s in keys]; F[te] = fn([temp(S[s][1][k][tr], t) for s, t in zip(keys, Ts)], y[tr], [temp(S[s][0][te], t) for s, t in zip(keys, Ts)])
    return norm(np.clip(F, 1e-9, None))
def ece(F, yy, nb=10):
    c = F.max(1); ok = F.argmax(1) == yy; b = np.minimum((c * nb).astype(int), nb - 1); return float(sum(abs(ok[b == i].mean() - c[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))
def row(name, sensors, F):
    pr = F.argmax(1); fb = fabric(F); cf = F.max(1); r = dict(모델=name, 센서=sensors, macro_f1=round(macro_f1(y, pr), 3), f1_ci=boot(mconf(pr)), bal_acc=round(balanced_accuracy_score(y, pr), 3), acc=round(float((pr == y).mean()), 3), logloss=round(nll(F, y), 3), brier=round(float(((F - np.eye(3)[y]) ** 2).sum(1).mean()), 3), ece=round(ece(F, y), 3),
        원단=f"{fb['ok']}/52", 면=fb['by']['면'], 합성=fb['by']['합성'], 혼방=fb['by']['혼방'], f1_유전율값_있는_시료=round(macro_f1(y[VAL], pr[VAL]), 3), 자동70_비율=round(float((cf >= .7).mean()), 3), 자동70_정확=round(float((pr == y)[cf >= .7].mean()), 3))
    return r
res = []; FP = {}; maj = np.tile(np.bincount(y, minlength=3) / n, (n, 1)); res.append(row('B-1 다수 클래스', '-', maj))
for s in ('S', 'M', 'D'): FP['B0', s] = run(m_equal, [s]); res.append(row('B0 단일', s, FP['B0', s]))
for name, fn in MODELS.items():
    for keys in (['S', 'M'], ['S', 'D'], ['M', 'D'], ['S', 'M', 'D'], ['S', 'M', 'NC1'], ['S', 'M', 'NC4']):
        if name not in ('F1 동일 가중', 'F2 가중 평균', 'F3 로지스틱 쌓기') and keys in (['S', 'D'], ['M', 'D'], ['S', 'M', 'NC4']): continue
        F = run(fn, keys); FP[name, '+'.join(keys)] = F; res.append(row(name, '+'.join(keys), F)); r = res[-1]; print(f"{name:16s} {'+'.join(keys):9s} F1 {r['macro_f1']:.3f} {r['f1_ci']} 균형 {r['bal_acc']:.3f} 손실 {r['logloss']:.3f} ECE {r['ece']:.3f} 원단 {r['원단']} 혼방 {r['혼방']} | 0.70 자동 {r['자동70_비율']*100:.0f}% 정확 {r['자동70_정확']}", flush=True)
pd.DataFrame(res).to_csv(f'{OUT}/s09/model_comparison.csv', index=False, encoding='utf-8-sig')
def diff(a, b): return dict(a=' '.join(a), b=' '.join(b), diff=round(macro_f1(y, FP[a].argmax(1)) - macro_f1(y, FP[b].argmax(1)), 3), ci=boot(mconf(FP[a].argmax(1)), mconf(FP[b].argmax(1))))
D = [diff((m, 'S+M+D'), ('F2 가중 평균', 'S+M+D')) for m in MODELS if m != 'F2 가중 평균'] + [diff((m, 'S+M+D'), (m, 'S+M')) for m in MODELS] + [diff((m, 'S+M+D'), (m, 'S+M+NC1')) for m in MODELS] + [diff(('F2 가중 평균', 'S+M+D'), ('B0', 'S')), diff(('F2 가중 평균', 'S+M'), ('B0', 'S'))]
for d in D: print(f"  {d['a']}  −  {d['b']}: {d['diff']:+.3f} {d['ci']}")
pd.DataFrame(D).to_csv(f'{OUT}/s09/model_diffs.csv', index=False, encoding='utf-8-sig'); np.savez_compressed(f'{OUT}/s09/model_outer_oof.npz', **{f'{a}|{b}': v for (a, b), v in FP.items()}); print('MODELS_DONE')
