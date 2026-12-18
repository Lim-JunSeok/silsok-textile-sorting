"""새 후보(축소 학습 모델)의 판정 기준 정하기 (2026-12-11). 기준은 **검증(val)** 에서만 고르고 **시험(test)** 에 그대로 적용.
크기 1, 0.5, 0.33, 0.25 축소(반사 패딩)를 모두 합친 균형 정확도가 최대인 conf 하나를 고름. usage: calib_ms_threshold.py stain|button NEW_WEIGHTS OLD_WEIGHTS OLD_TH [DEV]"""
import sys, os, glob, json, cv2, numpy as np
from ultralytics import YOLO
R = '/home/piai/silsok'; D = f'{R}/datasets'; kind, wn, wo, oth = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); dev = int(sys.argv[5]) if len(sys.argv) > 5 else 0
rd = lambda p: [l.strip() for l in open(p) if l.strip()]
if kind == 'stain': SZ = 1024; S = {'val': rd(f'{D}/stain_v5/val.txt'), 'test': rd(f'{D}/stain_v5/test.txt'), 'syn_val': rd(f'{D}/stain_v7/val_synth.txt'), 'syn_test': rd(f'{D}/stain_v7/test_synth.txt')}
else: SZ = 640; S = {'val': sorted(glob.glob(f'{D}/button/images/val/*.jpg')), 'test': sorted(glob.glob(f'{D}/button/images/test/*.jpg'))}
def gt(p):
    l = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'; return os.path.exists(l) and os.path.getsize(l) > 0
def shrink(im, s):
    if s == 1: return im
    h, w_ = im.shape[:2]; k = SZ / max(h, w_); im = cv2.resize(im, (max(8, int(w_ * k * s)), max(8, int(h * k * s))), interpolation=cv2.INTER_AREA)
    ph, pw = SZ - im.shape[0], SZ - im.shape[1]; return cv2.copyMakeBorder(im, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_REFLECT_101)
def score(m, ims, s):
    c = []
    for i in range(0, len(ims), 8): c += [float(r.boxes.conf.max()) if len(r.boxes) else 0.0 for r in m.predict([shrink(cv2.imread(p), s) for p in ims[i:i + 8]], imgsz=SZ, conf=0.01, verbose=False, device=dev)]
    return np.array(c)
G = {k: np.array([gt(p) for p in v]) for k, v in S.items()}; SC = (1, 0.5, 0.33, 0.25); T = np.arange(0.02, 0.8, 0.01)
def st(c, g, th): r = float((c[g] >= th).mean()); s = float((c[~g] < th).mean()); return r, s, (r + s) / 2
out = {}
for tag, w in (('새 후보', wn), ('지금 모델', wo)):
    m = YOLO(w); C = {(k, s): score(m, S[k], s) for k in S for s in (SC if not k.startswith('syn') else (1,))}
    vk = [x for x in C if x[0].endswith('val')]; th = max(T, key=lambda t: np.mean([st(C[x], G[x[0]], t)[2] for x in vk]))
    for name, t in ((f'{tag} 새 기준 {th:.2f}', th),) + (((f'{tag} 기존 기준 {oth:.2f}', oth),) if tag == '지금 모델' else ()):
        row = []
        for x in [x for x in C if x[0].endswith('test')]:
            r, s, b = st(C[x], G[x[0]], t); row.append(f"{'합성' if x[0].startswith('syn') else '공개'} x{x[1]}: 잡음 {r:.0%} 통과 {s:.0%} 균형 {b:.1%}")
        print(name, '|', ' | '.join(row), '| 평균 균형', f"{np.mean([st(C[x], G[x[0]], t)[2] for x in C if x[0].endswith('test')]):.1%}", flush=True)
    out[tag] = float(th)
json.dump(out, open(f'{R}/reports/calib_ms_{kind}.json', 'w'), ensure_ascii=False)
