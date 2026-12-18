"""얼룩 크기별 시험 (2026-12-11): 공개 시험 세트(stain_v5 test)를 1, 1/2, 1/3, 1/4 로 줄여 사진 단위 성능을 봄. 주변은 반사 패딩.
usage: eval_stain_small.py WEIGHTS [DEVICE]   (imgsz 1024, main.py 와 동일)
기준(conf)은 시험 세트에서 고른 최고값이라 모델 비교용이며 낙관적."""
import sys, os, cv2, numpy as np
from ultralytics import YOLO
R = '/home/piai/silsok'; SZ = 1024; w = sys.argv[1]; dev = int(sys.argv[2]) if len(sys.argv) > 2 else 0; m = YOLO(w if os.path.exists(w) else f'{R}/{w}')
ims = [l.strip() for l in open(f'{R}/datasets/stain_v5/test.txt') if l.strip()]
def gt(p):
    l = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    return [x.split() for x in open(l) if x.strip()] if os.path.exists(l) else []
def shrink(im, s):
    if s == 1: return im
    h, w_ = im.shape[:2]; k = SZ / max(h, w_); im = cv2.resize(im, (max(8, int(w_ * k * s)), max(8, int(h * k * s))), interpolation=cv2.INTER_AREA)
    ph, pw = SZ - im.shape[0], SZ - im.shape[1]; return cv2.copyMakeBorder(im, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_REFLECT_101)
G = [gt(p) for p in ims]; y = np.array([len(g) > 0 for g in G])
side = np.median([SZ * (float(r[3]) * float(r[4])) ** .5 for g in G for r in g])
print(f'{w} | 사진 {len(ims)} (얼룩 {y.sum()}, 깨끗 {(~y).sum()})')
for s in (1, 0.5, 0.33, 0.25):
    sc = []
    for i in range(0, len(ims), 8):
        for r in m.predict([shrink(cv2.imread(p), s) for p in ims[i:i + 8]], imgsz=SZ, conf=0.01, verbose=False, device=dev): sc.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
    v = np.array(sc); p_, n_ = v[y], v[~y]; auc = ((p_[:, None] > n_[None]).sum() + 0.5 * (p_[:, None] == n_[None]).sum()) / (len(p_) * len(n_))
    t = max(np.arange(0.01, 0.9, 0.01), key=lambda t: (p_ >= t).mean() + (n_ < t).mean())
    print(f'  축소 {s}: 얼룩 크기 중앙 약 {side * s:.0f}px AUC {auc:.3f} 최고 균형 {((p_ >= t).mean() + (n_ < t).mean()) / 2:.1%} | conf 0.06: 잡음 {(p_ >= 0.06).mean():.0%} 통과 {(n_ < 0.06).mean():.0%}', flush=True)
