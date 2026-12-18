"""작은 물체 시험 (2026-12-10): 시험 사진을 1/2, 1/3, 1/4 로 줄여(주변은 반사 패딩) 넣었을 때 사진 단위 성능이 얼마나 떨어지는지.
usage: eval_small_objects.py button WEIGHTS [CLASS]  |  eval_small_objects.py parts WEIGHTS
버튼: datasets/button test (원본에서 단추 한 변 ≈ 40~80px @640). 웹캠 3x2 조각에서는 실물 단추가 ≈ 15px → 1/3~1/4 수준."""
import sys, glob, os, cv2, numpy as np
from ultralytics import YOLO
R = '/home/piai/silsok'; kind, w = sys.argv[1], sys.argv[2]; m = YOLO(w if os.path.exists(w) else f'{R}/{w}')
if kind == 'button':
    ims = sorted(glob.glob(f'{R}/datasets/button/images/test/*.jpg')); SZ = 640; names = [sys.argv[3] if len(sys.argv) > 3 else 'button']
else:
    ims = sorted(glob.glob(f'{R}/datasets/parts_fp/images/val/*.jpg')); SZ = 1280; names = ['zipper', 'rivet', 'buckle']
def gt(p):
    l = p.replace('/images/', '/labels/')[:-4] + '.txt'; rows = [x.split() for x in open(l)] if os.path.exists(l) else []
    return rows
def shrink(im, s):
    if s == 1: return im
    h, w_ = im.shape[:2]; k = SZ / max(h, w_); im = cv2.resize(im, (max(8, int(w_ * k * s)), max(8, int(h * k * s))), interpolation=cv2.INTER_AREA)
    ph, pw = SZ - im.shape[0], SZ - im.shape[1]; return cv2.copyMakeBorder(im, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_REFLECT_101)
G = [gt(p) for p in ims]; cls_of = {v: k for k, v in m.names.items()}
print(f'{os.path.basename(os.path.dirname(os.path.dirname(w)))}/{os.path.basename(w)} | 사진 {len(ims)}')
for s in (1, 0.5, 0.33, 0.25):
    sc = {n: [] for n in names}
    for i in range(0, len(ims), 16):
        for r in m.predict([shrink(cv2.imread(p), s) for p in ims[i:i + 16]], imgsz=SZ, conf=0.01, verbose=False, device=0):
            c, k = r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            for n in names: x = c[k == cls_of[n]]; sc[n].append(float(x.max()) if len(x) else 0.0)
    out = []
    for j, n in enumerate(names):
        y = np.array([any(int(r[0]) == (0 if kind == 'button' else j) for r in g) for g in G]); v = np.array(sc[n])
        p_, n_ = v[y], v[~y]; auc = ((p_[:, None] > n_[None]).sum() + 0.5 * (p_[:, None] == n_[None]).sum()) / (len(p_) * len(n_))
        side = np.median([SZ * s * (float(r[3]) * float(r[4])) ** .5 * (1 if kind == 'button' else 1) for g in G for r in g if int(r[0]) == (0 if kind == 'button' else j)])
        t = max(np.arange(0.02, 0.9, 0.01), key=lambda t: (p_ >= t).mean() + (n_ < t).mean())
        out.append(f'{n}: 크기 중앙 {side:.0f}px AUC {auc:.3f} 최고 균형 {((p_ >= t).mean() + (n_ < t).mean()) / 2:.1%}')
    print(f'  축소 {s}: ' + ' | '.join(out), flush=True)
