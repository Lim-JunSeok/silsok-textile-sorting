"""작은 지퍼·리벳·버클 학습용 (2026-12-10): parts_fp 의 각 사진을 0.25~0.6배로 줄여 1280 캔버스에 반사 패딩한 사본 → datasets/parts_ms
웹캠 화면에서 부자재가 학습 사진보다 훨씬 작게 보이기 때문 (eval_small_objects.py: 지퍼 67px 86.7% → 17px 63.8%)."""
import glob, os, random, cv2, shutil
R = '/home/piai/silsok'; S = f'{R}/datasets/parts_fp'; O = f'{R}/datasets/parts_ms'; rng = random.Random(0); SZ = 1280
shutil.rmtree(O, ignore_errors=True); n = 0
for sp in ('train', 'val'):
    os.makedirs(f'{O}/images/{sp}'); os.makedirs(f'{O}/labels/{sp}')
    for p in sorted(glob.glob(f'{S}/images/{sp}/*.jpg')):
        im = cv2.imread(p); h, w = im.shape[:2]; lp = p.replace('/images/', '/labels/')[:-4] + '.txt'; rows = [x.split() for x in open(lp)] if os.path.exists(lp) else []
        s = rng.uniform(0.25, 0.6); f = SZ / max(h, w) * s; nw, nh = max(8, int(w * f)), max(8, int(h * f))
        sm = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA); px = rng.randint(0, SZ - nw); py = rng.randint(0, SZ - nh)
        out = cv2.copyMakeBorder(sm, py, SZ - nh - py, px, SZ - nw - px, cv2.BORDER_REFLECT_101)
        if rng.random() < 0.5:
            a = rng.uniform(0.4, 0.8); m = out.mean(); out = cv2.convertScaleAbs(out, alpha=a, beta=m * (1 - a) + rng.uniform(-20, 30))
        nm = os.path.basename(p)[:-4] + '_s'; cv2.imwrite(f'{O}/images/{sp}/{nm}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(f'{O}/labels/{sp}/{nm}.txt', 'w') as fo:
            for c, x, y, bw, bh in [r[:5] for r in rows if len(r) >= 5]:
                if float(bw) * nw < 3 or float(bh) * nh < 3: continue
                fo.write(f'{c} {(float(x) * nw + px) / SZ:.6f} {(float(y) * nh + py) / SZ:.6f} {float(bw) * nw / SZ:.6f} {float(bh) * nh / SZ:.6f}\n')
        n += 1
open(f'{O}/data.yaml', 'w').write(f'path: {R}/datasets\ntrain: [parts_fp/images/train, parts_fp/images/train_neg, parts_ms/images/train]\nval: [parts_fp/images/val, parts_ms/images/val]\nnames:\n  0: zipper\n  1: rivet\n  2: buckle\n')
print('BUILD_OK', n)
