"""작은 얼룩 학습용 (2026-12-11): stain_v7 학습·검증 사진을 0.25~0.6배로 줄여 1024 캔버스에 반사 패딩한 사본을 더함 → datasets/stain_ms
(eval_stain_small.py: 얼룩 약 90px 87.6% → 23px 67.2%. 단추·부자재와 같은 방식.) 줄여서 얼룩이 3px 미만으로 모두 사라지는 사진은 사본을 만들지 않음."""
import os, random, shutil, cv2
R = '/home/piai/silsok'; S = f'{R}/datasets/stain_v7'; O = f'{R}/datasets/stain_ms'; rng = random.Random(0); SZ = 1024
shutil.rmtree(O, ignore_errors=True); os.makedirs(f'{O}/images'); os.makedirs(f'{O}/labels')
for sp in ('train', 'val'):
    src = [l.strip() for l in open(f'{S}/{sp}.txt') if l.strip()]; new = []
    for i, p in enumerate(sorted(set(src))):
        im = cv2.imread(p); h, w = im.shape[:2]; lp = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
        rows = [x.split() for x in open(lp) if x.strip()] if os.path.exists(lp) else []
        s = rng.uniform(0.25, 0.6); f = SZ / max(h, w) * s; nw, nh = max(8, int(w * f)), max(8, int(h * f))
        px, py = rng.randint(0, SZ - nw), rng.randint(0, SZ - nh); keep = []
        for r in rows:
            c, x, y, bw, bh = r[0], *map(float, r[1:5])
            if bw * nw >= 3 and bh * nh >= 3: keep.append(f'{c} {(x * nw + px) / SZ:.6f} {(y * nh + py) / SZ:.6f} {bw * nw / SZ:.6f} {bh * nh / SZ:.6f}\n')
        if rows and not keep: continue
        out = cv2.copyMakeBorder(cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA), py, SZ - nh - py, px, SZ - nw - px, cv2.BORDER_REFLECT_101)
        q = f'{O}/images/{sp}_{i:05d}.jpg'; cv2.imwrite(q, out, [cv2.IMWRITE_JPEG_QUALITY, 90]); open(f'{O}/labels/{sp}_{i:05d}.txt', 'w').write(''.join(keep)); new.append(q)
    open(f'{O}/{sp}.txt', 'w').write('\n'.join(src + new) + '\n'); print(sp, '원본', len(src), '축소 사본', len(new))
open(f'{O}/data.yaml', 'w').write(f'path: {O}\ntrain: train.txt\nval: val.txt\nnames:\n  0: spot\n')
print('BUILD_OK')
