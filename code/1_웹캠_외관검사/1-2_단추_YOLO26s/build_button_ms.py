"""작은 단추 학습용 (2026-12-10): datasets/button 의 각 사진을 0.2~0.6배로 줄이고 반사 패딩한 사본을 datasets/button_ms 에 만든다.
웹캠 조각에서 실물 단추가 ≈ 13~25px 로 보이는데 기존 학습 사진은 40~80px 였기 때문. test 는 만들지 않음(시험은 eval_small_objects.py)."""
import glob, os, random, cv2, shutil
R = '/home/piai/silsok'; S = f'{R}/datasets/button'; O = f'{R}/datasets/button_ms'; rng = random.Random(0); SZ = 640
shutil.rmtree(O, ignore_errors=True); n = 0
for sp, k in (('train', 2), ('val', 1)):
    os.makedirs(f'{O}/images/{sp}'); os.makedirs(f'{O}/labels/{sp}')
    for p in sorted(glob.glob(f'{S}/images/{sp}/*.jpg')):
        im = cv2.imread(p); h, w = im.shape[:2]; rows = [x.split() for x in open(p.replace('/images/', '/labels/')[:-4] + '.txt')]
        for j in range(k):
            s = rng.uniform(0.2, 0.6); f = SZ / max(h, w) * s; nw, nh = max(8, int(w * f)), max(8, int(h * f))
            sm = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA); px = rng.randint(0, SZ - nw); py = rng.randint(0, SZ - nh)
            out = cv2.copyMakeBorder(sm, py, SZ - nh - py, px, SZ - nw - px, cv2.BORDER_REFLECT_101)
            if rng.random() < 0.5:  # 흰 옷 위 흰 단추처럼 대비를 낮춘 사본
                a = rng.uniform(0.4, 0.8); m = out.mean(); out = cv2.convertScaleAbs(out, alpha=a, beta=m * (1 - a) + rng.uniform(0, 40))
            nm = os.path.basename(p)[:-4] + f'_s{j}'; cv2.imwrite(f'{O}/images/{sp}/{nm}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(f'{O}/labels/{sp}/{nm}.txt', 'w') as fo:
                for c, x, y, bw, bh in rows:
                    if float(bw) * nw < 4 or float(bh) * nh < 4: continue
                    fo.write(f'0 {(float(x) * nw + px) / SZ:.6f} {(float(y) * nh + py) / SZ:.6f} {float(bw) * nw / SZ:.6f} {float(bh) * nh / SZ:.6f}\n')
            n += 1
open(f'{O}/data.yaml', 'w').write(f'path: {R}/datasets\ntrain: [button/images/train, button_ms/images/train]\nval: [button/images/val, button_ms/images/val]\nnames:\n  0: button\n')
print('BUILD_OK', n)
