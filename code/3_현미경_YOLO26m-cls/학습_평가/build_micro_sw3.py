"""스와치 현미경 3클래스 학습 데이터 (2026-12-09)
- 클래스: cotton(면) / synthetic(폴리+나일론) / blend(혼방). 흑백.
- 원단 52종을 소분류(5종)별로 고르게 5묶음. fold f: test=묶음 f, val=묶음 (f+1)%5, train=나머지 3묶음
- 스와치 640x480 → 무작위 각도로 돌린 336 정사각(약 3.4mm @98px/mm) → 224 저장
    train: 사진당 6조각(무작위 각도·위치) / val·test: 사진당 3조각(각도 0, 가로 3위치)
- Imperial(약 40px/mm 추정): 3.4mm = 137px 주변(±20%)을 무작위 각도로 잘라 224. nylon+polyester → synthetic
- 방식 A,B: 스와치만 / 방식 C: 스와치 + Imperial
출력: datasets/micro_sw3/pool_*, datasets/micro_sw3/{sw,mix}/fold{f}/{train,val}/클래스 (심볼릭 링크), folds.json
"""
import os, re, glob, json, random, shutil, collections, cv2, numpy as np
R = '/home/piai/silsok'; OUT = f'{R}/datasets/micro_sw3'; rng = random.Random(0)
shutil.rmtree(OUT, ignore_errors=True)
src = open(f'{R}/material_code/swatch_capture.py', encoding='utf-8').read()
T = [(int(a), b, c, d, int(e)) for a, b, c, d, e in re.findall(r"\((\d+), '([A-Z-]+\d+)', '([^']+)', '([^']+)', (\d+)\)", src)]
assert len(T) == 52
CLS = lambda sub: 'cotton' if sub.startswith('면 100') else 'synthetic' if '100%' in sub else 'blend'
# 소분류별 층화 5묶음
fold = {}; bysub = collections.defaultdict(list)
for i, m, n, sub, cnt in T: bysub[sub].append(i)
off = 0
for sub in sorted(bysub):
    ids = bysub[sub][:]; rng.shuffle(ids)
    for k, i in enumerate(ids): fold[i] = (k + off) % 5
    off += len(ids)
info = {i: dict(master=m, name=n, sub=sub, cls=CLS(sub), n=cnt, fold=fold[i]) for i, m, n, sub, cnt in T}
os.makedirs(OUT); json.dump(info, open(f'{OUT}/folds.json', 'w'), ensure_ascii=False, indent=1)
for f in range(5): print('묶음', f, collections.Counter(v['sub'] for v in info.values() if v['fold'] == f), sum(v['n'] for v in info.values() if v['fold'] == f), '장')

def rot_crop(g, s, ang, cx, cy):
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0); M[0, 2] += s / 2 - cx; M[1, 2] += s / 2 - cy
    return cv2.warpAffine(g, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

def save(g, p): cv2.imwrite(p, cv2.cvtColor(cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR))

# 스와치 pool
S = 336
for mode in ['aug', 'fix']: os.makedirs(f'{OUT}/pool_sw_{mode}')
sw = collections.defaultdict(lambda: {'aug': [], 'fix': []})
for d in sorted(os.listdir(f'{R}/material_code/captures_swatch')):
    if not re.fullmatch(r'\d+-\d+', d): continue
    i = int(d.split('-')[0]); p = glob.glob(f'{R}/material_code/captures_swatch/{d}/*.png'); assert len(p) == 1
    g = cv2.imread(p[0], 0); H, W = g.shape
    for k in range(6):
        ang = rng.uniform(0, 360); cx = rng.uniform(240, W - 240); cy = H / 2   # 대각선 475 < 480 → 빈 모서리 없음
        q = f'{OUT}/pool_sw_aug/{d}__a{k}.png'; save(rot_crop(g, S, ang, cx, cy), q); sw[i]['aug'].append(q)
    for k, x in enumerate([40, 152, 264]):
        q = f'{OUT}/pool_sw_fix/{d}__f{k}.png'; save(g[72:72 + S, x:x + S], q); sw[i]['fix'].append(q)
# Imperial pool
B = 137; imp = {}
for split in ['train', 'val', 'test']:
    for c in ['cotton', 'polyester', 'nylon', 'blend']:
        c3 = 'synthetic' if c in ('polyester', 'nylon') else c; o = f'{OUT}/pool_imp/{split}/{c3}'; os.makedirs(o, exist_ok=True)
        for p in sorted(glob.glob(f'{R}/datasets/micro_imperial/{split}/{c}/*.png')):
            g = cv2.imread(p, 0); H, W = g.shape; b = os.path.basename(p)[:-4]; gid, shot = b.rsplit('_', 1)
            if split == 'train':
                for k in range(2):
                    s = rng.randint(int(B * .8), int(B * 1.2)); h = s * 0.7072 + 1
                    q = f'{o}/{gid}__{shot}_a{k}.png'; save(rot_crop(g, s, rng.uniform(0, 360), rng.uniform(h, W - h), rng.uniform(h, H - h)), q)
            else:
                m = (W - B) // 2; save(g[m:m + B, m:m + B], f'{o}/{gid}__{shot}_f0.png')
def link(ps, d, rep=1):
    os.makedirs(d, exist_ok=True)
    for p in ps:
        for r in range(rep): os.symlink(p, f'{d}/{os.path.basename(p)[:-4]}' + (f'_rep{r}' if r else '') + '.png')
stat = {}
for f in range(5):
    te = [i for i in info if info[i]['fold'] == f]; va = [i for i in info if info[i]['fold'] == (f + 1) % 5]; tr = [i for i in info if i not in te + va]
    ntr = collections.Counter(); 
    for i in tr: ntr[info[i]['cls']] += len(sw[i]['aug'])
    rep = {c: max(1, round(max(ntr.values()) / ntr[c])) for c in ntr}
    for ds in ['sw', 'mix']:
        for i in tr: link(sw[i]['aug'], f'{OUT}/{ds}/fold{f}/train/{info[i]["cls"]}', rep[info[i]['cls']])
        for i in va: link(sw[i]['fix'], f'{OUT}/{ds}/fold{f}/val/{info[i]["cls"]}')
    # mix: Imperial train 추가 (소수 클래스 복제로 스와치와 비슷한 양·균형), val에 Imperial val 추가
    for c3 in ['cotton', 'synthetic', 'blend']:
        ps = sorted(glob.glob(f'{OUT}/pool_imp/train/{c3}/*.png')); link(ps, f'{OUT}/mix/fold{f}/train/{c3}', 3 if c3 == 'blend' else 1)
        link(sorted(glob.glob(f'{OUT}/pool_imp/val/{c3}/*.png')), f'{OUT}/mix/fold{f}/val/{c3}')
    stat[f] = {ds: {sp: {c: len(os.listdir(f'{OUT}/{ds}/fold{f}/{sp}/{c}')) for c in ['cotton', 'synthetic', 'blend']} for sp in ['train', 'val']} for ds in ['sw', 'mix']}
    print('fold', f, 'train 원단', len(tr), 'val', len(va), 'test', len(te), stat[f])
print('BUILD_OK')
