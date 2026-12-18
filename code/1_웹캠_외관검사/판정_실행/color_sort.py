"""SILSOK 색 분류 (재활용용): 옷 영역만 잘라 대표색을 뽑고 '색 계열 × 밝기'로 묶는다. 학습 불필요(CPU 규칙 기반).

그룹(9 + 혼합): 흰색·아이보리 / 회색 / 검정·진회색 / 빨강·분홍 / 주황·노랑·베이지·갈색 / 초록·카키 / 파랑·남색 / 보라 / 혼합·무늬
밝기(유채색에만 의미): 밝음 / 중간 / 어두움

기준값은 models/color_config.json 으로 바꿀 수 있음(팀 스와치로 조정).
단독 실행:  python color_sort.py 사진.jpg [사진2.jpg ...]   → 결과 출력 + 사진_color.jpg 시각화 저장
"""
import json, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = {
    "achromatic_chroma": 12,        # C* 이하면 무채색(흰·회·검)
    "ivory": {"min_L": 80, "max_C": 12, "h_range": [40, 110]},   # 살짝 노란 흰색 → 흰색·아이보리
    "white_L": 75, "black_L": 35,   # 무채색: L*>=75 흰색, <35 검정, 사이 회색
    "hue_bins": [                   # CIELAB 색상각 h°(0~360), 위에서부터 검사
        ["빨강·분홍", 345, 45],
        ["주황·노랑·베이지·갈색", 45, 105],
        ["초록·카키", 105, 200],
        ["파랑·남색", 200, 295],
        ["보라", 295, 345]],
    "tone_cuts": [70, 40],          # 밝기: L*>=70 밝음, <40 어두움
    "mixed": {"second_weight": 0.25, "min_deltaE": 25, "main_weight_below": 0.55},   # 두 번째 색 25%↑ & ΔE>25, 또는 대표색이 55% 미만(여러 색)이면 혼합·무늬
    "k": 4,
    "bg_deltaE": 18,                # 배경 사진과 이만큼 다르면 옷으로 봄
    "lightness_weight": 0.5,        # 무늬 판단용 색차에서 밝기 차이 반영 비율 (섬유업계 CMC 2:1 방식: 주름·그림자 영향 줄임)
    "dark_L": 18, "dark_max_C": 20  # 아주 어두우면(L*<18) 채도 20까지도 검정으로 봄 (어두운 곳 색 잡음)
}
GROUP_BGR = {'흰색·아이보리': (235, 235, 235), '회색': (128, 128, 128), '검정·진회색': (30, 30, 30), '빨강·분홍': (80, 60, 220),
             '주황·노랑·베이지·갈색': (60, 170, 230), '초록·카키': (70, 160, 70), '파랑·남색': (170, 80, 30), '보라': (160, 60, 140),
             '혼합·무늬': (200, 200, 0), '알수없음': (0, 0, 0)}


def load_config(path=os.path.join(HERE, 'models/color_config.json')):
    cfg = json.loads(json.dumps(DEFAULT))
    if os.path.exists(path):
        cfg.update(json.load(open(path, encoding='utf-8')))
    return cfg


def to_lab(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255; lab[..., 1:] -= 128
    return lab


def white_balance(bgr, roi):
    """roi=(x,y,w,h) 비율 — 회색 카드/흰 종이 영역을 무채색으로 맞춤(그레이 월드)."""
    H, W = bgr.shape[:2]; x, y, w, h = roi
    ref = bgr[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)].reshape(-1, 3).astype(np.float32).mean(0)
    gain = ref.mean() / np.maximum(ref, 1)
    return np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def garment_mask(small, bg_small=None, cfg=DEFAULT):
    """옷 영역 마스크. 배경 사진이 있으면 차이로, 없으면 가운데 사각형으로 GrabCut."""
    h, w = small.shape[:2]
    if bg_small is not None:
        d = np.linalg.norm(to_lab(small) - to_lab(bg_small), axis=2)
        m = (d > cfg['bg_deltaE']).astype(np.uint8)
    else:
        m = np.zeros((h, w), np.uint8); bgd = np.zeros((1, 65), np.float64); fgd = np.zeros((1, 65), np.float64)
        rect = (int(w * .1), int(h * .1), int(w * .8), int(h * .8))
        try:
            cv2.grabCut(small, m, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
            m = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        except cv2.error:
            m[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # 줄무늬처럼 배경과 비슷한 색 띠가 옷을 끊지 않도록 닫기
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:  # 가장 큰 덩어리만 = 옷
        m = (lab_ == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        m = fill_holes(m) if m[0, 0] == 0 else m
    if m.sum() < 0.03 * h * w:  # 실패하면 가운데 60%
        m[:] = 0; m[int(h * .2):int(h * .8), int(w * .2):int(w * .8)] = 1
    return m.astype(bool)


def dE_textile(a, b, cfg=DEFAULT):
    """무늬 판단용 색차: 밝기 차이는 lightness_weight 배만 반영 (CMC l:c=2:1 근사). a,b: (...,3) Lab"""
    d = np.asarray(a, np.float32) - np.asarray(b, np.float32)
    d[..., 0] *= cfg.get('lightness_weight', 0.5)
    return np.linalg.norm(d, axis=-1)


def fill_holes(m):
    """옷 덩어리 안쪽 구멍 메우기 (배경과 비슷한 흰 줄무늬 등이 빠지지 않게)"""
    m = m.astype(np.uint8); h, w = m.shape
    ff = m.copy(); mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)  # 바깥 배경 채움 → 안 채워진 곳 = 구멍
    return m | (1 - ff)


def name_of(lab, cfg):
    L, a, b = [float(v) for v in lab]; C = (a * a + b * b) ** .5; h = (np.degrees(np.arctan2(b, a)) + 360) % 360
    iv = cfg['ivory']
    if L >= iv['min_L'] and C <= iv['max_C'] and iv['h_range'][0] <= h <= iv['h_range'][1]:
        return '흰색·아이보리'
    if C <= cfg['achromatic_chroma'] or (L < cfg.get('dark_L', 18) and C <= cfg.get('dark_max_C', 20)):
        return '흰색·아이보리' if L >= cfg['white_L'] else '검정·진회색' if L < cfg['black_L'] else '회색'
    for n, lo, hi in cfg['hue_bins']:
        if (lo <= h < hi) if lo < hi else (h >= lo or h < hi):
            return n
    return '알수없음'


def classify(bgr, exclude_boxes=(), bg=None, wb_roi=None, cfg=None):
    """반환: dict(group, tone, L, palette=[(이름, 비율, Lab)], mixed, mask_frac)"""
    cfg = cfg or load_config()
    if wb_roi:
        bgr = white_balance(bgr, wb_roi)
    s = 256 / max(bgr.shape[:2]); small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    bg_small = cv2.resize(bg, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA) if bg is not None else None
    m = garment_mask(small, bg_small, cfg)
    for bx in exclude_boxes:  # 얼룩·부자재 박스는 색 계산에서 뺌
        x0, y0, x1, y1 = [int(v * s) for v in bx[:4]]; m[max(0, y0):y1, max(0, x0):x1] = False
    px = to_lab(small)[m]
    if len(px) < 50:
        return dict(group='알수없음', main='알수없음', tone='알수없음', L=0.0, pattern_frac=0.0, palette=[], mixed=False, mask_frac=0.0, mask=m, scale=s)
    if len(px) > 6000:
        px = px[np.random.default_rng(0).choice(len(px), 6000, replace=False)]
    k = min(cfg['k'], len(px))
    _, lab_, cen = cv2.kmeans(px.astype(np.float32), k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    wts = np.bincount(lab_.ravel(), minlength=k) / len(lab_)
    # 같은 이름으로 분류되는 군집은 합침
    groups = {}
    for c, w_ in zip(cen, wts):
        n = name_of(c, cfg); g = groups.setdefault(n, [0.0, np.zeros(3)]); g[1] = (g[1] * g[0] + c * w_) / (g[0] + w_); g[0] += w_
    pal = sorted(((n, float(w_), v) for n, (w_, v) in groups.items()), key=lambda t: -t[1])
    main_name, main_w, main_lab = pal[0]
    mx = cfg['mixed']; far = [p for p in pal[1:] if dE_textile(p[2], main_lab, cfg) > mx['min_deltaE']]
    mixed = bool(far) and (far[0][1] >= mx['second_weight'] or main_w < mx.get('main_weight_below', 0))
    allpx = to_lab(small)[m]; pattern_frac = float((dE_textile(allpx, main_lab, cfg) > 18).mean())
    L = float(main_lab[0]); hi, lo = cfg['tone_cuts']
    tone = '밝음' if L >= hi else '어두움' if L < lo else '중간'
    return dict(group='혼합·무늬' if mixed else main_name, main=main_name, tone=tone, L=L, pattern_frac=pattern_frac,
                palette=[(n, round(w_, 2), [round(float(x), 1) for x in v]) for n, w_, v in pal],
                mixed=bool(mixed), mask_frac=float(m.mean()), mask=m, scale=s)


def draw_palette(img, res, xy=(20, 120), size=40):
    x, y = xy
    for n, w_, lab in res.get('palette', [])[:4]:
        L, a, b = lab; px = np.array([[[L * 255 / 100, a + 128, b + 128]]], np.uint8)
        bgr = tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])
        cv2.rectangle(img, (x, y), (x + int(size * 3 * w_) + 6, y + size), bgr, -1); cv2.rectangle(img, (x, y), (x + int(size * 3 * w_) + 6, y + size), (255, 255, 255), 1)
        x += int(size * 3 * w_) + 12
    return img


if __name__ == '__main__':
    cfg = load_config()
    for p in sys.argv[1:]:
        im = cv2.imread(p)
        if im is None:
            print(p, '읽기 실패'); continue
        r = classify(im, cfg=cfg)
        print(f"{p}: {r['group']} / {r['tone']} (L*={r['L']:.0f}, 옷 영역 {r['mask_frac']:.0%})  팔레트={[(n, w) for n, w, _ in r['palette']]}")
        vis = im.copy(); m = cv2.resize(r['mask'].astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        vis[m == 0] = (vis[m == 0] * 0.3).astype(np.uint8)
        draw_palette(vis, r, (20, 20), max(30, im.shape[0] // 15))
        cv2.imwrite(os.path.splitext(p)[0] + '_color.jpg', vis)
