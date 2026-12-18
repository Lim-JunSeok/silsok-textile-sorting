"""SILSOK CV 판정 데모: 웹캠 → 오염(stain.pt) · 부자재(parts.pt) · 색상 → 판정 규칙 → 화면 표시·녹화.

사용법:
    python main.py                      # 기본 캠(0)
    python main.py --cam 1 --record     # 캠 번호 지정, 녹화
    python main.py --save-dir shots     # 판정할 때 찍은 프레임 저장 (나중에 파인튜닝용)

자동: 옷을 보여주고 움직임이 멈추면(0.8초) 자동 판정, 옷이 바뀌면 다시 판정 (--manual 이면 끔)
키:  SPACE = 수동 재판정(5장 연속, 3장 이상 같으면 확정) · B = 빈 컨베이어를 배경으로 저장(색 분류 정확도↑) · R = 녹화 토글 · Q/ESC = 종료
"""
import argparse, os, time, collections, json
import cv2, numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
P = argparse.ArgumentParser()
P.add_argument('--cam', type=int, default=0)
P.add_argument('--stain', default=os.path.join(HERE, 'models/stain.pt'))
P.add_argument('--parts', default=os.path.join(HERE, 'models/parts.pt'))
_th=os.path.join(HERE,'models/stain_threshold.txt')
P.add_argument('--stain-conf', type=float, default=float(open(_th).read()) if os.path.exists(_th) else 0.25,
               help='기본값: 야간 평가에서 val로 고른 기준(models/stain_threshold.txt)')
_pcf=os.path.join(HERE,'models/parts_config.json')
_pth=__import__('json').load(open(_pcf)).get('threshold',0.35) if os.path.exists(_pcf) else 0.35
P.add_argument('--parts-conf', type=float, default=_pth, help='기본값: 옷 단위 평가에서 고른 기준(models/parts_config.json)')
_bcf=os.path.join(HERE,'models/button_config.json')
P.add_argument('--button', default=os.path.join(HERE, 'models/button.pt'))
P.add_argument('--button-conf', type=float, default=__import__('json').load(open(_bcf)).get('threshold',0.15) if os.path.exists(_bcf) else 0.15,
               help='단추 판정 기준(models/button_config.json)')
P.add_argument('--imgsz', type=int, default=1024)
P.add_argument('--n-shots', type=int, default=5)
P.add_argument('--need', type=int, default=3, help='확정에 필요한 같은 판정 수')
P.add_argument('--pattern-frac', type=float, default=0.15, help='무늬 판단: 대표색과 ΔE>18 픽셀 비율 기준')
P.add_argument('--bright-cuts', default='70,40', help='밝기(L*) 구간 경계: 밝음>=70, 어두움<40 (팀 확정 전 임시값)')
P.add_argument('--wb-roi', default='', help='화이트밸런스용 회색카드/흰종이 위치 x,y,w,h (화면 비율, 예: 0.9,0.05,0.08,0.1)')
P.add_argument('--device', default='', help='연산 장치(기본 자동: NVIDIA GPU→0, 맥→mps, 그 외 cpu)')
P.add_argument('--manual', action='store_true', help='자동 판정 끄기 (SPACE로만 판정)')
P.add_argument('--still-sec', type=float, default=0.8, help='움직임이 이 시간(초) 멈추면 자동 판정')
P.add_argument('--motion-th', type=float, default=0.01, help='프레임 사이 달라진 픽셀이 이 비율 미만이면 정지로 봄')
P.add_argument('--change-th', type=float, default=0.10, help='이전 판정 장면과 달라진 픽셀이 이 비율 넘으면 새 옷으로 봄')
P.add_argument('--empty-th', type=float, default=0.03, help='배경(B키)과 달라진 픽셀이 이 비율 미만이면 옷 없음')
P.add_argument('--fast', action='store_true', help='CPU용 빠른 모드: 부자재 TTA 끔, 이미지 크기 640, 3장 중 2장 일치로 확정')
P.add_argument('--record', action='store_true')
P.add_argument('--save-dir', default=os.path.join(HERE, 'captures'), help='판정에 쓴 사진 저장 폴더 (파인튜닝 데이터로 활용, 끄려면 --save-dir "")')
P.add_argument('--width', type=int, default=1920)
P.add_argument('--height', type=int, default=1080)
args = P.parse_args()
if args.fast:
    args.imgsz, args.n_shots, args.need = 640, 3, 2
PARTS_SZ = 640 if args.fast else 1280

# ---------- 모델 ----------
import torch
DEVICE = args.device or (0 if torch.cuda.is_available() else 'mps' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'cpu')
print(f'[알림] 연산 장치: {DEVICE}')
for _n, _p in [('얼룩', args.stain), ('부자재', args.parts), ('버튼', args.button)]:
    if not os.path.exists(_p): print(f'[경고] {_n} 모델 없음: {_p}  → 이 항목은 항상 0으로 나옴 (models 폴더 확인)')
stain_model = YOLO(args.stain)
parts_model = YOLO(args.parts) if os.path.exists(args.parts) else None
button_model = YOLO(args.button) if os.path.exists(args.button) else None
print(f'[알림] 단추 모델: {"사용" if button_model else "없음(단추 판단 생략)"}')


def detect_buttons(frame):
    """단추는 작아서 화면을 겹치는 조각(빠른 모드 2x2, 기본 3x2)으로 나눠 확대 검사 후 NMS."""
    import torch, torchvision
    H, W = frame.shape[:2]; nx, ny = (2, 2) if args.fast else (3, 2)
    tw, th = int(W / nx * 1.3), int(H / ny * 1.3); boxes = []
    tiles = [(min(int(i * (W - tw) / max(1, nx - 1)), W - tw), min(int(j * (H - th) / max(1, ny - 1)), H - th)) for j in range(ny) for i in range(nx)]
    res = button_model.predict([frame[y:y + th, x:x + tw] for x, y in tiles], imgsz=640, conf=args.button_conf, verbose=False, device=DEVICE)
    for (x0, y0), q in zip(tiles, res):
        for b, s_ in zip(q.boxes.xyxy.cpu().numpy(), q.boxes.conf.cpu().numpy()):
            boxes.append((b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, float(s_)))
    if boxes:
        keep = torchvision.ops.nms(torch.tensor([b[:4] for b in boxes], dtype=torch.float32), torch.tensor([b[4] for b in boxes]), 0.4).numpy()
        boxes = [boxes[i] for i in keep]
    return [list(b[:4]) for b in boxes]
_pc = os.path.join(HERE, 'models/parts_config.json')
PARTS_MODE = __import__('json').load(open(_pc)).get('mode', 'plain') if os.path.exists(_pc) else 'plain'
PARTS_TTA = (not args.fast) and bool(__import__('json').load(open(_pc)).get('tta', False)) if os.path.exists(_pc) else False
print(f'[알림] 부자재 판정 방식: {PARTS_MODE}')
if parts_model is None:
    print(f'[알림] {args.parts} 없음 → 부자재 판단 생략')

# ---------- 색 분류 (color_sort.py: 옷 영역 → 대표색 → 색 계열 9종 + 혼합·무늬, 밝기 3단계) ----------
import color_sort
COLOR_CFG = color_sort.load_config()
COLOR_CFG['tone_cuts'] = [float(v) for v in args.bright_cuts.split(',')]
WB_ROI = tuple(float(v) for v in args.wb_roi.split(',')) if args.wb_roi else None
BG_PATH = os.path.join(HERE, 'models/background.png')
BG = cv2.imread(BG_PATH) if os.path.exists(BG_PATH) else None
CALIB_PATH = os.path.join(HERE, 'models/color_calib.json')
GAIN = np.array(json.load(open(CALIB_PATH))['gain_bgr'], np.float32) if os.path.exists(CALIB_PATH) else None
print(f"[알림] 흰색 기준: {'적용 ' + str(np.round(GAIN, 2).tolist()) if GAIN is not None else '없음 (흰 옷/흰 종이를 화면 가운데 두고 W키)'}")


def calibrate_white(frame, target=235):
    """화면 가운데 30% 영역(흰 종이·흰 옷)을 흰색(약 L*92)으로 맞추는 채널별 배율 계산·저장."""
    global GAIN
    H, W = frame.shape[:2]; c = frame[int(H*.35):int(H*.65), int(W*.35):int(W*.65)].reshape(-1, 3).astype(np.float32)
    med = np.median(c, 0); GAIN = np.clip(target / np.maximum(med, 1), 0.5, 3.0)
    json.dump({'gain_bgr': GAIN.tolist(), 'ref_bgr': med.tolist(), 'time': time.strftime('%Y-%m-%d %H:%M:%S')}, open(CALIB_PATH, 'w'))
    print(f'[알림] 흰색 기준 저장: 가운데 평균 {med.round().tolist()} → 배율 {GAIN.round(2).tolist()}')


def apply_gain(frame):
    return frame if GAIN is None else np.clip(frame.astype(np.float32) * GAIN, 0, 255).astype(np.uint8)


print(f"[알림] 색 분류: 배경 사진 {'사용' if BG is not None else '없음(B키로 빈 컨베이어 촬영 권장)'}, 화이트밸런스 영역 {WB_ROI or '미사용'}")


def analyze_color(frame, boxes):
    """옷 영역의 색 계열·밝기·무늬지표 (얼룩·부자재 박스는 제외)."""
    bg = BG if BG is not None and BG.shape[:2] == frame.shape[:2] else None
    return color_sort.classify(apply_gain(frame), exclude_boxes=boxes, bg=bg, wb_roi=WB_ROI, cfg=COLOR_CFG)


def detect_parts(frame):
    """plain: 사진 전체 1회. hybrid/tiled: 4조각 추가 (hybrid는 지퍼 제외 클래스만 조각 결과 사용) + NMS."""
    import torch, torchvision
    boxes = []
    def run(img, x0=0, y0=0, only_small=False):
        q = parts_model.predict(img, imgsz=PARTS_SZ, conf=args.parts_conf, verbose=False, augment=PARTS_TTA, device=DEVICE)[0]
        for b, c, s_ in zip(q.boxes.xyxy.cpu().numpy(), q.boxes.cls.cpu().numpy(), q.boxes.conf.cpu().numpy()):
            if only_small and q.names[int(c)] == 'zipper':
                continue
            boxes.append((b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, float(s_), int(c)))
    run(frame)
    if PARTS_MODE in ('tiled', 'hybrid'):
        H, W = frame.shape[:2]; th, tw = int(H * .6), int(W * .6)
        for y0 in (0, H - th):
            for x0 in (0, W - tw):
                run(frame[y0:y0 + th, x0:x0 + tw], x0, y0, only_small=(PARTS_MODE == 'hybrid'))
        if boxes:
            bt = torch.tensor([b[:4] for b in boxes], dtype=torch.float32)
            keep = torchvision.ops.batched_nms(bt, torch.tensor([b[4] for b in boxes]), torch.tensor([b[5] for b in boxes]), 0.5).numpy()
            boxes = [boxes[i] for i in keep]
    pb, pn = [list(b[:4]) for b in boxes], [parts_model.names[b[5]] for b in boxes]
    if button_model is not None:
        bb = detect_buttons(frame); pb += bb; pn += ['button'] * len(bb)
    return pb, pn


def judge_one(frame):
    r = stain_model.predict(frame, imgsz=args.imgsz, conf=args.stain_conf, verbose=False, device=DEVICE)[0]
    stains = r.boxes.xyxy.cpu().numpy().tolist() if len(r.boxes) else []
    stain_conf = r.boxes.conf.cpu().numpy().tolist() if len(r.boxes) else []
    parts, part_names = [], []
    if parts_model is not None:
        parts, part_names = detect_parts(frame)
    col = analyze_color(frame, stains + parts)
    color, pattern_frac, bright = col['group'], col['pattern_frac'], (col['tone'], col['L'])
    # ---- 판정 규칙: 부자재·오염 둘 다 없으면 다음 공정 (무늬가 심하면 얼룩 판정을 믿기 어려워 보류) ----
    patterned = pattern_frac >= args.pattern_frac and col['mixed']
    if stains and not patterned:
        label = '오염'
    elif parts:  # 부자재는 무늬와 상관없이 판정 (단추·지퍼 검출은 무늬 영향이 적음)
        label = '부자재 제거 후 재활용'
    elif patterned:  # 무늬 옷은 얼룩 판정을 믿기 어려워 보류
        label = '보류(무늬)'
    else:
        label = '다음 공정'
    return dict(label=label, stains=stains, stain_conf=stain_conf, parts=parts, part_names=part_names,
                color=color, pattern_frac=pattern_frac, bright=bright, palette=col['palette'])


# ---------- 화면 ----------
try:
    from PIL import ImageFont, Image, ImageDraw
    _font_path = next((p for p in ['/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf',
                                   '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
                                   'C:/Windows/Fonts/malgun.ttf', '/System/Library/Fonts/AppleSDGothicNeo.ttc']
                       if os.path.exists(p)), None)
except ImportError:
    _font_path = None


def put_text(img, text, xy, size=32, color=(255, 255, 255)):
    if _font_path is None:  # 한글 폰트 없으면 OpenCV 기본(한글 깨짐)
        cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size / 32, color[::-1], 2); return img
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
    d.text(xy, text, font=ImageFont.truetype(_font_path, size), fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


LABEL_COLOR = {'오염': (255, 60, 60), '부자재 제거 후 재활용': (255, 200, 0), '다음 공정': (60, 220, 60),
               '보류': (200, 200, 200), '보류(무늬)': (200, 200, 200)}


def draw(frame, res, final=None):
    out = frame.copy()
    if res:
        for b in res['stains']:
            cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (60, 60, 255), 3)
        for b, n in zip(res['parts'], res['part_names']):
            cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 255), 3)
            out = put_text(out, n, (int(b[0]), max(0, int(b[1]) - 30)), 24, (255, 200, 0))
        out = put_text(out, f"색: {res['color']}  밝기: {res['bright'][0]}(L={res['bright'][1]:.0f})  무늬지표: {res['pattern_frac']:.2f}  얼룩: {len(res['stains'])}  부자재: {len(res['parts'])}",
                       (20, 20), 28)
        color_sort.draw_palette(out, res, (20, 140), 36)
    if final:
        out = put_text(out, f'판정: {final}', (20, 70), 56, LABEL_COLOR.get(final, (255, 255, 255)))
    out = put_text(out, '자동 판정 · SPACE 다시판정 · B 배경저장 · R 녹화 · Q 종료', (20, out.shape[0] - 50), 24, (220, 220, 220))
    return out


def _small(f):
    return cv2.GaussianBlur(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)


def _diff(a, b, t):
    """두 장면에서 색이 t 이상 달라진 픽셀 비율 (0~1)"""
    return float((np.abs(a - b).max(2) > t).mean())


def main():
    """자동 판정: 화면 움직임이 멈추고(옷을 올려놓음) 이전 판정 장면과 달라지면 자동으로 판정. SPACE = 수동 재판정."""
    global BG, GAIN
    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f'캠 {args.cam} 열기 실패')
    print(f'[알림] 카메라 {args.cam} 실제 해상도: {int(cap.get(3))}x{int(cap.get(4))}, 연산 장치: {DEVICE}')
    writer, recording = None, args.record
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    last_res, final, log = None, None, open(os.path.join(HERE, 'judge_log.csv'), 'a', encoding='utf-8')
    prev, still_since, judged, status = None, None, None, ''
    bg_small = _small(BG) if BG is not None else None

    def do_judge():
        nonlocal last_res, final
        results = []
        for i in range(args.n_shots):
            ok, f = cap.read()
            if not ok: break
            res = judge_one(f); results.append(res)
            if args.save_dir:
                cv2.imwrite(os.path.join(args.save_dir, time.strftime('%Y%m%d_%H%M%S') + f'_{i}.jpg'), f)
            if recording and writer is not None:
                writer.write(draw(f, res, None))
        if not results: return
        votes = collections.Counter(r['label'] for r in results)
        top, n = votes.most_common(1)[0]
        final = top if n >= args.need else '보류'
        last_res = next(r for r in results if r['label'] == top)
        print(f'[판정] {final}  투표={dict(votes)}  색={last_res["color"]}  밝기={last_res["bright"][0]}  부자재={last_res["part_names"]}')
        log.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")},{final},"{dict(votes)}",{last_res["color"]},{last_res["bright"][0]},{last_res["bright"][1]:.1f},{"|".join(last_res["part_names"])}\n'); log.flush()

    while True:
        ok, frame = cap.read()
        if not ok:
            print('프레임 읽기 실패'); break
        # ---- 자동 판정 트리거 ----
        sm = _small(frame); now = time.time()
        motion = _diff(sm, prev, 20) if prev is not None else 1.0; prev = sm
        still_since = (still_since or now) if motion < args.motion_th else None
        empty = bg_small is not None and _diff(sm, bg_small, 30) < args.empty_th
        changed = judged is None or _diff(sm, judged, 30) > args.change_th
        if empty:
            if final is not None: final, last_res = None, None
            judged, status = None, '옷을 올려주세요'
        elif changed and final is not None and motion >= args.motion_th:
            final, last_res = None, None   # 새 옷이 들어오는 중 → 이전 결과 지움
        if not args.manual and not empty and changed and still_since and now - still_since >= args.still_sec:
            status = '판정 중...'; cv2.imshow('SILSOK CV', put_text(draw(frame, last_res, final), '판정 중...', (20, 70), 56, (255, 255, 0))); cv2.waitKey(1)
            do_judge(); judged = _small(frame); status = ''
        elif not empty and changed and final is None:
            status = '움직임이 멈추면 자동 판정' if not args.manual else 'SPACE로 판정'
        view = draw(frame, last_res, final)
        if status and final is None:
            view = put_text(view, status, (20, 70), 40, (200, 200, 200))
        if recording:
            if writer is None:
                h, w = view.shape[:2]
                writer = cv2.VideoWriter(time.strftime(os.path.join(HERE, 'rec_%Y%m%d_%H%M%S.mp4')),
                                         cv2.VideoWriter_fourcc(*'mp4v'), 20, (w, h))
            writer.write(view)
            cv2.circle(view, (view.shape[1] - 40, 40), 15, (0, 0, 255), -1)
        cv2.imshow('SILSOK CV', view)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break
        if k == ord('b'):  # 빈 컨베이어를 찍어 배경으로 저장 → 옷 영역을 정확히 잘라내고, 옷이 없으면 판정 안 함
            BG = frame.copy(); cv2.imwrite(BG_PATH, BG); bg_small = _small(BG); print(f'[알림] 배경 저장: {BG_PATH}')
        if k in (ord('w'), ord('W')):  # 흰 종이/흰 옷을 화면 가운데에 두고 누르면 흰색 기준 저장 (조명 바뀌면 다시)
            calibrate_white(frame); final, last_res, judged = None, None, None
        if k in (ord('e'), ord('E')):  # 흰색 기준 지우기
            GAIN = None
            if os.path.exists(CALIB_PATH): os.remove(CALIB_PATH)
            print('[알림] 흰색 기준 삭제'); final, last_res, judged = None, None, None
        if k == ord('r'):
            recording = not recording
            if not recording and writer is not None:
                writer.release(); writer = None
        if k == ord(' '):
            do_judge(); judged = _small(frame)
    cap.release(); log.close()
    if writer is not None: writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
