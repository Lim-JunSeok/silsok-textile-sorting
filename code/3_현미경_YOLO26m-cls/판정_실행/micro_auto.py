"""USB 현미경 + 서보 자동 촬영·판정 (2026-12-10, micro_test3.py 기반 새 파일)
- 스페이스 = 자동 1회: 서보 내림 → 화면이 안정되고 선명해질 때까지 대기 → 촬영·판정 → 서보 올림
- D = 내린 채로 두기(초점 맞출 때)   U = 올리기   T = 5회 반복 시험(sharp 숫자만 출력)
- S = 서보 없이 지금 화면 촬영   N = 다음 옷   Q = 끄기
- 옷 한 벌당 5곳 이상: 스페이스 → 옷을 조금 옮김 → 스페이스 ...
- 시작할 때 옷 정보를 물어봄(정답·조직·메모) → 엔터만 치면 건너뜀
- 결과: captures_micro/garment/  +  micro_garment_test3.csv
사용: python3 micro_auto.py --port /dev/cu.usbmodem1101 --cam 0      (포트 모르면 --list, 서보 없이 화면만 보려면 --port 생략)
      [--sharp-min 0] 이 값보다 흐리면 3초까지 기다렸다가 '작업자 확인'으로 기록
"""
import argparse, os, re, sys, time, csv
import cv2, numpy as np
from ultralytics import YOLO

P = argparse.ArgumentParser()
P.add_argument('--cam', type=int, default=0)
P.add_argument('--weights', default='models/micro_y26m.pt', help='모델 파일. 쉼표로 여러 개 → 첫 번째가 화면 판정(주 모델), 나머지는 비교용으로 같이 기록. +로 묶으면 확률 평균(앙상블)')
P.add_argument('--device', default='')
P.add_argument('--th', type=float, default=0.6, help='옷 평균 확률이 이 값 미만이면 WORKER(작업자 확인)')
P.add_argument('--start', type=int, default=1)
P.add_argument('--port', default='', help='아두이노 포트 (servo_lift.ino 업로드된 보드)')
P.add_argument('--list', action='store_true', help='포트 목록만 보여 주고 끝')
P.add_argument('--sharp-min', type=float, default=0, help='선명도 최소값. 0이면 검사 안 함')
P.add_argument('--settle', type=float, default=0.4, help='내린 뒤 기다리는 시간(초)')
P.add_argument('--angle', type=int, default=0, help='내림 각도. 0이면 아두이노에 저장된 값(50)')
a = P.parse_args()
if a.list:
    import serial.tools.list_ports
    for p_ in serial.tools.list_ports.comports(): print(p_.device, '-', p_.description)
    raise SystemExit


class Lift:
    """서보 승강 (servo_lift.ino: D=내림, U=올림, a45=각도). 포트가 없으면 아무것도 안 함."""
    def __init__(self, port):
        self.s = None
        if not port: print('[알림] --port 없음 → 서보 없이 실행 (S 키로만 촬영)'); return
        import serial
        self.s = serial.Serial(port, 115200, timeout=6); time.sleep(2); self.s.reset_input_buffer()
    def cmd(self, c):
        if not self.s: return 'NO SERVO'
        self.s.reset_input_buffer(); self.s.write(c.encode()); line = self.s.readline().decode(errors='ignore').strip()
        if not line.startswith('OK'): print(f'[경고] 서보 응답 없음: {line!r} (전원·포트 확인)')
        return line
    def down(self): return self.cmd('D')
    def up(self): return self.cmd('U')


lift = Lift(a.port)
if a.angle: print('[알림] 내림 각도 설정:', lift.cmd(f'a{a.angle}\n'))
lift.up()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'captures_micro', 'auto'); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(HERE, 'micro_auto.csv')
GRP = [[w if os.path.isabs(w) else os.path.join(HERE, w) for w in grp.split('+')] for grp in a.weights.split(',')]
for wp in sum(GRP, []):
    if not os.path.exists(wp): raise SystemExit(f'모델 파일 없음: {wp}')
MG = [[YOLO(wp) for wp in g] for g in GRP]
TAG = [re.sub(r'_f\d+$', '', os.path.basename(g[0])[:-3].replace('micro_sw3_', '').replace('micro_', '')) + (f'x{len(g)}' if len(g) > 1 else '') for g in GRP]
import torch
DEV = a.device or (0 if torch.cuda.is_available() else 'mps' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'cpu')
print(f'[알림] 연산 장치: {DEV}, 모델: {TAG} (첫 번째가 주 모델)')
C = ['cotton', 'synthetic', 'blend']; IDXG = [[[[k for k, v in m.names.items() if v in (c, 'single_' + c)][0] for c in C] for m in g] for g in MG]
EN = {'cotton': 'COTTON', 'synthetic': 'SYNTH', 'blend': 'BLEND'}; KO = {'cotton': '면', 'synthetic': '단일 합성', 'blend': '혼방'}


def predict(f):
    """학습과 같은 방식: 흑백, 336 정사각 3조각(가로 3위치) → 224 → 확률 평균"""
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); h, w = g.shape; s = 336; y = (h - s) // 2
    crops = [cv2.cvtColor(cv2.resize(g[y:y + s, x:x + s], (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR) for x in (40, (w - s) // 2, w - s - 40)]
    return np.array([np.mean([[r.probs.data.cpu().numpy()[ix] for r in m.predict(crops, imgsz=224, verbose=False, device=DEV)] for m, ix in zip(g, ixs)], (0, 1)) for g, ixs in zip(MG, IDXG)])  # (모델 수, 3)


def ask(g):
    print(f'\n--- 옷 G{g:03d} --- (모르면 엔터)')
    t = input('  정답 [1=면  2=단일 합성  3=혼방]: ').strip(); k = input('  조직 [1=직물(셔츠류)  2=편물(티셔츠류)]: ').strip(); memo = input('  메모(성분표 그대로, 예: 면60 폴리40): ').strip()
    return {'1': 'cotton', '2': 'synthetic', '3': 'blend'}.get(t, ''), {'1': 'woven', '2': 'knit'}.get(k, ''), memo


cap = cv2.VideoCapture(a.cam, cv2.CAP_V4L2) if sys.platform.startswith('linux') else cv2.VideoCapture(a.cam)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); cap.set(3, 640); cap.set(4, 480)
if not cap.isOpened(): raise SystemExit(f'현미경 {a.cam} 열기 실패 → --cam 1 로 다시 (맥: 시스템 설정 > 개인정보 보호 > 카메라 허용)')
new = not os.path.exists(LOG)
logf = open(LOG, 'a', newline='', encoding='utf-8-sig'); W = csv.writer(logf)
if new: W.writerow(['time', 'garment', 'true', 'structure', 'memo', 'shot', 'file', 'sharp', 'wait_s', 'mode', 'model'] + C + ['shot_pred', 'garment_avg_pred', 'garment_avg_conf', 'decision'])
SH = lambda f: cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
g, shots, i, live, fails, state = a.start, [], 0, np.zeros((len(MG), 3)), 0, 'UP'
true, struct, memo = ask(g)


def show(f, sharp, msg=''):
    v = cv2.resize(f, (1280, 960))
    def txt(s, y, col, sc=1.0):
        cv2.putText(v, s, (15, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 5); cv2.putText(v, s, (15, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2)
    txt(f'G{g:03d}  shots {len(shots)}  sharp {sharp:.0f}  servo {state}' + (f'  TRUE {EN[true]}' if true else ''), 40, (255, 255, 255))
    for j, t in enumerate(TAG):
        y0 = 85 + 90 * j; lv = live[j]
        txt(f'[{t}] LIVE: ' + '  '.join(f'{EN[C[k]]} {lv[k]:.2f}' for k in np.argsort(-lv)), y0, (0, 255, 255), 0.85)
        if shots:
            avg = np.mean(shots, 0)[j]; k = int(avg.argmax())
            txt(f'[{t}] GARMENT AVG ({len(shots)}): {EN[C[k]]} {avg[k]:.2f}' + ('  -> WORKER' if avg[k] < a.th else ''), y0 + 42, (0, 255, 0), 0.95)
    if msg: txt(msg, 880, (0, 200, 255), 1.1)
    txt('SPACE: auto   D: down   U: up   T: test x5   S: shot   N: next   Q: quit', 940, (255, 255, 255), 0.8)
    cv2.imshow('SILSOK MICRO AUTO', v); return cv2.waitKey(1) & 0xFF


def grab(n=1):
    f = None
    for _ in range(n):
        ok, x = cap.read()
        if ok: f = x
    return f


def lower_and_wait():
    """내림 → settle 대기 → sharp 가 안정(최근 5장 변화 8% 이내)되고 sharp-min 이상일 때까지 최대 3초. (프레임, sharp, 걸린 시간, 흐림 여부)"""
    global state
    state = 'DOWN'; lift.down(); grab(6); t0 = time.time(); hist = []; f = None
    while time.time() - t0 < a.settle:
        x = grab()
        if x is not None: f = x
    while True:
        x = grab()
        if x is None: continue
        f = x; s = SH(f); hist.append(s); show(f, s, 'MEASURING...')
        stable = len(hist) >= 5 and (max(hist[-5:]) - min(hist[-5:])) <= 0.08 * max(hist[-5:]) + 1
        el = time.time() - t0
        if stable and s >= a.sharp_min: return f, s, el, False
        if el > 3.0: return f, s, el, s < a.sharp_min


def record(f, sharp, wait, mode, blurry=False):
    P_ = predict(f); shots.append(P_); AV = np.mean(shots, 0)
    fn = os.path.join(OUT, f'G{g:03d}_{len(shots)}_{time.strftime("%Y%m%d_%H%M%S")}.png'); cv2.imwrite(fn, f)
    for j, t in enumerate(TAG):
        p, avg = P_[j], AV[j]; k = int(avg.argmax()); dec = 'worker' if (blurry or avg[k] < a.th) else C[k]
        W.writerow([time.strftime('%F %T'), f'G{g:03d}', true, struct, memo, len(shots), os.path.basename(fn), round(sharp), round(wait, 2), mode, t] + [round(float(x), 3) for x in p]
                   + [C[int(p.argmax())], C[k], round(float(avg[k]), 3), dec])
        print(f'[G{g:03d} #{len(shots)}] sharp {sharp:.0f} [{t}] 이번: {KO[C[int(p.argmax())]]} {p.max():.2f} | 옷 평균: {KO[C[k]]} {avg[k]:.2f}' + ('  → 작업자 확인' + (' (흐림)' if blurry else '') if dec == 'worker' else '') + (f'  (정답 {KO[true]})' if true else ''))
    logf.flush()


print('스페이스=자동 1회, D=내림 유지, U=올림, T=5회 반복 시험, S=그냥 촬영, N=다음 옷, Q=끄기 (영문 입력 상태에서 영상 창을 클릭한 뒤)')
while True:
    f = grab()
    if f is None:
        fails += 1
        if fails > 60: print('프레임 읽기 실패 (연결 확인)'); break
        time.sleep(0.03); continue
    fails = 0; sharp = SH(f)
    if i % 5 == 0: live = predict(f)
    i += 1
    key = show(f, sharp)
    if key in (ord('q'), ord('Q'), 27): break
    if key in (ord('d'), ord('D')): state = 'DOWN'; lift.down(); grab(6)
    if key in (ord('u'), ord('U')): state = 'UP'; lift.up(); grab(6)
    if key in (ord('t'), ord('T')):
        vals = []
        for r in range(5):
            f2, s2, w2, _ = lower_and_wait(); vals.append(s2); print(f'  반복 {r + 1}/5: sharp {s2:.0f} (대기 {w2:.1f}초)'); state = 'UP'; lift.up(); grab(6); time.sleep(0.5)
        print(f'  → sharp 최소 {min(vals):.0f} / 최대 {max(vals):.0f} / 평균 {np.mean(vals):.0f}  (최소가 평균의 80% 이상이면 안정적)')
    if key == ord(' '):
        f2, s2, w2, bl = lower_and_wait(); record(f2, s2, w2, 'auto', bl); state = 'UP'; lift.up(); grab(6)
    if key in (ord('s'), ord('S')): record(f, sharp, 0, 'manual')
    if key in (ord('n'), ord('N')):
        g += 1; shots = []
        cv2.destroyAllWindows(); [cv2.waitKey(1) for _ in range(5)]
        true, struct, memo = ask(g)
lift.up(); cap.release(); cv2.destroyAllWindows(); logf.close()
