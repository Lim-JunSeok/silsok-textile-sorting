"""USB 현미경 실시간 재질 판정 — 3클래스(면 / 단일 합성 / 혼방), 스와치 학습 모델용 (2026-12-09)
- 화면에 실시간 확률이 뜸.  S/스페이스 = 촬영(그 옷의 누적 평균 갱신)   N = 다음 옷   Q = 끄기
- 옷 한 벌당 5곳 이상, 스와치 찍을 때와 같은 거치대 높이로 원단에 대고 찍기
- 시작할 때 옷 정보를 물어봄(정답·조직·메모) → 엔터만 치면 건너뜀
- 결과: captures_micro/garment/  +  micro_garment_test3.csv
사용: python3 micro_test3.py --cam 0 [--weights 모델1+모델2,모델3] [--th 0.6] [--start 1]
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
a = P.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'captures_micro', 'garment'); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(HERE, 'micro_garment_test3.csv')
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
if new: W.writerow(['time', 'garment', 'true', 'structure', 'memo', 'shot', 'file', 'sharp', 'model'] + C + ['shot_pred', 'garment_avg_pred', 'garment_avg_conf', 'decision'])
g, shots, i, live, fails = a.start, [], 0, np.zeros((len(MG), 3)), 0
true, struct, memo = ask(g)
print('S=촬영, N=다음 옷, Q=끄기 (영문 입력 상태에서, 영상 창을 클릭한 뒤 누르기)')
while True:
    ok, f = cap.read()
    if not ok:
        fails += 1
        if fails > 60: print('프레임 읽기 실패 (연결 확인)'); break
        time.sleep(0.03); continue
    fails = 0
    sharp = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    if i % 5 == 0: live = predict(f)
    i += 1
    v = cv2.resize(f, (1280, 960))
    def txt(s, y, col, sc=1.0):
        cv2.putText(v, s, (15, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 5); cv2.putText(v, s, (15, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2)
    txt(f'G{g:03d}  shots {len(shots)}  sharp {sharp:.0f}' + (f'  TRUE {EN[true]}' if true else ''), 40, (255, 255, 255))
    for j, t in enumerate(TAG):
        y0 = 85 + 90 * j; lv = live[j]
        txt(f'[{t}] LIVE: ' + '  '.join(f'{EN[C[k]]} {lv[k]:.2f}' for k in np.argsort(-lv)), y0, (0, 255, 255), 0.85)
        if shots:
            avg = np.mean(shots, 0)[j]; k = int(avg.argmax())
            txt(f'[{t}] GARMENT AVG ({len(shots)}): {EN[C[k]]} {avg[k]:.2f}' + ('  -> WORKER' if avg[k] < a.th else ''), y0 + 42, (0, 255, 0), 0.95)
    txt('S/SPACE: shot   N: next garment   Q: quit', 940, (255, 255, 255), 0.9)
    cv2.imshow('SILSOK MICRO TEST 3', v)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), ord('Q'), 27): break
    if key in (ord('n'), ord('N')):
        g += 1; shots = []
        cv2.destroyAllWindows(); [cv2.waitKey(1) for _ in range(5)]   # 질문하는 동안 영상 창을 닫아 둠 (맥에서 창이 멈춰 강제 종료되는 문제 방지)
        true, struct, memo = ask(g)
    if key in (ord('s'), ord('S'), ord(' ')):
        P_ = predict(f); shots.append(P_); AV = np.mean(shots, 0)
        fn = os.path.join(OUT, f'G{g:03d}_{len(shots)}_{time.strftime("%Y%m%d_%H%M%S")}.png'); cv2.imwrite(fn, f)
        for j, t in enumerate(TAG):
            p, avg = P_[j], AV[j]; k = int(avg.argmax()); dec = C[k] if avg[k] >= a.th else 'worker'
            W.writerow([time.strftime('%F %T'), f'G{g:03d}', true, struct, memo, len(shots), os.path.basename(fn), round(sharp), t] + [round(float(x), 3) for x in p]
                       + [C[int(p.argmax())], C[k], round(float(avg[k]), 3), dec])
            print(f'[G{g:03d} #{len(shots)}] [{t}] 이번: {KO[C[int(p.argmax())]]} {p.max():.2f} | 옷 평균: {KO[C[k]]} {avg[k]:.2f}' + ('  → 작업자 확인' if dec == 'worker' else '') + (f'  (정답 {KO[true]})' if true else ''))
        logf.flush()
cap.release(); cv2.destroyAllWindows(); logf.close()
