"""usage: train_button_ms.py NAME INIT_WEIGHTS DEVICE  (button_v1 과 같은 설정, 데이터만 button_ms 추가)"""
import sys
from ultralytics import YOLO, RTDETR
R = '/home/piai/silsok'; name, init, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]); EP = int(sys.argv[4]) if len(sys.argv) > 4 else 60
M = (RTDETR if 'rtdetr' in init else YOLO)(init if init.startswith('/') else init)
M.train(data=f'{R}/datasets/button_ms/data.yaml', imgsz=640, epochs=EP, patience=max(12, EP // 6), batch=16, device=dev, workers=6, seed=0, project=f'{R}/runs', name=name, exist_ok=True, plots=False,
        scale=0.5, mosaic=1.0, close_mosaic=10, hsv_v=0.4, fliplr=0.5, flipud=0.5)
