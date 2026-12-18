"""usage: train_parts_ms.py NAME INIT DEVICE [EPOCHS]  (입력 1280, 데이터 parts_fp + 음성 + 축소 사본)"""
import sys
from ultralytics import YOLO
R = '/home/piai/silsok'; name, init, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]); EP = int(sys.argv[4]) if len(sys.argv) > 4 else 50
YOLO(init).train(data=f'{R}/datasets/parts_ms/data.yaml', imgsz=1280, epochs=EP, patience=max(10, EP // 5), batch=4, device=dev, workers=6, seed=0, project=f'{R}/runs', name=name, exist_ok=True, plots=False,
                 scale=0.5, mosaic=1.0, close_mosaic=10, hsv_v=0.4, fliplr=0.5)
