"""usage: train_stain_26.py NAME DATA_DIR DEVICE  (YOLO26s, 1024, 최대 100회, 12회 제자리면 중단)"""
import sys
from ultralytics import YOLO
R = '/home/piai/silsok'; name, data, dev = sys.argv[1], sys.argv[2], int(sys.argv[3])
YOLO(f'{R}/yolo26s.pt').train(data=f'{R}/datasets/{data}/data.yaml', imgsz=1024, epochs=100, patience=12, batch=8, device=dev, workers=6, seed=0, project=f'{R}/runs', name=name, exist_ok=True, plots=False,
                              scale=0.5, mosaic=1.0, close_mosaic=10, hsv_v=0.4, fliplr=0.5)
