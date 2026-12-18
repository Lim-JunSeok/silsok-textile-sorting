"""현미경을 공통 묶음(분광·유전율과 같은 바깥 5 / 안쪽 3)으로 다시 학습 → 처음 보는 원단 예측(OOF). 2026-12-13
usage: micro_cv2.py DEVICE TAG MODEL JOB [JOB ...]   (2026-12-15: micro_cv.py 사본, 모델만 바꿔 같은 조건으로 비교. 출력 fusion_work/micro_cand/TAG/)     JOB = o{k} | o{k}_i{j} | final
- 스와치만 사용(옷 미사용). 3종(cotton / single_synthetic / blend). 설정은 A 방식과 동일, 30회 고정·마지막 회 가중치(시험 원단으로 고르지 않음)
- o{k}: 바깥 k를 뺀 원단으로 학습 → 바깥 k 예측 / o{k}_i{j}: 바깥 k와 안쪽 j를 뺀 원단으로 학습 → 안쪽 j 예측 / final: 52종 전부(가중치만 저장)
- 조각: datasets/micro_sw3/pool_sw_aug(학습, 사진당 6조각), pool_sw_fix(예측, 사진당 3조각 평균)
출력: fusion_work/micro/{JOB}.csv (sample_id별 확률)"""
import sys, os, glob, shutil, collections, numpy as np, pandas as pd, cv2
R = '/home/piai/silsok'; PKG = f'{R}/_받은자료_1213/multimodal/SILSOK_MULTIMODAL_TRANSFER'; W = f'{R}/fusion_work/micro_cand/' + sys.argv[2]; D = f'{R}/datasets/micro_sw3'
C = ['cotton', 'single_synthetic', 'blend']; MAJ = {'cotton': 'cotton', 'polyester': 'single_synthetic', 'nylon': 'single_synthetic', 'cotton_nylon': 'blend', 'cotton_polyester': 'blend'}
if __name__ == '__main__':
    dev = int(sys.argv[1]); MODEL = sys.argv[3]; jobs = sys.argv[4:]; os.makedirs(W, exist_ok=True)
    L = pd.read_csv(f'{PKG}/10_common/sample_sensor_link_1748.csv', dtype=str, encoding='utf-8-sig'); L = L[L.role == 'cv_swatch']
    F = pd.read_csv(f'{PKG}/30_spectral/silsok-analysis/splits/folds_v1_samples.csv', dtype=str, encoding='utf-8-sig')
    T = L[['sample_id', 'master_id', 'handwritten_no', 'label_minor5']].merge(F.drop(columns=['group_id', 'physical_id']), on='sample_id'); assert len(T) == 1678
    T['cls'] = T.label_minor5.map(MAJ); ic = [c for c in T.columns if c.startswith('inner_') or c == 'outer_fold']; T[ic] = T[ic].astype(int)
    from ultralytics import YOLO
    for job in jobs:
        out = f'{W}/{job}.csv'
        if os.path.exists(out) or (job == 'final' and os.path.exists(f'{W}/final.pt')): print('SKIP', job, flush=True); continue
        if job == 'final': tr = np.ones(len(T), bool); te = np.zeros(len(T), bool)
        elif '_i' in job: k, j = int(job[1]), int(job[4]); col = T[f'inner_fold_outer{k}'].values; tr = (col >= 0) & (col != j); te = col == j
        else: k = int(job[1]); tr = (T.outer_fold != k).values; te = (T.outer_fold == k).values
        assert not set(T.master_id[tr]) & set(T.master_id[te]), '원단이 학습·시험에 겹침'
        d = f'{W}/data_{job}'; shutil.rmtree(d, ignore_errors=True); n = collections.Counter(T.cls[tr]); rep = {c: max(1, round(max(n.values()) / n[c])) for c in n}
        for c in C: os.makedirs(f'{d}/train/{c}'); os.makedirs(f'{d}/val/{c}')
        for i, (h, c) in enumerate(zip(T.handwritten_no[tr], T.cls[tr])):
            for a in range(6):
                for r in range(rep[c]): os.symlink(f'{D}/pool_sw_aug/{h}__a{a}.png', f'{d}/train/{c}/{h}__a{a}' + (f'_rep{r}' if r else '') + '.png')
            if i % 5 == 0: os.symlink(f'{D}/pool_sw_fix/{h}__f1.png', f'{d}/val/{c}/{h}__f1.png')   # 형식상 필요한 val(학습 원단의 일부, 모델 고르기에 안 씀)
        YOLO(MODEL).train(data=d, imgsz=224, epochs=int(os.environ.get('EPOCHS', 30)), patience=100, batch=64, device=dev, workers=2, cache='ram', seed=0, project=W, name=f'run_{job}', exist_ok=True, plots=False, verbose=False,
            scale=0.3, fliplr=0.5, flipud=0.5, hsv_h=0.0, hsv_s=0.0, hsv_v=0.4, erasing=0.2, dropout=0.2, lr0=0.001, optimizer='AdamW', cos_lr=True)
        wp = f'{W}/run_{job}/weights/last.pt'
        if job == 'final': shutil.copy(wp, f'{W}/final.pt')
        else:
            m = YOLO(wp); ix = [[a for a, b in m.names.items() if b == c][0] for c in C]; S = T[te]; rows = []
            ims = [cv2.imread(f'{D}/pool_sw_fix/{h}__f{f}.png') for h in S.handwritten_no for f in range(3)]; pr = []
            for s in range(0, len(ims), 192): pr += [r.probs.data.cpu().numpy()[ix] for r in m.predict(ims[s:s + 192], imgsz=224, verbose=False, device=dev)]
            pr = np.array(pr).reshape(len(S), 3, 3).mean(1)
            o = S[['sample_id', 'master_id', 'outer_fold']].copy(); o['job'] = job; o['y_true'] = S.cls.values
            for a, c in enumerate(C): o[f'p_{c}'] = pr[:, a]
            o.to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out); print(f'DONE {job} n={len(S)} acc={(pr.argmax(1) == S.cls.map(C.index).values).mean():.3f}', flush=True)
        shutil.rmtree(d, ignore_errors=True); shutil.rmtree(f'{W}/run_{job}/weights', ignore_errors=True)
    print('WORKER_DONE', flush=True)
