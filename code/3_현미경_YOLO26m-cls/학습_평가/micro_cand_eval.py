"""현미경 후보 모델 비교(같은 바깥 5묶음, 처음 보는 원단 예측). 2026-12-15   usage: micro_cand_eval.py
기준: fusion_work/micro/o{k}.csv (YOLO11s-cls, 지금 Fusion에 쓰는 것) / 후보: fusion_work/micro_cand/TAG/o{k}.csv ('_'로 시작하는 폴더는 시험용이라 제외)
출력: 화면 + fusion_work/micro_cand/summary.csv. 스와치 단위 Accuracy · Macro F1 · 소재별 Recall, 원단 단위(원단별 다수 예측이 정답인 원단 수).
주의: 묶음이 5개 다 끝나지 않은 후보는 folds 열로 구분(기준과 직접 비교 불가)."""
import glob, os, numpy as np, pandas as pd
R = '/home/piai/silsok/fusion_work'; C = ['cotton', 'single_synthetic', 'blend']; rows = []
for tag, d in [('yolo11s-cls (기준)', f'{R}/micro')] + [(os.path.basename(p), p) for p in sorted(glob.glob(f'{R}/micro_cand/[!_]*')) if os.path.isdir(p)]:
    fs = [f'{d}/o{k}.csv' for k in range(5) if os.path.exists(f'{d}/o{k}.csv')]
    if not fs: continue
    T = pd.concat([pd.read_csv(f, dtype={'sample_id': str, 'master_id': str}) for f in fs]); y = T.y_true.map(C.index).values; p = T[[f'p_{c}' for c in C]].values.argmax(1)
    rec = [(p[y == i] == i).mean() for i in range(3)]; pre = [(y[p == i] == i).mean() if (p == i).any() else 0 for i in range(3)]
    f1 = np.mean([2 * a * b / (a + b) if a + b else 0 for a, b in zip(rec, pre)])
    T['ok'] = p == y; T['pred'] = p; T['y'] = y
    g = T.groupby('master_id').apply(lambda x: np.bincount(x.pred, minlength=3).argmax() == x.y.iloc[0]); fold = T.groupby('outer_fold').ok.mean()
    rows.append(dict(model=tag, folds=len(fs), n=len(T), acc=round(T.ok.mean() * 100, 1), macro_f1=round(f1, 3), rec_cotton=round(rec[0] * 100, 1), rec_synth=round(rec[1] * 100, 1), rec_blend=round(rec[2] * 100, 1),
                     fabrics_ok=int(g.sum()), fabrics=len(g), per_fold=' '.join(f'{v * 100:.1f}' for v in fold.values)))
S = pd.DataFrame(rows); S.to_csv(f'{R}/micro_cand/summary.csv', index=False, encoding='utf-8-sig'); print(S.to_string(index=False))
