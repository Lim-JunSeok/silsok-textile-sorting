"""현미경 3분류: YOLO 말고 다른 사전학습 모델을 '전체 미세 조정'해서 같은 묶음으로 비교. 2026-12-15
usage: micro_cv_hf.py DEVICE TAG HF_ID LR JOB [JOB ...]     JOB = o{k}
- micro_cv.py 와 같은 것: 스와치만(옷 미사용), 3종, 바깥 5묶음(분광 folds_v1), 학습 조각 pool_sw_aug(사진당 6) + 적은 소재 반복,
  예측 pool_sw_fix(사진당 3조각 평균), 30회 고정 · 마지막 회 가중치(시험 원단으로 고르지 않음), seed 0
- 다른 것(미리 정한 일반적인 미세 조정 설정, 시험 원단을 보고 고치지 않음): AdamW(backbone LR, head 10×LR, wd 0.05), 3회 warmup + cosine,
  label smoothing 0.1, batch 16(8GB GPU 한계), AMP. 증강: RandomResizedCrop(0.7~1) · 좌우/상하 뒤집기 · 밝기 ±0.4 · RandomErasing 0.2 · dropout 0.2
출력: fusion_work/micro_cand/TAG/{JOB}.csv (sample_id별 확률, micro_cv.py 와 같은 열)"""
import sys, os, time, collections, numpy as np, pandas as pd, cv2, torch, torch.nn as nn
R = '/home/piai/silsok'; PKG = f'{R}/_받은자료_1213/multimodal/SILSOK_MULTIMODAL_TRANSFER'; D = f'{R}/datasets/micro_sw3'
C = ['cotton', 'single_synthetic', 'blend']; MAJ = {'cotton': 'cotton', 'polyester': 'single_synthetic', 'nylon': 'single_synthetic', 'cotton_nylon': 'blend', 'cotton_polyester': 'blend'}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Net(nn.Module):
    def __init__(s, hid):
        super().__init__()
        from transformers import AutoModel
        s.b = AutoModel.from_pretrained(hid); s.drop = nn.Dropout(0.2); s.fc = nn.Linear(s.b.config.hidden_sizes[-1] if hasattr(s.b.config, 'hidden_sizes') else s.b.config.hidden_size, 3)

    def forward(s, x):
        return s.fc(s.drop(s.b(pixel_values=x).pooler_output))


def load(paths):
    return torch.from_numpy(np.stack([cv2.imread(p, 0) for p in paths]))   # N×224×224 uint8


def augment(x, g):
    """x: B×224×224 uint8 (GPU) → B×3×224×224 float, 정규화"""
    B = x.shape[0]; x = x.float().div(255).unsqueeze(1)
    sc = torch.empty(B, device=x.device).uniform_(0.7, 1.0, generator=g); lr = torch.empty(B, device=x.device).uniform_(np.log(3 / 4), np.log(4 / 3), generator=g).exp()
    w = (sc * lr).sqrt().clamp(max=1.0); h = (sc / lr).sqrt().clamp(max=1.0)
    cx = (torch.rand(B, device=x.device, generator=g) * 2 - 1) * (1 - w); cy = (torch.rand(B, device=x.device, generator=g) * 2 - 1) * (1 - h)
    fx = torch.where(torch.rand(B, device=x.device, generator=g) < 0.5, -1.0, 1.0); fy = torch.where(torch.rand(B, device=x.device, generator=g) < 0.5, -1.0, 1.0)
    th = torch.zeros(B, 2, 3, device=x.device); th[:, 0, 0] = w * fx; th[:, 0, 2] = cx; th[:, 1, 1] = h * fy; th[:, 1, 2] = cy
    x = nn.functional.grid_sample(x, nn.functional.affine_grid(th, (B, 1, 224, 224), align_corners=False), mode='bilinear', padding_mode='reflection', align_corners=False)
    x = (x * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.6, 1.4, generator=g)).clamp(0, 1)
    for i in torch.nonzero(torch.rand(B, device=x.device, generator=g) < 0.2).flatten().tolist():   # RandomErasing
        a = float(np.random.uniform(0.02, 0.33)) * 224 * 224; r = float(np.exp(np.random.uniform(np.log(0.3), np.log(3.3))))
        eh, ew = int(min(223, round((a * r) ** 0.5))), int(min(223, round((a / r) ** 0.5))); y0, x0 = np.random.randint(0, 224 - eh), np.random.randint(0, 224 - ew)
        x[i, :, y0:y0 + eh, x0:x0 + ew] = 0
    return (x.expand(-1, 3, -1, -1) - MEAN.to(x.device)) / STD.to(x.device)


def plain(x):
    return (x.float().div(255).unsqueeze(1).expand(-1, 3, -1, -1) - MEAN.to(x.device)) / STD.to(x.device)


if __name__ == '__main__':
    dev = f'cuda:{sys.argv[1]}'; tag, hid, LR = sys.argv[2], sys.argv[3], float(sys.argv[4]); jobs = sys.argv[5:]
    EP = int(os.environ.get('EPOCHS', 30)); BS = int(os.environ.get('BATCH', 16)); W = f'{R}/fusion_work/micro_cand/{tag}'; os.makedirs(W, exist_ok=True)
    L = pd.read_csv(f'{PKG}/10_common/sample_sensor_link_1748.csv', dtype=str, encoding='utf-8-sig'); L = L[L.role == 'cv_swatch']
    F = pd.read_csv(f'{PKG}/30_spectral/silsok-analysis/splits/folds_v1_samples.csv', dtype=str, encoding='utf-8-sig')
    T = L[['sample_id', 'master_id', 'handwritten_no', 'label_minor5']].merge(F.drop(columns=['group_id', 'physical_id']), on='sample_id'); assert len(T) == 1678
    T['cls'] = T.label_minor5.map(MAJ); T['outer_fold'] = T.outer_fold.astype(int)
    for job in jobs:
        out = f'{W}/{job}.csv'
        if os.path.exists(out): print('SKIP', job, flush=True); continue
        k = int(job[1]); tr = (T.outer_fold != k).values; te = (T.outer_fold == k).values
        assert not set(T.master_id[tr]) & set(T.master_id[te]), '원단이 학습·시험에 겹침'
        torch.manual_seed(0); np.random.seed(0); g = torch.Generator(device=dev); g.manual_seed(0)
        n = collections.Counter(T.cls[tr]); rep = {c: max(1, round(max(n.values()) / n[c])) for c in n}
        P, Y = [], []
        for h, c in zip(T.handwritten_no[tr], T.cls[tr]):
            for a in range(6): P += [f'{D}/pool_sw_aug/{h}__a{a}.png'] * rep[c]; Y += [C.index(c)] * rep[c]
        X = load(P); Y = torch.tensor(Y, device=dev); N = len(Y); steps = (N // BS) * EP; wu = (N // BS) * 3
        m = Net(hid).to(dev)
        opt = torch.optim.AdamW([{'params': m.b.parameters(), 'lr': LR}, {'params': m.fc.parameters(), 'lr': LR * 10}], weight_decay=0.05)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + np.cos(np.pi * (s - wu) / max(1, steps - wu))) * 0.99 + 0.01)
        sca = torch.amp.GradScaler('cuda'); lossf = nn.CrossEntropyLoss(label_smoothing=0.1); t0 = time.time()
        print(f'START {job} train={N} test={int(te.sum())} rep={rep} hid={hid} lr={LR} bs={BS} ep={EP}', flush=True)
        for ep in range(EP):
            m.train(); perm = torch.randperm(N, device=dev, generator=g); tot = 0.0; ok = 0
            for b in range(N // BS):
                ix = perm[b * BS:(b + 1) * BS]
                with torch.autocast('cuda', dtype=torch.float16):
                    lo = m(augment(X[ix.cpu()].to(dev), g)); loss = lossf(lo.float(), Y[ix])
                opt.zero_grad(set_to_none=True); sca.scale(loss).backward(); sca.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(), 1.0); sca.step(opt); sca.update(); sch.step()
                tot += loss.item(); ok += (lo.argmax(1) == Y[ix]).sum().item()
            el = time.time() - t0
            print(f'{job} ep {ep + 1}/{EP} loss {tot / (N // BS):.4f} train_acc {ok / ((N // BS) * BS):.3f} 경과 {el / 60:.1f}분 남은 {el / (ep + 1) * (EP - ep - 1) / 60:.1f}분', flush=True)
        del X; S = T[te]; m.eval(); XT = load([f'{D}/pool_sw_fix/{h}__f{f}.png' for h in S.handwritten_no for f in range(3)]).to(dev); pr = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for s in range(0, len(XT), 96): pr.append(m(plain(XT[s:s + 96])).float().softmax(1).cpu().numpy())
        pr = np.concatenate(pr).reshape(len(S), 3, 3).mean(1)
        o = S[['sample_id', 'master_id', 'outer_fold']].copy(); o['job'] = job; o['y_true'] = S.cls.values
        for a, c in enumerate(C): o[f'p_{c}'] = pr[:, a]
        o.to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out); print(f'DONE {job} n={len(S)} acc={(pr.argmax(1) == S.cls.map(C.index).values).mean():.3f}', flush=True)
        del m, opt, XT; torch.cuda.empty_cache()
    print('WORKER_DONE', flush=True)
