"""융합 공통. 3종: cotton(면) / single_synthetic(합성) / blend(혼방). 2026-12-13"""
import os, numpy as np, pandas as pd
R = '/home/piai/silsok'; PKG = f'{R}/_받은자료_1213/multimodal/SILSOK_MULTIMODAL_TRANSFER'; OUT = f'{PKG}/50_fusion/s15_y26m'; INP = f'{OUT}/inputs'
SPEC = f'{PKG}/30_spectral/silsok-analysis'; FDC = f'{PKG}/20_dielectric_fdc/silsok-fdc-v3'; SF = f'{SPEC}/dist/SILSOK_SPECTRAL_FUSION'
C = ['cotton', 'single_synthetic', 'blend']; KO = ['면', '합성', '혼방']; PC = [f'p_{c}' for c in C]
MAJ = {'cotton': 'cotton', 'polyester': 'single_synthetic', 'nylon': 'single_synthetic', 'cotton_nylon': 'blend', 'cotton_polyester': 'blend'}
for d in (INP, f'{OUT}/config', f'{OUT}/s09', f'{OUT}/s10', f'{OUT}/report', f'{OUT}/code'): os.makedirs(d, exist_ok=True)

def base():
    """스와치 1,678행 기준표(sample_id 정렬): master, 정답(3종), 바깥 묶음, 안쪽 묶음 5열"""
    L = pd.read_csv(f'{PKG}/10_common/sample_sensor_link_1748.csv', dtype=str, encoding='utf-8-sig'); L = L[L.role == 'cv_swatch']
    F = pd.read_csv(f'{SPEC}/splits/folds_v1_samples.csv', dtype=str, encoding='utf-8-sig').drop(columns=['group_id', 'physical_id'])
    T = L[['sample_id', 'master_id', 'handwritten_no', 'label_minor5', 'spectral_calibration_batch_no']].merge(F, on='sample_id').sort_values('sample_id').reset_index(drop=True)
    assert len(T) == 1678; ic = [c for c in T.columns if c.startswith('inner_') or c == 'outer_fold']; T[ic] = T[ic].astype(int)
    T['y'] = T.label_minor5.map(MAJ).map(C.index).astype(int); return T

def garments():
    L = pd.read_csv(f'{PKG}/10_common/sample_sensor_link_1748.csv', dtype=str, encoding='utf-8-sig'); G = L[L.role == 'external_garment'].sort_values('sample_id').reset_index(drop=True)
    assert len(G) == 70; G['y'] = G.label_minor5.map(MAJ).map(C.index).astype(int); G['gno'] = G.garment_id.str[1:].astype(int); return G

def save_stream(name, T, Pout, Pin):
    """Pout (n,3) 바깥 OOF, Pin (5,n,3) 안쪽 OOF(for_outer_fold=k, 바깥 k 행은 NaN)"""
    assert Pout.shape == (len(T), 3) and Pin.shape == (5, len(T), 3) and np.allclose(Pout.sum(1), 1, atol=1e-3)
    for k in range(5): assert np.isnan(Pin[k][T.outer_fold.values == k]).all() and not np.isnan(Pin[k][T.outer_fold.values != k]).any()
    np.savez_compressed(f'{INP}/{name}.npz', sample_id=T.sample_id.values, Pout=Pout.astype(np.float64), Pin=Pin.astype(np.float64))
    o = T[['sample_id', 'master_id', 'outer_fold']].copy(); o['y_true'] = [C[i] for i in T.y]; o[PC] = Pout; o.to_csv(f'{INP}/{name}__outer_oof__major3.csv', index=False)
    rows = []
    for k in range(5):
        m = T.outer_fold.values != k; q = T.loc[m, ['sample_id', 'master_id', 'outer_fold']].copy(); q['for_outer_fold'] = k; q['inner_fold'] = T.loc[m, f'inner_fold_outer{k}'].values; q['y_true'] = [C[i] for i in T.y[m]]; q[PC] = Pin[k][m]; rows.append(q)
    pd.concat(rows).to_csv(f'{INP}/{name}__inner_oof__major3.csv', index=False)

def load_stream(name, T):
    z = np.load(f'{INP}/{name}.npz', allow_pickle=True); assert (z['sample_id'] == T.sample_id.values).all(); return z['Pout'], z['Pin']

def macro_f1(y, pred, k=3):
    f = []
    for c in range(k):
        tp = ((y == c) & (pred == c)).sum(); fp = ((y != c) & (pred == c)).sum(); fn = ((y == c) & (pred != c)).sum(); f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))
