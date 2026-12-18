"""GPU에서 AMP/FA3를 끄면 CPU 결과와 같아지는지 확인하는 진단(배포 설정은 바꾸지 않는다)."""
import sys, json, numpy as np
root = sys.argv[1]; dev = sys.argv[2]; amp = sys.argv[3] == '1'; out = sys.argv[4]
sys.path.insert(0, root)
import silsok_spectral.predictor as P
orig = P.TabICLBackend.__init__
def patched(self, params, checkpoint, device, n_classes):
    params = dict(params)
    if not amp:
        params['use_amp'] = False; params['use_fa3'] = False
    orig(self, params, checkpoint, device, n_classes)
P.TabICLBackend.__init__ = patched
E = np.load(f'{root}/tests/expected/probe_inputs.npz'); EXP = np.load(f'{root}/tests/expected/expected_probabilities.npz')
res = {}
for mid, scope in [('tabicl_common_white', 'fabric_garment6'), ('tabicl_batch_white', 'fabric')]:
    sp = P.SpectralPredictor(mid, scope, device=dev, package_root=root)
    for t in ('major3', 'minor5'):
        p = sp.predict_proba(E['raw'], t, input_kind='raw', dark=E['dark'], white=E['white'], wavelengths=list(P.WAVELENGTHS), calibrated=False)
        p = np.asarray(p['probabilities'] if isinstance(p, dict) else p)
        res[f'{mid}__{scope}__{t}'] = p
        ref = EXP[f'{mid}__{scope}__{t}']
        print(mid, scope, t, 'amp' if amp else 'noamp', dev, 'max|diff| vs expected %.3e' % np.abs(p - ref).max(), 'agree %.3f' % (p.argmax(1) == ref.argmax(1)).mean(), flush=True)
np.savez(out, **res)
