import json, numpy as np, torch, onnxruntime as ort, sys
sys.path.insert(0, 'C:/Users/AhrixMarin/Desktop/otus_program/src')
from otus_fastsim.models import ksim
from pathlib import Path
ck = Path('D:/otus_program_data/otus_fastsim/artifacts/ksim/N1/model.pt')
model, norm = ksim.load_checkpoint(ck)
model.eval()
rng = np.random.default_rng(20261106)
n = 200000
q = rng.choice(np.array([-1,1], dtype=np.int8), n)
pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), n)).astype(np.float32)
eta = rng.uniform(-2.4, 2.4, n).astype(np.float32)
phi = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
z = rng.standard_normal((n,3)).astype(np.float32)
with torch.no_grad():
    out_t = model.forward_torch = None
    import torch as T
    o = model(q=T.from_numpy(q), pt=T.from_numpy(pt), eta=T.from_numpy(eta), phi=T.from_numpy(phi), z=T.from_numpy(z))
pt_t = o['pt_reco'].numpy().astype(np.float64); eta_t = o['eta_reco'].numpy().astype(np.float64); phi_t = o['phi_reco'].numpy().astype(np.float64)
sess = ort.InferenceSession(str(ck.parent / 'model.onnx'), providers=['CPUExecutionProvider'])
o2 = sess.run(None, {'q': q, 'pt': pt, 'eta': eta, 'phi': phi, 'z': z})
names = [i.name for i in sess.get_outputs()]
pt_o = np.asarray(o2[names.index('pt_reco')], np.float64); eta_o = np.asarray(o2[names.index('eta_reco')], np.float64); phi_o = np.asarray(o2[names.index('phi_reco')], np.float64)
def std(pt_r, eta_r, phi_r):
    s = np.asarray(norm.sigma68.detach().cpu(), np.float64).reshape(-1)
    safe = np.where(pt_r > 0, pt_r, np.nan)
    return np.stack([pt/safe - 1.0, eta_r - eta, ((phi_r - phi + np.pi) % (2*np.pi)) - np.pi], axis=1) / s
A = std(pt_t, eta_t, phi_t); B = std(pt_o, eta_o, phi_o)
D = np.abs(A - B)
finite = np.isfinite(D).all(axis=1)
print('nonfinite', (~finite).sum())
rowmax = np.where(finite, D.max(axis=1), 0.0)
print('max', rowmax.max(), 'at row', int(rowmax.argmax()), 'r_k', A[rowmax.argmax(),0]*np.sqrt(1), 'pts', pt[rowmax.argmax()])
for p in [50, 90, 99, 99.9, 99.99]: print('p%.2f' % p, np.percentile(rowmax, p))
print('frac > 1e-4', float((rowmax > 1e-4).mean()), 'count', int((rowmax>1e-4).sum()))
rel = np.abs(pt_t - pt_o) / np.maximum(np.abs(pt_t), 1e-30)
print('pt rel max', rel.max(), 'median', np.median(rel), 'frac>1e-6', float((rel>1e-6).mean()))
print('eta abs max', np.abs(eta_t-eta_o).max(), 'phi abs max', np.abs(phi_t-phi_o).max())
i = int(rowmax.argmax()); print('worst: r_k_t %.6g r_k_o %.6g pt_t %.6g pt_o %.6g std_rk_t %.6g std_rk_o %.6g' % (A[i,0], B[i,0], pt_t[i], pt_o[i], A[i,0], B[i,0]))