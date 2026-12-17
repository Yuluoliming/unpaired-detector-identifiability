import importlib.util, json, numpy as np, torch, onnxruntime as ort, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('s10', 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7b_s10_export.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
name = 'N1'
model, payload = m.load_model(name)
inp = m.make_inputs(200000, 20261106)
with torch.no_grad():
    o = model(q=torch.from_numpy(inp['q']), pt=torch.from_numpy(inp['pt']), eta=torch.from_numpy(inp['eta']), phi=torch.from_numpy(inp['phi']), z=torch.from_numpy(inp['z']))
torch_out = {'pt_reco': o['pt_reco'].numpy(), 'eta_reco': o['eta_reco'].numpy(), 'phi_reco': o['phi_reco'].numpy(), 'flags': o['flags'].numpy()}
sess = ort.InferenceSession(str(m.CHECKPOINT_DIR / name / 'model.onnx'), providers=['CPUExecutionProvider'])
names = [i.name for i in sess.get_outputs()]
raw = sess.run(None, {k: inp[k] for k in ['q','pt','eta','phi','z']})
ort_out = {n: raw[names.index(n)] for n in names}
sigma = np.asarray(model.norm.sigma68.detach().cpu(), np.float64).reshape(-1)
def std(out):
    r = m.residuals(inp['pt'].astype(np.float64), inp['eta'].astype(np.float64), inp['phi'].astype(np.float64), out)
    return np.stack([r['r_k']/sigma[0], r['d_eta']/sigma[1], r['d_phi']/sigma[2]], axis=1), r
At, rt = std(torch_out); Bo, ro = std(ort_out)
D = np.abs(At-Bo)
valid = (torch_out['flags'] == 0) & (ort_out['flags'] == 0) & np.isfinite(D).all(axis=1)
print('valid', int(valid.sum()), 'excluded', int((~valid).sum()))
rows = np.where(valid, D.max(axis=1), 0.0)
i = int(rows.argmax())
print('max', rows.max(), 'row', i, 'std_rk_t', At[i,0], 'std_rk_o', Bo[i,0], 'r_k_t', rt['r_k'][i], 'r_k_o', ro['r_k'][i])
print('pt_t', torch_out['pt_reco'][i], 'pt_o', ort_out['pt_reco'][i], 'flags', torch_out['flags'][i], ort_out['flags'][i])
for p in [50,90,99,99.9,99.99]: print('p%.2f' % p, float(np.percentile(rows[valid], p)))
print('frac>1e-4', float((rows[valid] > 1e-4).mean()), 'count', int((rows[valid] > 1e-4).sum()))
print('r_k max', float(np.abs(rt['r_k'][valid]).max()), 'std_rk max', float(np.abs(At[valid,0]).max()))
rel = np.abs(torch_out['pt_reco'][valid].astype(np.float64) - ort_out['pt_reco'][valid].astype(np.float64)) / np.maximum(np.abs(torch_out['pt_reco'][valid]), 1e-30)
print('pt rel max', float(rel.max()), 'median', float(np.median(rel)), 'frac>1e-6', float((rel>1e-6).mean()))
print('eta abs max', float(np.abs(torch_out['eta_reco'][valid]-ort_out['eta_reco'][valid]).max()), 'phi abs max', float(np.abs(torch_out['phi_reco'][valid]-ort_out['phi_reco'][valid]).max()))