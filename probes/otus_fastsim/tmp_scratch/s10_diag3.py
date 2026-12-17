import importlib.util, numpy as np, torch, onnxruntime as ort
spec = importlib.util.spec_from_file_location('s10', 'C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7b_s10_export.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
name = 'N1'
model, payload = m.load_model(name)
inp = m.make_inputs(200000, 20261106)
with torch.no_grad():
    o = model(q=torch.from_numpy(inp['q']), pt=torch.from_numpy(inp['pt']), eta=torch.from_numpy(inp['eta']), phi=torch.from_numpy(inp['phi']), z=torch.from_numpy(inp['z']))
t = {k: o[k].numpy() for k in ['pt_reco','eta_reco','phi_reco','flags']}
sess = ort.InferenceSession(str(m.CHECKPOINT_DIR / name / 'model.onnx'), providers=['CPUExecutionProvider'])
names = [i.name for i in sess.get_outputs()]
raw = sess.run(None, {k: inp[k] for k in ['q','pt','eta','phi','z']})
r = {n: raw[names.index(n)] for n in names}
sigma = np.asarray(model.norm.sigma68.detach().cpu(), np.float64).reshape(-1)
def std(out):
    res = m.residuals(inp['pt'].astype(np.float64), inp['eta'].astype(np.float64), inp['phi'].astype(np.float64), out)
    return np.stack([res['r_k']/sigma[0], res['d_eta']/sigma[1], res['d_phi']/sigma[2]], axis=1)
A = std(t); B = std(r)
D = np.abs(A-B)
for j, lab in enumerate(['r_k','d_eta','d_phi']):
    col = D[:,j]
    print(lab, 'max %.3e' % col.max(), 'frac>1e-4 %.5f' % (col>1e-4).mean(), 'p999 %.3e' % np.percentile(col, 99.9), 'median %.3e' % np.median(col))
print('sigma', sigma)
ulp_phi = np.spacing(np.float32(np.pi)); ulp_eta = np.spacing(np.float32(2.4))
print('ULP phi %.3e -> std %.3e ; ULP eta %.3e -> std %.3e' % (ulp_phi, ulp_phi/sigma[2], ulp_eta, ulp_eta/sigma[1]))
dp = np.abs(t['phi_reco'].astype(np.float64)-r['phi_reco'].astype(np.float64)); de = np.abs(t['eta_reco'].astype(np.float64)-r['eta_reco'].astype(np.float64))
print('phi diff max/ulp', dp.max()/ulp_phi, 'eta diff max/ulp', de.max()/ulp_eta)
print('frac rows all<=1e-4', float((D.max(axis=1) <= 1e-4).mean()))