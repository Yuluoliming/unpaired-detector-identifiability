# -*- coding: utf-8 -*-
"""One-off smoke check for B0e model + ONNX export (kept for the record)."""
import sys, json
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent / "repo"
sys.path.insert(0, str(REPO / "src"))
import torch
from otus_fastsim import export
from otus_fastsim.models.b0e_empirical import B0eEmpirical

m = B0eEmpirical.from_artifacts().eval()
print("cells", m.n_cells, "nq", m.n_quantiles, "table", tuple(m.quantiles.shape))
q = torch.tensor([1, -1, 1, -1], dtype=torch.int8)
pt = torch.tensor([5.0, 10.0, 80.0, 150.0], dtype=torch.float32)
eta = torch.tensor([0.1, -0.9, 1.7, -2.0], dtype=torch.float32)
phi = torch.tensor([0.0, 1.5707964, -3.1415927, 3.1415927], dtype=torch.float32)
z = torch.zeros(4, 3, dtype=torch.float32)
with torch.no_grad():
    out = m(q, pt, eta, phi, z)
    res, idx = m.sample_residuals(q, pt, eta, phi, z)
print("index", idx.tolist(), "residuals at z=0", res.tolist())
for k, v in out.items():
    print(k, v.dtype, tuple(v.shape), v.tolist())

# u = Phi(z) mapping check on a uniform grid of z per component
z2 = torch.zeros(7, 3, dtype=torch.float32)
z2[:, 0] = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
q2 = torch.ones(7, dtype=torch.int8); pt2 = torch.full((7,), 10.0); eta2 = torch.full((7,), 0.9); phi2 = torch.zeros(7)
with torch.no_grad():
    res2, _ = m.sample_residuals(q2, pt2, eta2, phi2, z2)
u = 0.5 * (1.0 + torch.erf(z2[:, 0] * 0.7071067811865476)).numpy()
print("z", z2[:, 0].tolist())
print("u", np.round(u, 6).tolist())
print("r_k vs numpy quantile of table row for cell", int(idx[0]), ":", np.round(res2[:, 0].numpy(), 8).tolist())
row = m.quantiles[int(idx[0]), 0].numpy().astype(np.float64)
x = u * 1000
manual = np.array([row[int(np.floor(t))] + (x[i] - np.floor(x[i])) * (row[int(np.floor(t)) + 1] - row[int(np.floor(t))]) for i, t in enumerate(x)])
print("manual", np.round(manual, 8).tolist(), "max diff", float(np.abs(manual - res2[:, 0].numpy()).max()))

out_path = REPO / "artifacts" / "b0e_empirical_io_v1.onnx"
result = export.export_model(model=m, out=out_path, selfcheck=True)
print("export", result.path, result.size_bytes, result.sha256, result.opset)
print("parity", json.dumps(result.parity, sort_keys=True))
