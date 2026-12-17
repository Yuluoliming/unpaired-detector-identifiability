# -*- coding: utf-8 -*-
"""One-off smoke check for B0phi model + ONNX export (kept for the record)."""
import sys, json
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent / "repo"
sys.path.insert(0, str(REPO / "src"))
import torch
from otus_fastsim import export
from otus_fastsim.models.b0phi_gauss import B0phiGauss, load_params

params = load_params()
m = B0phiGauss.from_params(params).eval()
print("cells", m.n_cells, "a range", float(m.a_rk.min()), float(m.a_rk.max()), "b range", float(m.b_rk.min()), float(m.b_rk.max()))
q = torch.tensor([1, -1, 1, -1], dtype=torch.int8)
pt = torch.tensor([5.0, 10.0, 80.0, 150.0], dtype=torch.float32)
eta = torch.tensor([0.1, -0.9, 1.7, -2.0], dtype=torch.float32)
phi = torch.tensor([0.0, 1.5707964, -3.1415927, 3.1415927], dtype=torch.float32)
z = torch.zeros(4, 3, dtype=torch.float32)
with torch.no_grad():
    out = m(q, pt, eta, phi, z)
for k, v in out.items():
    print(k, v.dtype, tuple(v.shape), v.tolist())
out_path = REPO / "artifacts" / "b0phi_gauss_io_v1.onnx"
result = export.export_model(model=m, out=out_path, selfcheck=True)
print("export", result.path, result.size_bytes, result.sha256, result.opset)
print("parity", json.dumps(result.parity, sort_keys=True))
print("metadata model_id", result.metadata.get("model_id"), "phi_bins", result.metadata.get("phi_bins")[:60])
