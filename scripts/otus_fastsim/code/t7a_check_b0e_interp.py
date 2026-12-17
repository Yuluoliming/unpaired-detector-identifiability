# -*- coding: utf-8 -*-
"""Interpolation correctness check for B0e (kept for the record)."""
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent / "repo"
sys.path.insert(0, str(REPO / "src"))
import torch
from otus_fastsim.models.b0e_empirical import B0eEmpirical

m = B0eEmpirical.from_artifacts().eval()
z = torch.zeros(7, 3, dtype=torch.float32)
z[:, 0] = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
z[:, 1] = z[:, 0]
z[:, 2] = z[:, 0]
q = torch.ones(7, dtype=torch.int8)
pt = torch.full((7,), 10.0)
eta = torch.full((7,), 0.9)
phi = torch.zeros(7)
with torch.no_grad():
    res, idx = m.sample_residuals(q, pt, eta, phi, z)
print("cell", idx.tolist())
u = (0.5 * (1.0 + torch.erf(z[:, 0] * 0.7071067811865476))).numpy().astype(np.float64)
x = u * 1000.0
i0 = np.floor(x).astype(np.int64)
frac = x - i0
for comp in range(3):
    row = m.quantiles[int(idx[0]), comp].numpy().astype(np.float64)
    manual = row[i0] + frac * (row[i0 + 1] - row[i0])
    got = res[:, comp].numpy().astype(np.float64)
    print("comp", comp, "max abs diff", float(np.abs(manual - got).max()))
print("r_k", np.round(res[:, 0].numpy(), 8).tolist())
print("d_eta", np.round(res[:, 1].numpy(), 8).tolist())
print("d_phi", np.round(res[:, 2].numpy(), 8).tolist())
# round trip: u at z=0 exactly 0.5 -> exactly the median table entry
print("median equals table entry:", float(res[3, 0]) == float(m.quantiles[int(idx[0]), 0, 500]))
