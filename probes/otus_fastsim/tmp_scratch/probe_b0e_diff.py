from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
from otus_fastsim.adapters import OnnxAdapter, TorchAdapter
from otus_fastsim.models.b0e_empirical import B0eEmpirical
ART = Path(r"D:\otus_program_data\otus_fastsim\artifacts")
N = 200_000
rng = np.random.default_rng(20261106)
q = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), size=N)).astype(np.float32)
eta = rng.uniform(-2.4, 2.4, size=N).astype(np.float32)
phi = rng.uniform(-np.pi, np.pi, size=N).astype(np.float32)
z = rng.standard_normal((N, 3)).astype(np.float32)
gen = {"q": q, "pt": pt, "eta": eta, "phi": phi}
m = B0eEmpirical.from_artifacts(ART / "b0e_quantiles_v1.npz", ART / "b0e_quantiles_v1.json")
a = TorchAdapter("t", m).forward(gen, z)
b = OnnxAdapter("o", ART / "b0e_empirical_io_v1.onnx").forward(gen, z)
d = np.abs(a["pt_reco"].astype(np.float64) - b["pt_reco"].astype(np.float64))
print("rows", N, "n>1e-3:", int((d > 1e-3).sum()), "n>1e-4:", int((d > 1e-4).sum()), "max", d.max(), "p999", np.quantile(d, 0.999))
idx = np.argsort(d)[-5:]
print("worst rows: pt", pt[idx], "r_k_torch", (a["pt_reco"][idx].astype(np.float64)/pt[idx] - 1))
# check whether u*1000 sits near an integer
import torch
u = 0.5 * (1.0 + torch.erf(torch.from_numpy(z) * 0.7071067811865476))
x = (u * 1000.0).numpy()
frac = np.abs(x - np.round(x))
worst = np.argsort(np.abs(d))[-20:]
print("frac-to-integer at worst rows (min over 3 comps):", np.sort(frac[worst].min(axis=1))[:5])
print("median frac-to-integer overall:", float(np.median(frac.min(axis=1))))
