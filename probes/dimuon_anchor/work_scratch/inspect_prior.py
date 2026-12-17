import json
from pathlib import Path
import numpy as np

p = Path("D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz")
z = np.load(p)
print("keys", len(z.files))
for reg in ("jpsi", "psi2s", "ups1s", "z"):
    m = z[f"{reg}__m"].astype(np.float64)
    pt = z[f"{reg}__pt"].astype(np.float64)
    u = np.unique(m)
    q = np.percentile(m, [0.1, 1, 5, 50, 95, 99, 99.9])
    qp = np.percentile(pt, [1, 5, 50, 95, 99])
    print(f"\n{reg}: n={m.size:,}  mass unique={u.size}  std={m.std():.6g}  min={m.min():.6f}  max={m.max():.6f}")
    print("  mass q0.1/1/5/50/95/99/99.9:", " ".join(f"{v:.6f}" for v in q))
    print("  first unique:", " ".join(f"{v:.6f}" for v in u[:8]))
    print("  pair pt q1/5/50/95/99:", " ".join(f"{v:.3f}" for v in qp), " mean", f"{pt.mean():.3f}")
