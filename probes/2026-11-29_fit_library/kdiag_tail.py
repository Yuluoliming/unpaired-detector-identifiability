# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"), os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"), os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
import torch
import bg_layer as BL
import g3fit3_gpu as GG
z, j, wj = BL.pools()
GG.setup()
P = GG.pool_to_device(z)
idx = np.arange(0, z["n"], 1000)
m = GG.make_model("Z", P, idx, [20261129], n_rep=1)
per = 48
win = BL.SETUP["Z"]["win"]
lam_all = []
cell4_var = {}
for tag, a in (("0", 0.0), ("2e-5", 2e-5), ("2e-4", 2e-4)):
    par = GG.G.par4(np.eye(12)[0] * a)
    rows = []
    with torch.no_grad():
        for ch in m["chunks"]:
            b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
            r = ch["r"].to(torch.float64)
            n = mass.size
            rp = ch["center"] + (1.0 + GG.t("par") if False else 1.0) * (r - ch["center"]) if False else None
            row = torch.div(b, per, rounding_mode="floor")
            keep = (row == (4 - 4)) & (b >= 0)  # placeholder
            rows.append((b.cpu(), mass.cpu(), p1.cpu(), p2.cpu(), r.cpu()))
    b = torch.cat([r[0] for r in rows]); mass = torch.cat([r[1] for r in rows])
    p1 = torch.cat([r[2] for r in rows]); p2 = torch.cat([r[3] for r in rows]); r = torch.cat([r[4] for r in rows])
    w = (mass >= win[0]) & (mass < win[1]) & (b >= 0)
    lam = (1.0 + r).numpy()
    lam_all.append(lam)
    cellmask = (torch.div(b, per, rounding_mode="floor") == 0) & w
    mm = mass[cellmask].numpy()
    cell4_var[tag] = (mm.size, mm.mean(), mm.var())
lam = lam_all[0]
print("1+r quantiles: ", {q: round(float(np.quantile(lam, q)), 4) for q in (0.0001, 0.001, 0.01, 0.5, 0.99, 0.9999)})
print("fraction 1+r < 0.2: %.3e   < 0.05: %.3e   < 0.01: %.3e" % ((lam < 0.2).mean(), (lam < 0.05).mean(), (lam < 0.01).mean()))
for tag in ("0", "2e-5", "2e-4"):
    print("cell 4 (row 0) var at a=%s: n %d mean %.4f var %.4f" % (tag, *cell4_var[tag]))
GG.free(m)
