# -*- coding: utf-8 -*-
"""Why the model's window variance comes out near 9 GeV^2 while the data's is near 2.8: generator-only versus
kernel-applied widths, and the kernel residual's RMS."""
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

import bg_layer as BL

STRIDE = int(os.environ.get("KD_STRIDE", "200"))
z, j, wj = BL.pools()
print("pool Z n =", z["n"], " J n =", j["n"])
s = BL.SETUP["Z"]
win = s["win"]
cell_of = lambda pt1, eta1, pt2, eta2: None

# generator-only mass, straight from the pair kinematics of the pool (q, pt, eta, phi interleaved)
import math
n = z["n"]
pt1, pt2 = z["pt"][:n].astype(np.float64), z["pt"][n:].astype(np.float64)
eta1, eta2 = z["eta"][:n].astype(np.float64), z["eta"][n:].astype(np.float64)
phi1, phi2 = z["phi"][:n].astype(np.float64), z["phi"][n:].astype(np.float64)
M = 0.1056583755
e1 = np.sqrt(pt1 * pt1 * np.cosh(eta1) ** 2 + M * M)
e2 = np.sqrt(pt2 * pt2 * np.cosh(eta2) ** 2 + M * M)
mg = np.sqrt(np.maximum(2 * M * M + 2 * (e1 * e2 - pt1 * pt2 * np.cos(phi1 - phi2)), 0.0))
sel = (mg >= win[0]) & (mg < win[1])
print("generator mass in window: n=%d mean=%.4f var=%.4f  (all: mean %.3f var %.3f)"
      % (sel.sum(), mg[sel].mean(), mg[sel].var(), mg.mean(), mg.var()))

import torch
import g3fit3_gpu as GG
GG.setup()
P = GG.pool_to_device(z)
idx = np.arange(0, z["n"], STRIDE)
m = GG.make_model("Z", P, idx, [20261129], n_rep=1)
par = GG.G.par4(None)
per = 48
tot = {}
with torch.no_grad():
    for ch in m["chunks"]:
        b, mass, p1, p2 = GG.chunk_entries("Z", ch, par)
        word = GG.S["lut"]["Z"][torch.div(b, per, rounding_mode="floor") * 0 + 0] if False else torch.div(b, per, rounding_mode="floor")
        r = ch["r"].to(torch.float64)
        keep = (b >= 0)
        rows = word[keep].to(torch.int64).cpu().numpy()
        mm = mass[keep].to(torch.float64).cpu().numpy()
        rr = r[keep].cpu().numpy()
        for c in np.unique(rows):
            t = mm[rows == c]
            w = (t >= win[0]) & (t < win[1])
            d = tot.setdefault(int(c), {"r2": [], "m": []})
            d["r2"].append(rr[rows == c] ** 2)
            d["m"].append(t[w])
for c in sorted(tot):
    r2 = np.concatenate(tot[c]["r2"])
    mm = np.concatenate(tot[c]["m"])
    print("cell %2d  r RMS %.4f  window n %6d mean %.4f var %.4f" % (c, np.sqrt(r2.mean()), mm.size, mm.mean(), mm.var()))
GG.free(m)
