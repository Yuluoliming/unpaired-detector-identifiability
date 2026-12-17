# -*- coding: utf-8 -*-
"""Probe by the author, follow-up of measure_z_pt.py (numbers cannot be quoted).

The same-sign fraction in the Z window stays near 0.6 percent when both muons are above 20 GeV.  Is that a
smooth background, or Z pairs with one charge measured wrong (then the same-sign pairs peak at the Z mass)?
Mass of the SAME-SIGN pairs only, 2 GeV bins from 61 to 121, exactly two muons, the six Z cells; for all pairs
and for pairs with the softer muon above 20 GeV.  Opposite-sign pairs are not read.
Written before reading: a smooth falling spectrum without a peak at 91 (the first pass showed 97k, 61k, 2 x 32k,
15k, 10k per 10 GeV).
"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
from otus_fastsim.anchors import cells as grid
ZCELLS = (4, 8, 9, 13, 14, 19)
E = np.arange(61.0, 121.01, 2.0)
h = {k: np.zeros(E.size - 1, dtype=np.int64) for k in ("all", "soft20", "cell4", "cell13", "soft20_pp", "soft20_mm")}
for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_ss_v1", "part-*.npz"))):
    with np.load(p) as d:
        m = np.asarray(d["m"], dtype=np.float64)
        pre = (np.asarray(d["nMuon"]) == 2) & (m >= 61.0) & (m < 121.0)
        v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2", "q1")}
        m = m[pre]
    cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"], dtype=np.int64)
    ok, soft = np.isin(cell, ZCELLS), np.minimum(v["pt1"], v["pt2"]) > 20.0
    for k, s in (("all", ok), ("soft20", ok & soft), ("cell4", cell == 4), ("cell13", cell == 13),
                 ("soft20_pp", ok & soft & (v["q1"] > 0)), ("soft20_mm", ok & soft & (v["q1"] < 0))):
        h[k] += np.histogram(m[s], bins=E)[0]
json.dump({"edges": E.tolist(), **{k: x.tolist() for k, x in h.items()}}, open(os.path.join(HERE, "z_ss_spectrum.json"), "w"), indent=1)
print("lower edges:", E[:-1].astype(int).tolist())
for k, x in h.items():
    print(k, x.tolist())
