# -*- coding: utf-8 -*-
"""How many psi(2S) and Upsilon(1S) pairs land on the anchor grid, per cell, in OS and SS."""
import glob, os, sys
import numpy as np
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
sys.path.insert(0, os.path.join(ROOT, "src"))
from otus_fastsim.anchors import cells as grid

D = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
RANGES = {"psi2S": (3.55, 3.90), "Ups1S": (8.80, 10.50)}
CELLS = [(ie, ip) for ie in range(4) for ip in range(1, 4)]


def run(folder):
    out = {k: {} for k in RANGES}
    for name, (lo, hi) in RANGES.items():
        for c in CELLS:
            out[name][c] = [0, 0]
    for p in sorted(glob.glob(os.path.join(D, folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            nm = np.asarray(d["nMuon"])
            v = {k: np.asarray(d[k], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2")}
        a = grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])
        ieta, ipt, cell = a["ieta"], a["ipt"], a["cell"]
        on = cell >= 0
        for name, (lo, hi) in RANGES.items():
            sel = on & (m >= lo) & (m < hi)
            for c in CELLS:
                out[name][c][0] += int(np.sum(sel & (ieta == c[0]) & (ipt == c[1])))
    return out


os_, ss = run("dimuon_pairs_v1"), run("dimuon_pairs_ss_v1")
for name in RANGES:
    print("==", name)
    tot = [0, 0]
    for c in CELLS:
        o, s = os_[name][c][0], ss[name][c][0]
        tot[0] += o; tot[1] += s
        if o or s:
            print("  ieta %d ipt %d  OS %7d  SS %6d" % (c[0], c[1], o, s))
    print("  total on grid  OS %7d  SS %6d" % (tot[0], tot[1]))
