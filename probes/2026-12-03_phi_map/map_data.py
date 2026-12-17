# -*- coding: utf-8 -*-
"""Data side of the per-muon map probe: Z window sums in bins of (eta+, phi+, eta-, phi-)  (probe).

Selection as bg_layer.data_hists for Z (nMuon == 2, the six Z cells of the anchor grid) and the window 81-101 GeV;
opposite-sign pairs only, no background subtraction.  Bins as map_model.py, here with each muon's reconstructed
eta and phi.  Features per bin: n, sum x, x^2, x^3, x^4, q, q^2  (x = m - 91.1876, q = 1/pT(+) - 1/pT(-)).

Known answer KM2 (written before the run): added over all bins, n, sum x, sum x^2 and sum q equal the window sums
of ../2026-12-03_phi_binning/phi_data.npz (os_win_Z added over cells, phi and classes) to 1e-9 relative.
usage: python -B map_data.py -> map_data_Z.npz, map_data.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
BGL = os.path.join(PROBES, "2026-11-29_background_layer")
for _p in (BGL, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
import bg_layer as BL  # noqa: E402

NE, NP = 8, 12
NBIN = NE * NP * NE * NP


def main():
    from otus_fastsim.anchors import cells as grid
    t0 = time.time()
    s = BL.SETUP["Z"]
    out = np.zeros((NBIN, 7))
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1", "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= s["win"][0]) & (m < s["win"][1])
            v = {k: np.asarray(d[k])[keep].astype(np.float64) for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")}
            m = m[keep]
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
        ok = np.isin(cell, s["cells"])
        v, m = {k: y[ok] for k, y in v.items()}, m[ok]
        ie = lambda e: np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, NE - 1)
        jb = lambda f: np.clip(np.floor((f + np.pi) / (np.pi / 6.0)).astype(np.int64), 0, NP - 1)
        pos1 = v["q1"] > 0
        iep, ien = np.where(pos1, ie(v["eta1"]), ie(v["eta2"])), np.where(pos1, ie(v["eta2"]), ie(v["eta1"]))
        jp, jn = np.where(pos1, jb(v["phi1"]), jb(v["phi2"])), np.where(pos1, jb(v["phi2"]), jb(v["phi1"]))
        idx = ((iep * NP + jp) * NE + ien) * NP + jn
        x = m - BL.MRES["Z"]
        i1, i2 = 1.0 / v["pt1"], 1.0 / v["pt2"]
        q = np.where(pos1, i1 - i2, i2 - i1)
        for a, w in enumerate((None, x, x ** 2, x ** 3, x ** 4, q, q * q)):
            out[:, a] += np.bincount(idx, weights=w, minlength=NBIN)
    out = out.reshape(NE, NP, NE, NP, 7)
    ref = np.load(os.path.join(PROBES, "2026-12-03_phi_binning", "phi_data.npz"))["os_win_Z"].sum(axis=(0, 1, 2))
    mine = out.sum(axis=(0, 1, 2, 3))
    km2 = float(max(abs(mine[k] / ref[k] - 1.0) for k in (0, 1, 2, 5)))
    print("pairs %d ; KM2 %.1e ; %.0f s" % (mine[0], km2, time.time() - t0))
    np.savez(os.path.join(HERE, "map_data_Z.npz"), sums=out)
    with open(os.path.join(HERE, "map_data.json"), "w", encoding="utf-8") as f:
        json.dump({"KM2": km2, "KM2_pass": bool(km2 < 1e-9), "n_pairs": float(mine[0]), "wall_s": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
