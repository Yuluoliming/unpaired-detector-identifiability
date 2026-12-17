# -*- coding: utf-8 -*-
"""Step 5: data targets, same-sign pairs (README section 5)."""
import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import common as C

KIT = r"D:\otus_program_data\weights_background_review_kit\z"
kj = json.load(open(os.path.join(KIT, "k_same_sign_per_cell.json"), encoding="utf-8"))
kmap = {int(c): float(k) for c, k in zip(kj["cells"], kj["k"])}
print("k per cell:", kmap)

D = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_ss_v1"
files = sorted(glob.glob(os.path.join(D, "part-*.npz")))
print("SS files:", len(files))
t0 = time.time()
sk_t = np.zeros(102, dtype=np.float64)
sk2_t = np.zeros(102, dtype=np.float64)
sk_u = np.zeros(150, dtype=np.float64)
sk2_u = np.zeros(150, dtype=np.float64)
n_pairs_read = 0
n_sel = 0
for k, f in enumerate(files):
    z = np.load(f)
    m = z["m"]
    nmu = z["nMuon"]
    sel = (nmu == 2) & (m >= 81.0) & (m < 101.0)
    n_pairs_read += int(m.size)
    pt1 = np.asarray(z["pt1"])[sel].astype(np.float64)
    eta1 = np.asarray(z["eta1"])[sel].astype(np.float64)
    pt2 = np.asarray(z["pt2"])[sel].astype(np.float64)
    eta2 = np.asarray(z["eta2"])[sel].astype(np.float64)
    cell = C.cell_of(pt1, eta1, pt2, eta2)
    keep = np.isin(cell, C.SELECT_CELLS)
    pt1, eta1, pt2, eta2 = pt1[keep], eta1[keep], pt2[keep], eta2[keep]
    cell = cell[keep]
    ptp = np.asarray(z["pt"])[sel][keep].astype(np.float64)
    yp = np.asarray(z["y"])[sel][keep].astype(np.float64)
    kk = np.array([kmap[int(c)] for c in cell], dtype=np.float64)
    tb = C.tbin_of(ptp, np.abs(yp))
    ub = C.ubin_of(np.minimum(pt1, pt2), np.maximum(pt1, pt2))
    sk_t += np.bincount(tb, weights=kk, minlength=102)
    sk2_t += np.bincount(tb, weights=kk * kk, minlength=102)
    sk_u += np.bincount(ub, weights=kk, minlength=150)
    sk2_u += np.bincount(ub, weights=kk * kk, minlength=150)
    n_sel += int(keep.sum())
    print("  %2d/%d %s: pairs %d, selected %d (%.1f s)"
          % (k + 1, len(files), os.path.basename(f), int(m.size), int(keep.sum()),
             time.time() - t0), flush=True)

np.save(os.path.join(OUT, "ss_k_t.npy"), sk_t.reshape(17, 6))
np.save(os.path.join(OUT, "ss_k2_t.npy"), sk2_t.reshape(17, 6))
np.save(os.path.join(OUT, "ss_k_u.npy"), sk_u.reshape(15, 10))
np.save(os.path.join(OUT, "ss_k2_u.npy"), sk2_u.reshape(15, 10))
print("SS: files %d, pairs read %d, selected %d" % (len(files), n_pairs_read, n_sel))
print("elapsed %.1f s" % (time.time() - t0))
