# -*- coding: utf-8 -*-
"""Step 4: data targets, opposite-sign pairs (README section 5)."""
import glob
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import common as C

D = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1"
files = sorted(glob.glob(os.path.join(D, "part-*.npz")))
print("OS files:", len(files))
t0 = time.time()
cnt_t = np.zeros(102, dtype=np.int64)
cnt_u = np.zeros(150, dtype=np.int64)
n_pairs_read = 0
n_sel = 0
n_file = 0
for f in files:
    n_file += 1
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
    ptp = np.asarray(z["pt"])[sel][keep].astype(np.float64)
    yp = np.asarray(z["y"])[sel][keep].astype(np.float64)
    tb = C.tbin_of(ptp, np.abs(yp))
    ub = C.ubin_of(np.minimum(pt1, pt2), np.maximum(pt1, pt2))
    cnt_t += np.bincount(tb, minlength=102)
    cnt_u += np.bincount(ub, minlength=150)
    n_sel += int(keep.sum())
    print("  %2d/%d %s: pairs %d, selected %d (%.1f s)"
          % (n_file, len(files), os.path.basename(f), int(m.size), int(keep.sum()),
             time.time() - t0), flush=True)

np.save(os.path.join(OUT, "os_count_t.npy"), cnt_t.reshape(17, 6))
np.save(os.path.join(OUT, "os_count_u.npy"), cnt_u.reshape(15, 10))
print("OS: files %d, pairs read %d, selected %d" % (len(files), n_pairs_read, n_sel))
print("elapsed %.1f s" % (time.time() - t0))
