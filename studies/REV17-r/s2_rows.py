# -*- coding: utf-8 -*-
"""Step 2: per-row angular weight A and the generator-level row quantities.

Writes A.npy, gx.npy, gy.npy, gu.npy (one entry per row, rows = first 24 part
files in sorted name order, concatenated).
"""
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

GEN = r"D:\otus_program_data\ZTG1-r"
KIT = r"D:\otus_program_data\weights_background_review_kit\z"

coef = json.load(open(os.path.join(KIT, "coefficients_atlas.json"), encoding="utf-8"))
pt_edges = np.array(coef["pt_edges"], dtype=np.float64)
y_bins = [(float(a), float(b)) for a, b in coef["y_bins"]]
NB_PT = pt_edges.size - 1
NB_Y = len(y_bins)
meas = np.array([coef["A%d" % i]["value"] for i in range(8)], dtype=np.float64)  # (8, 2, 23)

own = np.load(os.path.join(OUT, "own.npy"))
own_ok = ~np.isnan(own[:, :, 0])

files = sorted(glob.glob(os.path.join(GEN, "part_*.bin")))[:24]
nrows = int(sum(os.path.getsize(f) // (4 * 22) for f in files))
print("row files:", len(files), "rows:", nrows)

A = np.lib.format.open_memmap(os.path.join(OUT, "A.npy"), mode="w+",
                              dtype=np.float64, shape=(nrows,))
GX = np.lib.format.open_memmap(os.path.join(OUT, "gx.npy"), mode="w+",
                               dtype=np.float64, shape=(nrows,))
GY = np.lib.format.open_memmap(os.path.join(OUT, "gy.npy"), mode="w+",
                               dtype=np.float64, shape=(nrows,))
GU = np.lib.format.open_memmap(os.path.join(OUT, "gu.npy"), mode="w+",
                               dtype=np.int16, shape=(nrows,))

t0 = time.time()
off = 0
A_sum = 0.0
A_min = np.inf
A_max = -np.inf
n_at_lo = 0
n_at_hi = 0
n_no_bin = 0
for k, f in enumerate(files):
    a = np.fromfile(f, dtype=np.float32).reshape(-1, 22).astype(np.float64)
    n = a.shape[0]
    ay = np.abs(a[:, 15])
    yb = np.full(n, -1, dtype=np.int64)
    for j, (lo, hi) in enumerate(y_bins):
        yb[(ay >= lo) & (ay < hi)] = j
    pb = C.clipbin(a[:, 14], pt_edges)
    has = (yb >= 0) & own_ok[np.maximum(yb, 0), pb]

    Arow = np.ones(n, dtype=np.float64)
    idx = np.nonzero(has)[0]
    if idx.size:
        c, phi, sth, s2t = C.angles(a[idx, 16], a[idx, 17], a[idx, 18],
                                    a[idx, 19], a[idx, 20], a[idx, 21])
        fmeas = C.f_dist(c, phi, meas[:, yb[idx], pb[idx]])
        fown = C.f_dist(c, phi, own[yb[idx], pb[idx], :].T)
        Arow[idx] = np.clip(fmeas / np.maximum(fown, 1e-3), 0.2, 5.0)
    A[off:off + n] = Arow
    GX[off:off + n] = np.log1p(a[:, 1])
    GY[off:off + n] = np.abs(a[:, 2])
    GU[off:off + n] = C.ubin_of(np.minimum(a[:, 3], a[:, 7]),
                                np.maximum(a[:, 3], a[:, 7]))
    A_sum += float(Arow.sum())
    A_min = min(A_min, float(Arow.min()))
    A_max = max(A_max, float(Arow.max()))
    n_at_lo += int(np.count_nonzero(Arow == 0.2))
    n_at_hi += int(np.count_nonzero(Arow == 5.0))
    n_no_bin += n - idx.size
    off += n
    print("  %2d/%d %s: rows %d (%.1f s)" % (k + 1, len(files),
                                             os.path.basename(f), n, time.time() - t0),
          flush=True)

for arr in (A, GX, GY, GU):
    arr.flush()
del A, GX, GY, GU

np.save(os.path.join(OUT, "A_first.npy"), np.asarray(
    np.lib.format.open_memmap(os.path.join(OUT, "A.npy"), mode="r")[:200000]).copy())
np.save(os.path.join(OUT, "A_stats.npy"),
        np.array([nrows, A_sum, A_min, A_max, n_at_lo, n_at_hi, n_no_bin],
                 dtype=np.float64))
print("rows %d, A sum %.6f, A min %.6f, A max %.6f" % (nrows, A_sum, A_min, A_max))
print("rows at 0.2: %d, at 5: %d, no bin (A=1): %d" % (n_at_lo, n_at_hi, n_no_bin))
print("elapsed %.1f s" % (time.time() - t0))
