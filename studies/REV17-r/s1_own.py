# -*- coding: utf-8 -*-
"""Step 1: the sample's own angular coefficients (README section 4.2)."""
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
print("pt_edges", pt_edges.size, "->", NB_PT, "bins; y_bins", y_bins)

t0 = time.time()
files = sorted(glob.glob(os.path.join(GEN, "full_*.bin")))
print("full files:", len(files))
sums = np.zeros((NB_Y, NB_PT, 8), dtype=np.float64)
counts = np.zeros((NB_Y, NB_PT), dtype=np.int64)
n_events = 0
n_in_window = 0
for k, f in enumerate(files):
    a = np.fromfile(f, dtype=np.float32).reshape(-1, 22).astype(np.float64)
    n_events += a.shape[0]
    m = a[:, 11]
    sel = (m >= 80.0) & (m < 100.0)
    n_in_window += int(np.count_nonzero(sel))
    a = a[sel]
    c, phi, sth, s2t = C.angles(a[:, 16], a[:, 17], a[:, 18],
                                a[:, 19], a[:, 20], a[:, 21])
    est = np.stack([
        4.0 - 10.0 * c * c,
        5.0 * s2t * np.cos(phi),
        10.0 * sth * sth * np.cos(2.0 * phi),
        4.0 * sth * np.cos(phi),
        4.0 * c,
        5.0 * sth * sth * np.sin(2.0 * phi),
        5.0 * s2t * np.sin(phi),
        4.0 * sth * np.sin(phi),
    ], axis=1)  # (n, 8)
    ay = np.abs(a[:, 15])
    yb = np.full(a.shape[0], -1, dtype=np.int64)
    for j, (lo, hi) in enumerate(y_bins):
        mm = (ay >= lo) & (ay < hi)
        yb[mm] = j
    pb = C.clipbin(a[:, 14], pt_edges)
    good = yb >= 0
    flat = yb[good] * NB_PT + pb[good]
    for i in range(8):
        sums[:, :, i] += np.bincount(flat, weights=est[good, i],
                                     minlength=NB_Y * NB_PT).reshape(NB_Y, NB_PT)
    counts += np.bincount(flat, minlength=NB_Y * NB_PT).reshape(NB_Y, NB_PT).astype(np.int64)
    print("  %2d/%d %s: events %d, in window %d, chosen %d (%.1f s)"
          % (k + 1, len(files), os.path.basename(f), a.shape[0], int(np.sum(sel)),
             int(good.sum()), time.time() - t0), flush=True)

own = np.full((NB_Y, NB_PT, 8), np.nan, dtype=np.float64)
own[counts >= 2000] = sums[counts >= 2000] / counts[counts >= 2000, None]
np.save(os.path.join(OUT, "own.npy"), own)
np.save(os.path.join(OUT, "own_counts.npy"), counts)
print("full sample events:", n_events, "in 80<=mass<100:", n_in_window)
print("bins with own coefficients (>=2000 events):", int(np.count_nonzero(counts >= 2000)),
      "of", NB_Y * NB_PT)
print("bins with fewer events (NaN):", int(np.count_nonzero(counts < 2000)))
print("counts min/max over bins with own coefficients:",
      int(counts[counts >= 2000].min()), int(counts.max()))
print("elapsed %.1f s" % (time.time() - t0))
