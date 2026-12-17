# -*- coding: utf-8 -*-
"""REV17 step 1: the sample's own angular coefficients (README 4.2), FULL sample."""
import sys
import time
import glob
import os
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV17")
import common as C

C.set_threads(8)
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV17"
GEN = r"D:\otus_program_data\ZTG1-r"
KIT = r"D:\otus_program_data\weights_background_review_kit\z"

t0 = time.time()
d, meas = C.load_coefficients(os.path.join(KIT, "coefficients_atlas.json"))
pt_edges = np.asarray(d["pt_edges"], dtype=np.float64)
y_bins = [(float(a), float(b)) for a, b in d["y_bins"]]
n_pt = len(pt_edges) - 1
n_y = len(y_bins)
print("pt_edges: %d edges, %d bins" % (len(pt_edges), n_pt))
print("y_bins  :", y_bins)

files = sorted(glob.glob(os.path.join(GEN, "full_*.bin")))
print("full files:", len(files))

sums = np.zeros((n_y, n_pt, 8), dtype=np.float64)
counts = np.zeros((n_y, n_pt), dtype=np.int64)
n_ev = 0
n_sel = 0
for k, f in enumerate(files):
    a = np.fromfile(f, dtype=np.float32).reshape(-1, 22).astype(np.float64)
    n_ev += a.shape[0]
    m = a[:, 11]
    sel = (m >= 80.0) & (m < 100.0)
    ev = a[sel]
    n_sel += ev.shape[0]
    if ev.shape[0] == 0:
        print("  %s: 0 events in 80<=m<100" % os.path.basename(f))
        continue
    c, sth, ph = C.pair_angles(ev[:, 16], ev[:, 17], ev[:, 18],
                               ev[:, 19], ev[:, 20], ev[:, 21])
    est = C.estimator_values(c, sth, ph)
    ipt = C.bin_clip(ev[:, 14], pt_edges)
    ay = np.abs(ev[:, 15])
    iy = np.full(ev.shape[0], -1, dtype=np.int64)
    for j, (lo, hi) in enumerate(y_bins):
        iy[(ay >= lo) & (ay < hi)] = j
    ok = iy >= 0
    flat = (iy[ok] * n_pt + ipt[ok]).astype(np.int64)
    nb = n_y * n_pt
    counts.reshape(-1)[:] += np.bincount(flat, minlength=nb).astype(np.int64)
    for i in range(8):
        sums.reshape(-1, 8)[:, i] += np.bincount(flat, weights=est[ok, i],
                                                 minlength=nb)
    print("  %-22s events %8d  in window %8d  (%.1f s)"
          % (os.path.basename(f), a.shape[0], ev.shape[0], time.time() - t0))

own = np.full((n_y, n_pt, 8), np.nan, dtype=np.float64)
have = counts >= 2000
own[have] = sums[have] / counts[have][:, None]

print("")
print("full sample events: %d ; in 80 <= boson mass < 100: %d" % (n_ev, n_sel))
print("bins with >= 2000 events (own coefficients): %d / %d"
      % (np.count_nonzero(have), have.size))
print("own A0 over y=0 row (first 6 pT bins):", np.array2string(own[0, :6, 0], precision=5))
print("own A4 over y=0 row (first 6 pT bins):", np.array2string(own[0, :6, 4], precision=5))
print("finite: %s" % bool(np.all(np.isfinite(own[have]))))
print("total seconds %.1f" % (time.time() - t0))

np.savez(os.path.join(OUT, "own.npz"),
         own=own, counts=counts, have=have,
         pt_edges=pt_edges, y_bins=np.array(y_bins),
         n_full_events=n_ev, n_window_events=n_sel)
print("written own.npz")
