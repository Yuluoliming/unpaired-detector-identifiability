# -*- coding: utf-8 -*-
"""REV17 step 2: A, gx, gy, gu of every row (the 24 part files, README 4.3, 6.1)."""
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
z = np.load(os.path.join(OUT, "own.npz"))
own = z["own"]
have = z["have"]
print("own loaded: %d of %d bins have own coefficients"
      % (np.count_nonzero(have), have.size))

files = sorted(glob.glob(os.path.join(GEN, "part_*.bin")))[:24]
print("part files used (first 24 in sorted order): %d" % len(files))

A_list, gx_list, gy_list, gu_list = [], [], [], []
n_row = 0
n_clip_lo = 0
n_clip_hi = 0
n_own_tiny = 0
n_nobin = 0
n_noybin = 0
for k, f in enumerate(files):
    a = np.fromfile(f, dtype=np.float32).reshape(-1, 22).astype(np.float64)
    n = a.shape[0]
    n_row += n
    # A
    c, sth, ph = C.pair_angles(a[:, 16], a[:, 17], a[:, 18],
                               a[:, 19], a[:, 20], a[:, 21])
    h = C.hfuncs(c, sth, ph)
    ipt = C.bin_clip(a[:, 14], pt_edges)
    ay = np.abs(a[:, 15])
    iy = np.full(n, -1, dtype=np.int64)
    for j, (lo, hi) in enumerate(y_bins):
        iy[(ay >= lo) & (ay < hi)] = j
    A = np.ones(n, dtype=np.float64)
    ok = (iy >= 0)
    n_noybin += int(np.count_nonzero(~ok))
    if np.any(ok):
        i = iy[ok]
        j = ipt[ok]
        hh = h[ok]
        f_meas = C.f_of(meas[i, j], hh)
        f_own = C.f_of(own[i, j], hh)
        n_own_tiny += int(np.count_nonzero(f_own < 1e-3))
        ratio = f_meas / np.maximum(f_own, 1e-3)
        n_clip_lo += int(np.count_nonzero(ratio < 0.2))
        n_clip_hi += int(np.count_nonzero(ratio > 5.0))
        A[ok] = np.clip(ratio, 0.2, 5.0)
        n_nobin += int(np.count_nonzero(~have[i, j]))
    # gx, gy, gu
    gx = np.log1p(a[:, 1])
    gy = np.abs(a[:, 2])
    lo_pt = np.minimum(a[:, 3], a[:, 7])
    hi_pt = np.maximum(a[:, 3], a[:, 7])
    gu = C.bin_clip(lo_pt, C.U_SOFT_EDGES) * 10 + C.bin_clip(hi_pt, C.U_HARD_EDGES)
    A_list.append(A)
    gx_list.append(gx)
    gy_list.append(gy)
    gu_list.append(gu.astype(np.int16))
    print("  %-22s rows %7d  A in [%.4f, %.4f]  (%.1f s)"
          % (os.path.basename(f), n, A.min(), A.max(), time.time() - t0))

A = np.concatenate(A_list)
gx = np.concatenate(gx_list)
gy = np.concatenate(gy_list)
gu = np.concatenate(gu_list)
del A_list, gx_list, gy_list, gu_list

print("")
print("rows: %d" % n_row)
print("A: min %.6f  max %.6f  mean %.6f  sum %.6f" % (A.min(), A.max(), A.mean(), A.sum()))
print("rows with the raw ratio below 0.2 (clipped to 0.2): %d" % n_clip_lo)
print("rows with the raw ratio above 5   (clipped to 5)  : %d" % n_clip_hi)
print("rows whose bin has no own coefficients (A=1)      : %d" % n_nobin)
print("rows whose f_own was below 1e-3 at least once     : %d" % n_own_tiny)
print("rows with no |y| bin (A=1)                        : %d" % n_noybin)
print("non-finite: A %s gx %s gy %s" % (not np.all(np.isfinite(A)),
                                       not np.all(np.isfinite(gx)),
                                       not np.all(np.isfinite(gy))))
print("total seconds %.1f" % (time.time() - t0))

np.savez(os.path.join(OUT, "rows.npz"), A=A, gx=gx, gy=gy, gu=gu,
         A_first=A[:200000], A_sum=A.sum())
print("written rows.npz")
