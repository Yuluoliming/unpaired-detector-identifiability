# -*- coding: utf-8 -*-
"""Step 6: the targets from the data (combine OS and SS) and the nodes of T."""
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import common as C

t0 = time.time()
os_t = np.load(os.path.join(OUT, "os_count_t.npy")).astype(np.float64)
os_u = np.load(os.path.join(OUT, "os_count_u.npy")).astype(np.float64)
sk_t = np.load(os.path.join(OUT, "ss_k_t.npy"))
sk2_t = np.load(os.path.join(OUT, "ss_k2_t.npy"))
sk_u = np.load(os.path.join(OUT, "ss_k_u.npy"))
sk2_u = np.load(os.path.join(OUT, "ss_k2_u.npy"))

tgt_t = os_t - sk_t
var_t = os_t + sk2_t
tgt_u = os_u - sk_u
var_u = os_u + sk2_u
np.save(os.path.join(OUT, "target_T.npy"), tgt_t)
np.save(os.path.join(OUT, "target_U.npy"), tgt_u)
np.save(os.path.join(OUT, "var_T.npy"), var_t)
np.save(os.path.join(OUT, "var_U.npy"), var_u)
print("target_T: sum %.1f, min %.1f, max %.1f, bins with target>50: %d, negative: %d"
      % (tgt_t.sum(), tgt_t.min(), tgt_t.max(), int((tgt_t > 50).sum()),
         int((tgt_t < 0).sum())))
print("target_U: sum %.1f, min %.1f, max %.1f, bins with target>50: %d, negative: %d"
      % (tgt_u.sum(), tgt_u.min(), tgt_u.max(), int((tgt_u > 50).sum()),
         int((tgt_u < 0).sum())))
print("var_T: sum %.1f ; var_U: sum %.1f" % (var_t.sum(), var_u.sum()))

A = np.load(os.path.join(OUT, "A.npy"), mmap_mode="r")
idx = np.load(os.path.join(OUT, "draw_idx.npy"))
tbin = np.load(os.path.join(OUT, "draw_tbin.npy")).astype(np.int64)
gx = np.load(os.path.join(OUT, "draw_gx.npy"))
absy = np.load(os.path.join(OUT, "draw_absy.npy"))
wdraw = np.asarray(A[idx], dtype=np.float64)
print("pair-draw weight sum %.3f ; negative or zero weights: %d"
      % (float(wdraw.sum()), int(np.count_nonzero(wdraw <= 0))))

# ---- xc: weighted mean of ln(1+pt) per T bin
sw = np.bincount(tbin, weights=wdraw, minlength=102)
swg = np.bincount(tbin, weights=wdraw * gx, minlength=102)
n_draw = np.bincount(tbin, minlength=102)
xc_flat = np.full(102, np.nan)
ok = sw > 0
xc_flat[ok] = swg[ok] / sw[ok]
for i in range(17):
    for j in range(6):
        b = i * 6 + j
        if not ok[b]:
            xc_flat[b] = np.log1p(np.sqrt(max(C.T_PT_EDGES[i], 0.5)
                                          * min(C.T_PT_EDGES[i + 1], 300.0)))
xc = xc_flat.reshape(17, 6)

# ---- yc: weighted mean of absy per |y| bin
iy = C.clipbin(absy, C.T_Y_EDGES)
swy = np.bincount(iy, weights=wdraw, minlength=6)
sway = np.bincount(iy, weights=wdraw * absy, minlength=6)
yc = np.full(6, np.nan)
for j in range(6):
    yc[j] = sway[j] / swy[j] if swy[j] > 0 else 0.5 * (C.T_Y_EDGES[j] + C.T_Y_EDGES[j + 1])
np.save(os.path.join(OUT, "xc.npy"), xc)
np.save(os.path.join(OUT, "yc.npy"), yc)
print("T bins without pair-draws (fallback used): %d" % int((n_draw == 0).sum()))
print("y bins without pair-draws: %d" % int(np.count_nonzero(swy == 0)))
print("xc monotone increasing in the pT bin, per |y| bin:",
      [bool(np.all(np.diff(xc[:, j]) > 0)) for j in range(6)])
print("min diff of xc:", [float(np.min(np.diff(xc[:, j]))) for j in range(6)])
print("yc:", np.array2string(yc, precision=5))
print("elapsed %.1f s" % (time.time() - t0))
