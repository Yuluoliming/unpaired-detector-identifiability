# -*- coding: utf-8 -*-
"""REV17 step 4: nodes, the two tables, closure, answers.npz (README 6, 7)."""
import sys
import time
import os
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV17")
import common as C

C.set_threads(8)
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV17"
KIT = r"D:\otus_program_data\weights_background_review_kit\z"

t0 = time.time()
rows = np.load(os.path.join(OUT, "rows.npz"))
A = rows["A"]
gx = rows["gx"]
gy = rows["gy"]
gu = rows["gu"].astype(np.int64)
n_row = A.size
data = np.load(os.path.join(OUT, "data.npz"))
target_T = data["target_T"]
var_T = data["var_T"]
target_U = data["target_U"]
var_U = data["var_U"]
kp = np.load(os.path.join(KIT, "kernel_pairs.npz"))
idx = kp["idx"].astype(np.int64)
pt_d = kp["pt"].astype(np.float64)
absy_d = kp["absy"].astype(np.float64)
lo_d = kp["lo"].astype(np.float64)
hi_d = kp["hi"].astype(np.float64)
n_draw = idx.size
print("rows %d ; pair-draws %d ; idx in [%d, %d]"
      % (n_row, n_draw, idx.min(), idx.max()))
print("target_T>50 bins: %d/%d ; target_U>50 bins: %d/%d"
      % (np.count_nonzero(target_T > 50), target_T.size,
         np.count_nonzero(target_U > 50), target_U.size))

tbin_d = (C.bin_clip(pt_d, C.T_PT_EDGES) * 6 + C.bin_clip(absy_d, C.T_Y_EDGES)).astype(np.int64)
ubin_d = (C.bin_clip(lo_d, C.U_SOFT_EDGES) * 10 + C.bin_clip(hi_d, C.U_HARD_EDGES)).astype(np.int64)
ybin_d = C.bin_clip(absy_d, C.T_Y_EDGES).astype(np.int64)

A_d = A[idx]
gx_d = gx[idx]
gy_d = gy[idx]
gu_d = gu[idx]

# ---- nodes xc, yc (README 6.2)
wsum_T = np.bincount(tbin_d, weights=A_d, minlength=102).reshape(17, 6)
wx_T = np.bincount(tbin_d, weights=A_d * gx_d, minlength=102).reshape(17, 6)
wsum_y = np.bincount(ybin_d, weights=A_d, minlength=6)
wy = np.bincount(ybin_d, weights=A_d * absy_d, minlength=6)
xc = np.full((17, 6), np.nan, dtype=np.float64)
for i in range(17):
    lo = C.T_PT_EDGES[i]
    hi = C.T_PT_EDGES[i + 1]
    fb = np.log1p(np.sqrt(max(lo, 0.5) * min(hi, 300.0)))
    for j in range(6):
        xc[i, j] = wx_T[i, j] / wsum_T[i, j] if wsum_T[i, j] > 0 else fb
yc = np.where(wsum_y > 0, wy / np.where(wsum_y > 0, wsum_y, 1.0),
              0.5 * (C.T_Y_EDGES[:-1] + C.T_Y_EDGES[1:]))
n_fb_x = int(np.count_nonzero(wsum_T == 0))
n_fb_y = int(np.count_nonzero(wsum_y == 0))
print("xc range [%.6f, %.6f] ; yc = %s"
      % (xc.min(), xc.max(), np.array2string(yc, precision=4)))
print("empty T bins (fallback nodes): %d ; empty |y| bins: %d" % (n_fb_x, n_fb_y))
for j in range(6):
    if np.any(np.diff(xc[:, j]) <= 0):
        print("  WARNING: xc column %d is not strictly increasing" % j)

# ---- the 20 rounds
prep_d = C.t_row_prep(gx_d, gy_d, xc, yc)
print("prep done (%.1f s)" % (time.time() - t0))
T, U, ch_T, ch_U, hm, hu, w_d, ch_Tp, ch_Up, ch_Ub = C.adjust_tables(
    prep_d, A_d, gu_d, tbin_d, ubin_d, target_T, target_U, n_rounds=20)
print("rounds done (%.1f s)" % (time.time() - t0))
print("max relative change of T per round:", np.array2string(np.array(ch_T), precision=6))
print("max relative change of U per round:", np.array2string(np.array(ch_U), precision=6))
print("max relative change of U per round (bins with target_U > 0):",
      np.array2string(np.array(ch_Up), precision=6))
print("max relative change of U per round (free bins with target_U > 50):",
      np.array2string(np.array(ch_Ub), precision=6))
print("U bins with target_U <= 0 among the free ones: %d"
      % np.count_nonzero((target_U[:11, :] <= 0)))
print("T after rounds: min %.6f max %.6f ; U: min %.6f max %.6f"
      % (T.min(), T.max(), U.min(), U.max()))
print("U free-bin median %.6f ; U fixed bins unchanged: %s"
      % (np.median(U[:11, :]), np.allclose(U[11:, :], 1.0)))

# ---- closure
cl = C.closure_views(target_T, hm, var_T) + C.closure_views(target_U, hu, var_U)
closure = np.array([a for a, b in cl], dtype=np.float64)
print("closure (pair pT, |y|, softer, harder): %s"
      % np.array2string(closure, precision=4))
print("bins used in each view: %s" % [b for a, b in cl])

# ---- w_row over all rows, chunked
w_first = None
w_sum = 0.0
Uf = U.reshape(-1)
CH = 2000000
for s in range(0, n_row, CH):
    e = min(s + CH, n_row)
    pr = C.t_row_prep(gx[s:e], gy[s:e], xc, yc)
    wv = A[s:e] * C.t_row_eval(T, pr) * Uf[gu[s:e]]
    if s == 0:
        w_first = wv[:200000].copy()
    w_sum += float(np.sum(wv))
print("w_sum = %.6f ; w_first[:3] = %s" % (w_sum, np.array2string(w_first[:3], precision=6)))
bad = {"A": not np.all(np.isfinite(A)),
       "xc": not np.all(np.isfinite(xc)),
       "yc": not np.all(np.isfinite(yc)),
       "T": not np.all(np.isfinite(T)),
       "U": not np.all(np.isfinite(U)),
       "closure": not np.all(np.isfinite(closure)),
       "w_first": not np.all(np.isfinite(w_first)),
       "w_sum": not np.isfinite(w_sum)}
print("any non-finite:", bad)
print("total seconds %.1f" % (time.time() - t0))

np.savez(os.path.join(OUT, "answers.npz"),
         own=np.load(os.path.join(OUT, "own.npz"))["own"],
         A_first=rows["A_first"], A_sum=rows["A_sum"],
         target_T=target_T, target_U=target_U,
         xc=xc, yc=yc, T=T, U=U, closure=closure,
         w_first=w_first, w_sum=w_sum)
print("written answers.npz")
