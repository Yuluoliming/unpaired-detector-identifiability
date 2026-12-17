# -*- coding: utf-8 -*-
"""REV17 step 3: the targets from the data (README 5)."""
import sys
import time
import glob
import os
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV17")
import common as C

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV17"
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
KIT = r"D:\otus_program_data\weights_background_review_kit\z"
CELLS = [4, 8, 9, 13, 14, 19]

t0 = time.time()
kmap = C.load_k(os.path.join(KIT, "k_same_sign_per_cell.json"))
print("k per cell:", {c: round(kmap[c], 6) for c in CELLS})

target_T = np.zeros((17, 6), dtype=np.float64)
var_T = np.zeros((17, 6), dtype=np.float64)
target_U = np.zeros((15, 10), dtype=np.float64)
var_U = np.zeros((15, 10), dtype=np.float64)

wanted = np.zeros(20, dtype=bool)
for c in CELLS:
    wanted[c] = True


def accumulate(files, sign, kvals, counts):
    for f in files:
        d = np.load(f, allow_pickle=True)
        nm = np.asarray(d["nMuon"]).astype(np.int64)
        m = np.asarray(d["m"], dtype=np.float64)
        pt1 = np.asarray(d["pt1"], dtype=np.float64)
        eta1 = np.asarray(d["eta1"], dtype=np.float64)
        pt2 = np.asarray(d["pt2"], dtype=np.float64)
        eta2 = np.asarray(d["eta2"], dtype=np.float64)
        pt = np.asarray(d["pt"], dtype=np.float64)
        y = np.asarray(d["y"], dtype=np.float64)
        sel = (nm == 2) & (m >= 81.0) & (m < 101.0)
        cell = np.full(m.shape, -1, dtype=np.int64)
        cell[sel] = C.cell_of(pt1[sel], eta1[sel], pt2[sel], eta2[sel])
        sel &= wanted[np.maximum(cell, 0)]
        counts[0] += int(m.size)
        counts[1] += int(np.count_nonzero(sel))
        if not np.any(sel):
            print("  %-16s %8d pairs, 0 selected" % (os.path.basename(f), m.size))
            continue
        tb = (C.bin_clip(pt[sel], C.T_PT_EDGES) * 6
              + C.bin_clip(np.abs(y[sel]), C.T_Y_EDGES))
        lo = np.minimum(pt1[sel], pt2[sel])
        hi = np.maximum(pt1[sel], pt2[sel])
        ub = (C.bin_clip(lo, C.U_SOFT_EDGES) * 10
              + C.bin_clip(hi, C.U_HARD_EDGES))
        k = np.array([kmap[int(c)] for c in cell[sel]], dtype=np.float64) * sign
        target_T.reshape(-1)[:] += np.bincount(tb, weights=k, minlength=102)
        var_T.reshape(-1)[:] += np.bincount(tb, weights=np.abs(k), minlength=102)
        target_U.reshape(-1)[:] += np.bincount(ub, weights=k, minlength=150)
        var_U.reshape(-1)[:] += np.bincount(ub, weights=np.abs(k), minlength=150)
        print("  %-16s %8d pairs, %8d selected, %4d cells  (%.1f s)"
              % (os.path.basename(f), m.size, np.count_nonzero(sel),
                 len(np.unique(cell[sel])), time.time() - t0))


os_files = sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1\part-*.npz")))
ss_files = sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_ss_v1\part-*.npz")))
print("OS files %d ; SS files %d" % (len(os_files), len(ss_files)))

cnt_os = np.zeros(2, dtype=np.int64)
cnt_ss = np.zeros(2, dtype=np.int64)
print("OS:")
accumulate(os_files, +1.0, kmap, cnt_os)
print("SS:")
accumulate(ss_files, -1.0, kmap, cnt_ss)

print("")
print("OS pairs read %d ; selected %d" % (cnt_os[0], cnt_os[1]))
print("SS pairs read %d ; selected %d" % (cnt_ss[0], cnt_ss[1]))
print("target_T total %.6f ; var_T total %.6f (OS count + sum k^2 over SS)"
      % (target_T.sum(), var_T.sum()))
print("target_T >= 0 bins: %d/%d" % (np.count_nonzero(target_T >= 0), target_T.size))
print("target_U >= 0 bins: %d/%d" % (np.count_nonzero(target_U >= 0), target_U.size))
print("non-finite: %s" % (not (np.all(np.isfinite(target_T)) and np.all(np.isfinite(var_T))
                              and np.all(np.isfinite(target_U)) and np.all(np.isfinite(var_U)))))
print("total seconds %.1f" % (time.time() - t0))

np.savez(os.path.join(OUT, "data.npz"),
         target_T=target_T, var_T=var_T, target_U=target_U, var_U=var_U,
         n_os_read=cnt_os[0], n_os_sel=cnt_os[1],
         n_ss_read=cnt_ss[0], n_ss_sel=cnt_ss[1])
print("written data.npz")
