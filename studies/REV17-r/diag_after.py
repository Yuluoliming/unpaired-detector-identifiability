# -*- coding: utf-8 -*-
"""Diagnostics after the rounds (not part of the deliverable)."""
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import common as C

tgt_u = np.load(os.path.join(OUT, "target_U.npy"))
var_u = np.load(os.path.join(OUT, "var_U.npy"))
tgt_t = np.load(os.path.join(OUT, "target_T.npy"))
var_t = np.load(os.path.join(OUT, "var_T.npy"))
T = np.load(os.path.join(OUT, "T.npy"))
U = np.load(os.path.join(OUT, "U_table.npy"))
hm = np.load(os.path.join(OUT, "model_hm.npy"))
hu = np.load(os.path.join(OUT, "model_hu.npy"))
cl = np.load(os.path.join(OUT, "closure.npy"))

ufree = np.zeros((15, 10), bool)
ufree[C.U_FREE, :] = True
print("target_U <= 0 bins (softer, harder, target):")
for i in range(15):
    for j in range(10):
        if tgt_u[i, j] <= 0.0:
            print("   ", (i, j), "%.3f" % tgt_u[i, j], "free" if ufree[i, j] else "fixed",
                  "U=%.3e" % U[i, j])
print("U: min %.6f max %.6f, zeros %d" % (U.min(), U.max(), int((U == 0).sum())))
print("U free region: min %.6f max %.6f" % (U[:11].min(), U[:11].max()))
print("U fixed region: min %.6f max %.6f" % (U[11:].min(), U[11:].max()))
print("target_U fixed region sum %.1f ; model hu fixed region sum %.1f"
      % (tgt_u[11:].sum(), hu[11:].sum()))
print()
print("hm/target_T over bins with target_T>50: median %.6f, min %.6f, max %.6f"
      % tuple(np.percentile(hm[tgt_t > 50] / tgt_t[tgt_t > 50], [50, 0, 100])))
print("hu/target_U over free bins with target_U>50: median %.6f, min %.6f, max %.6f"
      % tuple(np.percentile(hu[ufree & (tgt_u > 50)] / tgt_u[ufree & (tgt_u > 50)],
                            [50, 0, 100])))
print("closure:", np.array2string(cl, precision=6))
print()
print("U table (rows = softer bin, cols = harder bin):")
np.set_printoptions(precision=5, linewidth=200, suppress=False)
print(U)
print()
print("hu table:")
print(hu)
print()
print("target_U table:")
print(tgt_u)
print()
print("T table (rows = pair pT bin, cols = |y| bin):")
print(T)
print("sum w rows (no w_first?)")
