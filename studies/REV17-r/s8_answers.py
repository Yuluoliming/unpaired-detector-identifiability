# -*- coding: utf-8 -*-
"""Step 8: assemble answers.npz with exactly the 12 arrays of README section 7."""
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))

own = np.load(os.path.join(OUT, "own.npy")).astype(np.float64)
A_first = np.load(os.path.join(OUT, "A_first.npy")).astype(np.float64)
st = np.load(os.path.join(OUT, "A_stats.npy"))
A_sum = np.asarray(float(st[1]), dtype=np.float64)
target_T = np.load(os.path.join(OUT, "target_T.npy")).astype(np.float64)
target_U = np.load(os.path.join(OUT, "target_U.npy")).astype(np.float64)
xc = np.load(os.path.join(OUT, "xc.npy")).astype(np.float64)
yc = np.load(os.path.join(OUT, "yc.npy")).astype(np.float64)
T = np.load(os.path.join(OUT, "T.npy")).astype(np.float64)
U = np.load(os.path.join(OUT, "U_table.npy")).astype(np.float64)
closure = np.load(os.path.join(OUT, "closure.npy")).astype(np.float64)
w_first = np.load(os.path.join(OUT, "w_first.npy")).astype(np.float64)
w_sum = np.asarray(float(np.load(os.path.join(OUT, "w_sum.npy"))[0]),
                   dtype=np.float64)

arrays = dict(own=own, A_first=A_first, A_sum=A_sum, target_T=target_T,
              target_U=target_U, xc=xc, yc=yc, T=T, U=U, closure=closure,
              w_first=w_first, w_sum=w_sum)
np.savez(os.path.join(OUT, "answers.npz"), **arrays)

print("answers.npz written with %d arrays" % len(arrays))
for name in ["own", "A_first", "A_sum", "target_T", "target_U", "xc", "yc", "T",
             "U", "closure", "w_first", "w_sum"]:
    a = arrays[name]
    fin = bool(np.all(np.isfinite(a))) if a.dtype.kind == "f" else True
    print("  %-9s shape %-10s dtype %-8s finite %s  min %s  max %s"
          % (name, a.shape, a.dtype, fin,
             "%.6g" % np.nanmin(a) if a.size else "-",
             "%.6g" % np.nanmax(a) if a.size else "-"))
print("A_sum = %.6f, w_sum = %.6f" % (float(A_sum), float(w_sum)))
print("A_first: min %.6f max %.6f ; w_first: min %.6f max %.6f"
      % (A_first.min(), A_first.max(), w_first.min(), w_first.max()))
