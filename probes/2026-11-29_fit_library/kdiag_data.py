# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-29_background_layer"))
import bg_layer as BL
z = np.load(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "cache.npz"))
os_Z, f_Z = z["os_Z"], z["f_Z"]
print("os_Z", os_Z.shape, " f_Z", f_Z.shape)
s = BL.SETUP["Z"]
c, win, lo, hi, x = BL.masks("Z")
MR = BL.MRES["Z"]
print("Z cells", s["cells"], "win bins", win.sum())
for j, cell in enumerate(s["cells"]):
    h = os_Z[j]
    n = h[0][win].sum()
    s1 = h[1][win].sum()
    s2 = h[2][win].sum()
    mean = MR + s1 / n
    raw = s2 / n - (s1 / n) ** 2
    print("  cell %2d  n %9.0f  mean %.4f  var %.4f  var(unbiased-less-bin %.4f)" % (cell, n, mean, raw, raw - 1.0 / 12.0))
