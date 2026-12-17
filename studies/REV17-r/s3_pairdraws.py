# -*- coding: utf-8 -*-
"""Step 3: per pair-draw quantities from the detector-simulation output."""
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import common as C

KIT = r"D:\otus_program_data\weights_background_review_kit\z"
t0 = time.time()
z = np.load(os.path.join(KIT, "kernel_pairs.npz"))
idx = np.asarray(z["idx"], dtype=np.int64)
pt = np.asarray(z["pt"], dtype=np.float64)
absy = np.asarray(z["absy"], dtype=np.float64)
lo = np.asarray(z["lo"], dtype=np.float64)
hi = np.asarray(z["hi"], dtype=np.float64)
print("pair-draws:", idx.size)
print("idx min %d max %d ; lo min %.3f max %.3f ; hi min %.3f max %.3f"
      % (idx.min(), idx.max(), lo.min(), lo.max(), hi.min(), hi.max()))
print("pt min %.3f max %.3f ; absy min %.3f max %.3f"
      % (pt.min(), pt.max(), absy.min(), absy.max()))

tbin = C.tbin_of(pt, absy).astype(np.int8)
ubin = C.ubin_of(lo, hi).astype(np.int16)
gx = np.log1p(pt)

np.save(os.path.join(OUT, "draw_idx.npy"), idx)
np.save(os.path.join(OUT, "draw_tbin.npy"), tbin)
np.save(os.path.join(OUT, "draw_ubin.npy"), ubin)
np.save(os.path.join(OUT, "draw_gx.npy"), gx)
np.save(os.path.join(OUT, "draw_absy.npy"), absy)

print("T bins used:", int(np.unique(tbin).size), "of 102")
print("U bins used:", int(np.unique(ubin).size), "of 150")
print("free U bins used:", int(np.unique(ubin)[np.unique(ubin) // 10 < 11].size))
print("elapsed %.1f s" % (time.time() - t0))
