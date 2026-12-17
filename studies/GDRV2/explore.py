# -*- coding: utf-8 -*-
"""Probe the frozen interface (fsh2 through g3fit3).  Reads nothing but the libraries and the sample listing."""
import glob
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
LIB = r"C:\Users\AhrixMarin\Desktop\otus_program\task_book\G3_payload"
sys.path.insert(0, LIB)

import numpy as np
t0 = time.time()
import g3fit3 as G3
import g3fit as G

f = G3.setup(threads=8)
print("setup s", round(time.time() - t0, 1))
print("names", G.names())
print("prior_sigma", G.prior_sigma())
print("prior_sigma raw fsh2(2)", f.prior_sigma(2))
print("N_JK", f.N_JK, "N_PHI", f.N_PHI, "N_CLS", f.N_CLS, "N_MIN", f.N_MIN, "M_MU", f.M_MU, "PT_REF", f.PT_REF)
print("STEP", f.STEP, "STEP_RES", f.STEP_RES)
print("EDGES4", f.EDGES4)
for res in ("Z", "J"):
    cfg = f.RES[res]
    print(res, {k: (np.asarray(v).tolist() if k in ("cells", "win") else v) for k, v in cfg.items()})
print("CHARGE_SYMMETRIC", f.CHARGE_SYMMETRIC)
print("P_SIM", f.P_SIM)
print("P_CZ", f.P_CZ)
dc = f.data_counts()
print("data_counts keys", list(dc.keys()))
for k, v in dc.items():
    print("   ", k, np.shape(v), (np.asarray(v)[:6] if np.size(v) > 6 else v))
print("n shards", len(glob.glob(os.path.join(f.P_SIM, "part-*.npz"))))
print("shard bytes", sum(os.path.getsize(p) for p in glob.glob(os.path.join(f.P_SIM, "part-*.npz"))))
print("check_inputs", G.check_inputs())
