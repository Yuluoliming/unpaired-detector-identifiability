# -*- coding: utf-8 -*-
"""Search the chunking/RNG convention under which the frozen GPU code reproduces the kit's reference models."""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
LIB = r"C:\Users\AhrixMarin\Desktop\otus_program\task_book\G3_payload"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\GDRV2"
KIT = r"D:\otus_program_data\gdrv2_kit"
sys.path.insert(0, LIB)
import numpy as np
import importlib
import g3fit3 as G3

with np.load(OUT + r"\pool_z.npz") as z:
    pool = {k: z[k] for k in z.files}
pool["n"] = int(pool["n"])
with np.load(KIT + r"\ref1.npz") as z:
    c1 = z["sums0_Z"].sum(axis=(0, 1))[:, 9]
with np.load(KIT + r"\ref2.npz") as z:
    c2 = z["sums0_Z"].sum(axis=(0, 1))[:, 9]

import g3fit3_gpu as GPU

GPU.setup()
PZ = GPU.pool_to_device(pool)
print("target ref1 counts", c1[:5], c1.sum())
print("target ref2 counts", c2[:5], c2.sum(), flush=True)

for rng in ("numpy", "torch"):
    GPU.RNG = rng
    for piece in (60000, 100000, 200000, 250000, 500000, 812985, 1000000, 2000000):
        try:
            m = GPU.reference_model("Z", PZ, [G3.SEEDS["ref2"]], piece=piece)
            s = GPU.model_sums(m, None, split=True)
            a = s.sum(axis=(0, 1))[:, 9]
            ok2 = bool(np.array_equal(a, c2))
            dl = float(np.max(np.abs(a - c2)))
            print(rng, piece, "ref2 exact", ok2, "max|dc|", dl, "sum", int(a.sum()), flush=True)
            GPU.free(m)
            if ok2:
                m = GPU.reference_model("Z", PZ, [G3.SEEDS["ref1"]], piece=piece)
                s = GPU.model_sums(m, None, split=True)
                a = s.sum(axis=(0, 1))[:, 9]
                print("   ref1 exact with same convention:", bool(np.array_equal(a, c1)), flush=True)
                GPU.free(m)
        except Exception as exc:
            print(rng, piece, "failed", type(exc).__name__, exc)
