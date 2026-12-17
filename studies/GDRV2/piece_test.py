# -*- coding: utf-8 -*-
"""Which chunk size reproduces the kit's first reference model?  Try several on the GPU and one on the CPU."""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
LIB = r"C:\Users\AhrixMarin\Desktop\otus_program\task_book\G3_payload"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\GDRV2"
KIT = r"D:\otus_program_data\gdrv2_kit"
sys.path.insert(0, LIB)

import numpy as np
import g3fit3 as G3
import g3fit3_gpu as GPU

print("setup", flush=True)
f = GPU.setup()
with np.load(OUT + r"\pool_z.npz") as z:
    pool = {k: z[k] for k in z.files}
pool["n"] = int(pool["n"])
PZ = GPU.pool_to_device(pool)
with np.load(KIT + r"\ref1.npz") as z:
    k0, kpm = z["sums0_Z"], z["sums_pm_Z"]
print("kit sums0 total entries", k0.sum(axis=(0, 1))[:, 9].sum(), "per bin first", k0.sum(axis=(0, 1))[:4, 9])

for piece in (60000, 2000000, 100000):
    t0 = time.time()
    m = GPU.reference_model("Z", PZ, [G3.SEEDS["ref1"]], piece=piece)
    s0 = GPU.model_sums(m, None, split=True)
    d = np.abs(s0 - k0) / np.maximum(np.abs(k0), 1e-30)
    print("piece", piece, "s", round(time.time() - t0, 1), "identical", np.array_equal(s0, k0),
          "max rel", float(np.nanmax(d)), "n entries", s0.sum(axis=(0, 1))[:, 9].sum(), flush=True)
    GPU.free(m)

# CPU path with g3fit3's default piece
import g3fit3 as C
print("cpu piece", C.PIECE, flush=True)
t0 = time.time()
mc = C.reference_model("Z", pool, [G3.SEEDS["ref1"]])
s0c = C.reference_arrays(mc)["sums0"]
d = np.abs(s0c - k0) / np.maximum(np.abs(k0), 1e-30)
print("CPU default: s", round(time.time() - t0, 1), "identical", np.array_equal(s0c, k0), "max rel", float(np.nanmax(d)))
