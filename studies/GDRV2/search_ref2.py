# -*- coding: utf-8 -*-
"""One more search: several chunk sizes on the Z first reference model, and a resampling variant."""
import sys

sys.stdout.reconfigure(encoding="utf-8")
LIB = r"C:\Users\AhrixMarin\Desktop\otus_program\task_book\G3_payload"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\GDRV2"
KIT = r"D:\otus_program_data\gdrv2_kit"
sys.path.insert(0, LIB)
import numpy as np
import g3fit3 as G3
import g3fit3_gpu as GPU

with np.load(OUT + r"\pool_z.npz") as z:
    pool = {k: z[k] for k in z.files}
pool["n"] = int(pool["n"])
with np.load(KIT + r"\ref1.npz") as z:
    k0 = z["sums0_Z"]
c1 = k0.sum(axis=(0, 1))
GPU.setup()
PZ = GPU.pool_to_device(pool)
best = None
for piece in (10000, 20000, 30000, 40000, 50000, 75000, 120000, 150000, 300000, 400000, 600000, 162597):
    m = GPU.reference_model("Z", PZ, [G3.SEEDS["ref1"]], piece=piece)
    s = GPU.model_sums(m, None, split=True)
    a = s.sum(axis=(0, 1))
    ok = bool(np.array_equal(a, c1))
    d = int(np.max(np.abs(a[:, 9] - c1[:, 9])))
    print("piece", piece, "exact", ok, "max|dc|", d, flush=True)
    GPU.free(m)
    if ok:
        break
