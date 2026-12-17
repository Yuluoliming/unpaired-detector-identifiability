# -*- coding: utf-8 -*-
"""How far is the rebuilt first reference model from the kit's?"""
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

f = GPU.setup()
with np.load(OUT + r"\pool_z.npz") as z:
    pool = {k: z[k] for k in z.files}
pool["n"] = int(pool["n"])
PZ = GPU.pool_to_device(pool)
with np.load(KIT + r"\ref1.npz") as z:
    k0 = z["sums0_Z"]
m = GPU.reference_model("Z", PZ, [G3.SEEDS["ref1"]], piece=60000)
s0 = GPU.model_sums(m, None, split=True)
a, b = s0.sum(axis=(0, 1)), k0.sum(axis=(0, 1))
print("counts: n differing bins", int(np.count_nonzero(a[:, 9] != b[:, 9])), "max |diff| entries",
      float(np.max(np.abs(a[:, 9] - b[:, 9]))), "sum diff", float(np.sum(a[:, 9] - b[:, 9])))
print("bins with kit count > 1000:", int(np.count_nonzero(b[:, 9] > 1000)))
for c in (0, 1, 2, 5):
    d = np.abs(a[:, c] - b[:, c]) / np.maximum(np.abs(b[:, c]), 1e-300)
    big = b[:, 9] > 1000
    print("col", c, "max rel (all)", float(np.nanmax(d)), "max rel (busy bins)", float(np.nanmax(d[big])))
# is it a global mass shift?  compare mean mass per busy bin
mb, mm = b[:, 1] / b[:, 0] + 91.1876, a[:, 1] / a[:, 0] + 91.1876
busy = b[:, 9] > 10000
print("mean mass diff per busy bin: max", float(np.max(np.abs(mm - mb)[busy])), "rms",
      float(np.sqrt(np.mean((mm - mb)[busy] ** 2))))
print("counts diff on busy bins: max", float(np.max(np.abs(a[:, 9] - b[:, 9])[busy])))
GPU.free(m)
