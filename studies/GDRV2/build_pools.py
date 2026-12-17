# -*- coding: utf-8 -*-
"""Build the pools, save them in OUT, rebuild the first reference model and compare with the kit (S1 item 4 +
a check of the whole pool/draw construction)."""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
LIB = r"C:\Users\AhrixMarin\Desktop\otus_program\task_book\G3_payload"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\GDRV2"
KIT = r"D:\otus_program_data\gdrv2_kit"
sys.path.insert(0, LIB)

import numpy as np

t0 = time.time()
import g3fit3 as G3
import g3fit as G
import g3fit2 as G2
import g3fit3_gpu as GPU

f = GPU.setup()
print("setup s", round(time.time() - t0, 1), "cuda", __import__("torch").cuda.get_device_name(0))
print("gpu mem", round(__import__("torch").cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")

def save_pool(path, p):
    np.savez(path, **{k: np.asarray(v) for k, v in p.items()})


def load_pool(path):
    with np.load(path) as z:
        p = {k: z[k] for k in z.files}
    p["n"] = int(p["n"])
    return p


t0 = time.time()
if os.path.exists(os.path.join(OUT, "pool_z.npz")):
    pool, info, pj = load_pool(os.path.join(OUT, "pool_z.npz")), {}, load_pool(os.path.join(OUT, "pool_j.npz"))
    print("pools loaded", round(time.time() - t0, 1))
else:
    pool, info = G3.build_pool_z()
    print("pool Z s", round(time.time() - t0, 1))
    for k, v in info.items():
        print("   info", k, v)
    pj = G3.pool_j()
    save_pool(os.path.join(OUT, "pool_z.npz"), pool)
    save_pool(os.path.join(OUT, "pool_j.npz"), pj)
print("pool Z n", pool["n"], "nF", int(pool["inF"].sum()), "pool J n", pj["n"], "w sum", float(pj["w"].sum()),
      "eff", float(pj["w"].sum() ** 2 / (pj["w"] ** 2).sum()))

# ---- rebuild the first reference model and compare with the kit
PZ, PJ = GPU.pool_to_device(pool), GPU.pool_to_device(pj)
with np.load(os.path.join(KIT, "ref1.npz")) as z:
    kit = {k: z[k] for k in z.files}

res_out = {}
for res, P in (("Z", PZ), ("J", PJ)):
    t0 = time.time()
    m = GPU.reference_model(res, P, [G3.SEEDS["ref1"]])
    t1 = time.time()
    arr = GPU.reference_arrays(m)
    t2 = time.time()
    s0, pm = arr["sums0"], arr["sums_pm"]
    same0 = np.array_equal(s0, kit["sums0_" + res])
    samepm = np.array_equal(pm, kit["sums_pm_" + res])
    d0 = float(np.max(np.abs(s0 - kit["sums0_" + res]) / np.maximum(np.abs(kit["sums0_" + res]), 1e-30)))
    dpm = float(np.max(np.abs(pm - kit["sums_pm_" + res]) / np.maximum(np.abs(kit["sums_pm_" + res]), 1e-30)))
    print(res, "model s", round(t1 - t0, 1), "arrays s", round(t2 - t1, 1), "sums0 identical", same0,
          "sums_pm identical", samepm, "max rel diff", d0, dpm,
          "w_total", arr["w_total"], kit["w_total_" + res], "n_pairs", arr["n_pairs"], kit["n_pairs_" + res])
    res_out[res] = {"identical": bool(same0 and samepm), "max_rel_sum0": d0, "max_rel_pm": dpm}
    GPU.free(m)

# ---- one model_sums pass timing on a model of a pseudo-experiment size
t0 = time.time()
m = GPU.make_model("Z", PZ, G3.draw_pairs(pool, 385185, np.random.default_rng([123, 5])), [123])
t1 = time.time()
s = GPU.model_sums(m, None)
t2 = time.time()
s2 = GPU.model_sums(m, {"a_g0": 1e-3})
t3 = time.time()
print("PE-size Z model build s", round(t1 - t0, 1), "eval s", round(t2 - t1, 2), round(t3 - t2, 2), s.shape)
GPU.free(m)
m = GPU.make_model("J", PJ, G3.draw_pairs(pj, 145089, np.random.default_rng([123, 5])), [123])
t1 = time.time()
s = GPU.model_sums(m, None)
t2 = time.time()
print("PE-size J model s", round(t1 - t0, 1), "eval", round(t2 - t1, 2), s.shape)
GPU.free(m)
print("DONE", res_out)

