# -*- coding: utf-8 -*-
"""Smoke: two pseudo-experiments of one run, to measure the time and to see the numbers."""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D
import g3fit3 as G3
import g3fit as G
import g3fit3_gpu as GPU

NAME = sys.argv[1] if len(sys.argv) > 1 else "K_a_g0_1"
NPE = int(sys.argv[2]) if len(sys.argv) > 2 else 2
with open(os.path.join(D.OUT, "centres.json"), encoding="utf-8") as fh:
    CENT = json.load(fh)
rec = CENT["runs"][NAME]
D.setup()
pools_h, pools_d = D.pools()
cfg = D.build(rec["config"])
which, used = cfg["which"], cfg["used"]
theta_star, m = np.asarray(rec["theta"]), np.asarray(rec["m"])
t0 = time.time()
for b in range(NPE):
    seed = [int(rec["seed"]), b]
    t1 = time.time()
    obs = {res: GPU.pseudo_data(res, pools_d[res], cfg["n_d"][res], theta_star, seed + [1, i])
           for i, res in enumerate(which)}
    t2 = time.time()
    models = {res: GPU.model_for_pe(res, pools_d[res], seed + [2, i]) for i, res in enumerate(which)}
    t3 = time.time()
    fit = G3.fit3(G.flat(obs, used), D.stat_fn_of(cfg, models), cfg["J"], cfg["C"], cfg["prior"], cfg["err"],
                  recompute=D.recompute_cb(cfg))
    t4 = time.time()
    print("pe", b, "data %.1f model %.1f fit %.1f evals %d fits %d conv %d recomputed %d" %
          (t2 - t1, t3 - t2, t4 - t3, fit["evals"], fit["n_fits"], fit["converged"], fit["recomputed"]))
    print("   pull", np.round((fit["theta_hat"] - m) / fit["err"], 2).tolist())
    GPU.free(*models.values())
print("total", round(time.time() - t0, 1), "s for", NPE, "pe")
