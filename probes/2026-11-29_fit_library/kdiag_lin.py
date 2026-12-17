# -*- coding: utf-8 -*-
"""Which parameter makes the affine model fail: one-parameter test points at a tenth of the prior, absolute errors."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "probes", "2026-11-29_background_layer"), os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"), os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import bg_layer as BL
import kbackend as KB

priors = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.008, 0.003])
NAMES = ['a_g0', 'kappa_g0', 'c_g0', 's_g0', 'd_g0', 'eps_g0', 'a_g1', 'kappa_g1', 'c_g1', 's_g1', 'd_g1', 'eps_g1']
stride = int(os.environ.get("KL_STRIDE", "1000"))
z, j, wj = BL.pools()
res = os.environ.get("KL_RES", "Z")
pool = z if res == "Z" else j
idx = np.arange(0, pool["n"], stride)


def mom(theta):
    sums, _ = KB.model_cell_sums(res, z, j, wj, theta, 1, stride, idx=idx)
    return {int(c): {"fw": d["n_win"] / d["n_tot"], "mean": d["sum_m"] / d["n_win"],
                     "var": d["sum_m2"] / d["n_win"] - (d["sum_m"] / d["n_win"]) ** 2,
                     "charge": d["sum_q"] / d["n_win"]} for c, d in sums.items()}


base = mom(np.zeros(12))
rows = []
for k in range(12):
    t = np.zeros(12)
    t[k] = 0.1 * priors[k]
    d = mom(t)
    h = 0.1 * priors[k]
    dp = mom(np.eye(12)[k] * h)
    dm = mom(-np.eye(12)[k] * h)
    der = {c: {kk: (dp[c][kk] - dm[c][kk]) / (2 * h) for kk in ("mean", "var", "fw", "charge")} for c in base}
    pred = {c: {kk: base[c][kk] + der[c][kk] * t[k] for kk in ("mean", "var", "fw", "charge")} for c in base}
    err = {kk: max(abs(pred[c][kk] - d[c][kk]) for c in base) for kk in ("mean", "var", "fw", "charge")}
    chg = {kk: max(abs(d[c][kk] - base[c][kk]) for c in base) for kk in ("mean", "var", "fw", "charge")}
    rows.append({"param": NAMES[k], "step": h, "err": err, "change": chg})
    print("%-9s step %8.2e | change mean %.3e var %.3e fw %.3e ch %.3e | err mean %.3e var %.3e fw %.3e ch %.3e"
          % (NAMES[k], h, chg["mean"], chg["var"], chg["fw"], chg["charge"],
             err["mean"], err["var"], err["fw"], err["charge"]), flush=True)
json.dump(rows, open(os.path.join(HERE, "kdiag_lin.json"), "w"), indent=1)
