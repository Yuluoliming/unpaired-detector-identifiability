# -*- coding: utf-8 -*-
"""Which per-pseudo-experiment seed convention does the record use?  Compare theta_hat of b = 0 with the
record's stored value for three runs."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D
import g3fit3 as G3
import g3fit as G
import g3fit3_gpu as GPU

REC = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\G3-r\parts"
CENT = json.load(open(os.path.join(D.OUT, "centres.json"), encoding="utf-8"))
D.setup()
pools_h, pools_d = D.pools()
CFG = {}


def cfg_of(name):
    c = CENT["runs"][name]["config"]
    if c not in CFG:
        CFG[c] = D.build(c)
    return CFG[c]


def rec_pe(name, b):
    files = sorted([f for f in os.listdir(REC) if f.startswith("pe_" + name + "_")],
                   key=lambda f: int(f.rsplit("_", 2)[-2]))
    out = []
    for f in files:
        with np.load(os.path.join(REC, f)) as z:
            out.append({k: z[k] for k in z.files})
    return {k: (np.concatenate([p[k] for p in out], axis=0) if out[0][k].ndim else out[0][k]) for k in out[0]}


def one_pe(name, b, seed):
    cfg = cfg_of(name)
    which = cfg["which"]
    theta_star = np.asarray(CENT["runs"][name]["theta"], dtype=np.float64)
    obs = {res: GPU.pseudo_data(res, pools_d[res], cfg["n_d"][res], theta_star, list(seed) + [1, i])
           for i, res in enumerate(which)}
    models = {res: GPU.model_for_pe(res, pools_d[res], list(seed) + [2, i]) for i, res in enumerate(which)}
    fit = G3.fit3(G.flat(obs, cfg["used"]), D.stat_fn_of(cfg, models), cfg["J"], cfg["C"], cfg["prior"], cfg["err"])
    GPU.free(*models.values())
    return fit


for name in ("K_zero", "K_a_g0_1"):
    cfg = cfg_of(name)
    rec = rec_pe(name, 0)
    rs = int(CENT["runs"][name]["seed"])
    err = np.asarray(cfg["err"])
    print("==", name, "record n_fits[0]", int(rec["n_fits"][0]), "chi2[0]", float(rec["chi2"][0]))
    for label, seed in (("[rs,0]", [rs, 0]), ("[rs]", [rs]), ("[rs,0,0]", [rs, 0, 0]), ("[rs+0]", [rs + 0]),
                        ("[rs,1]", [rs, 1]), ("[rs,0,1]", [rs, 0, 1]), ("[0,rs]", [0, rs])):
        fit = one_pe(name, 0, seed)
        d = float(np.max(np.abs(fit["theta_hat"] - rec["theta_hat"][0]) / err))
        print("   seed %-10s worst |dtheta|/err = %.3e   n_fits %d chi2 %.6f (record %.6f)" %
              (label, d, fit["n_fits"], fit["chi2"], float(rec["chi2"][0])), flush=True)
