# -*- coding: utf-8 -*-
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))
sys.path.insert(0, HERE)
import bg_joint as BJ
rng = np.random.default_rng(20261201)
recs_all = BJ.load()
for res in ("Z", "J"):
    rs = recs_all[res]
    truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
    N_m0 = [r["fit"]["N_m"] for r in rs]
    data = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], BJ.A_TRUE[res], BJ.S_TRUE[res]) for r, t in zip(rs, truth)]
    par0 = [0.0, 1.0]; steps = [1e-5, 1e-5]
    for t in truth:
        par0 += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
        steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
    par, Cov, chi2, ndf = BJ.fit_joint(par0, rs, res, data, "B", N_m0, np.array(steps))
    st2 = np.array(steps); st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov))[:2]), 1e-9)
    par, Cov, chi2, ndf = BJ.fit_joint(par, rs, res, data, "B", N_m0, st2)
    print(res, "ITER=8  a %.8f s %.8f chi2 %.6f" % (par[0], par[1], chi2))
    BJ.ITER = 60
    p2, C2, c2, n2 = BJ.fit_joint(par, rs, res, data, "B", N_m0, st2)
    print(res, "ITER=60 a %.8f s %.8f chi2 %.6f" % (p2[0], p2[1], c2))
    BJ.ITER = 8
