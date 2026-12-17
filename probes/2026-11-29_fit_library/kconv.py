# -*- coding: utf-8 -*-
"""Did KA-L1 stop before the minimum?  Same toy, three iteration caps; the estimate of s should stop moving."""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))

import bg_joint as BJ
import fitlib as FL


def steps_of(truth, rs):
    st = [1e-5, 1e-5]
    for r, t in zip(rs, truth):
        st += [max(float(r["fw"].sum()) * t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
    return np.array(st)


def par0_of(truth, rs):
    p = [0.0, 1.0]
    for r, t in zip(rs, truth):
        p += [float(r["fw"].sum()) * t["N_m"], t["N_c"], t["k0"], t["k1"]]
    return np.array(p)


def main():
    recs_all = BJ.load()
    for res in ("Z", "J"):
        rs = recs_all[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"],
                  "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        spec = {"pars": ["a", "s"], "free_yield": True, "use_delta": False,
                "N_m0": [r["fit"]["N_m"] for r in rs], "m_res": BJ.MRES[res], "q2_m": BJ.Q2}
        backend = FL.MixtureBackend(res, rs, BJ.MRES[res], BJ.VM[res], BJ.QM, BJ.Q2)
        fit = FL.Fit(res, rs, data=[None] * len(rs), backend=backend, spec=spec)
        rng = np.random.default_rng(20261202)
        print(res, "truth a %.4f s %.4f" % (BJ.A_TRUE[res], BJ.S_TRUE[res]), flush=True)
        for toy in range(3):
            data = [BJ.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"],
                           BJ.A_TRUE[res], BJ.S_TRUE[res]) for r, t in zip(rs, truth)]
            fit.data = data
            for iters in (40, 120, 400):
                r1 = fit.fit(par0_of(truth, rs), steps_of(truth, rs), iters=iters,
                             tol=1e-12, refreeze="never")
                print("  toy %d cap %3d took %3d  a %.6f  s %.7f  chi2 %.4f  last/sig %.1e  sig_s %.3e" %
                      (toy, iters, r1["iters"], r1["par"][0], r1["par"][1], r1["chi2"],
                       r1["last_over_sigma"], np.sqrt(max(r1["cov"][1, 1], 0.0))), flush=True)
    print("done")


main()