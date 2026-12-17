# -*- coding: utf-8 -*-
"""Why is Z's joint sigma_s about a single cell's? Compare one cell, two cells and all five."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B

def sigma_s(recs, truth, res, rng):
    data = [B.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], B.A_TRUE[res], B.S_TRUE[res])
            for r, t in zip(recs, truth)]
    N_m0 = [r["fit"]["N_m"] for r in recs]
    par0 = [0.0, 1.0]; steps = [1e-5, 1e-5]
    for t in truth:
        par0 += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
        steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
    par, Cov, chi2, ndf = B.fit_joint(par0, recs, res, data, "B", N_m0, np.array(steps))
    st2 = np.array(steps); st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov))[:2]), 1e-9)
    par, Cov, chi2, ndf = B.fit_joint(par, recs, res, data, "B", N_m0, st2)
    return float(np.sqrt(Cov[1, 1])), float(np.sqrt(Cov[0, 0])), float(chi2), int(ndf)

def main():
    rng = np.random.default_rng(20261134)
    recs = B.load()
    for res in ("Z", "J"):
        rs = recs[res]
        truth_all = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        print("==", res, "cells", [r["cell"] for r in rs])
        for i in range(len(rs)):
            s1 = sigma_s([rs[i]], [truth_all[i]], res, rng)
            print("  cell %2d alone: sigma_s %.3e sigma_a %.3e chi2/ndf %.2f (%d)"
                  % (rs[i]["cell"], s1[0], s1[1], s1[2] / max(s1[3], 1), s1[3]))
        s2 = sigma_s(rs[:2], truth_all[:2], res, rng)
        print("  first two: sigma_s %.3e sigma_a %.3e" % (s2[0], s2[1]))
        sall = sigma_s(rs, truth_all, res, rng)
        print("  all %d: sigma_s %.3e sigma_a %.3e chi2/ndf %.2f (%d)  ratio to first-two %.2f"
              % (len(rs), sall[0], sall[1], sall[2] / max(sall[3], 1), sall[3], s2[0] / sall[0]))
main()
