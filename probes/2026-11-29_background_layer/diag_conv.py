# -*- coding: utf-8 -*-
"""Is the joint fit's scatter its errors, or is the fit stopping short of the minimum?"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B

def main():
    rng = np.random.default_rng(20261131)
    recs = B.load()
    for res in ("J", "Z"):
        rs = recs[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        N_m0 = [r["fit"]["N_m"] for r in rs]
        for it in range(5):
            data = [B.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], B.A_TRUE[res], B.S_TRUE[res])
                    for r, t in zip(rs, truth)]
            par0 = [0.0, 1.0]
            tr = [B.A_TRUE[res], B.S_TRUE[res]]
            steps = [1e-5, 1e-5]
            for r, t in zip(rs, truth):
                par0 += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
                tr += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
                steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
            p1, C1, chi1, ndf = B.fit_joint(par0, rs, res, data, "B", N_m0, np.array(steps))
            st2 = np.array(steps)
            st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(C1))[:2]), 1e-9)
            p1, C1, chi1, ndf = B.fit_joint(p1, rs, res, data, "B", N_m0, st2)
            st3 = np.array(st2)
            st3[:2] = np.maximum(1e-4 * np.sqrt(np.abs(np.diag(C1))[:2]), 1e-11)
            p2, C2, chi2, _ = B.fit_joint(np.array(tr, float), rs, res, data, "B", N_m0, st3)
            print("%s toy %d: from par0 a=%.6e s=%.5f chi2=%.1f | from truth a=%.6e s=%.5f chi2=%.1f | dt a %.2e s %.2e"
                  % (res, it, p1[0], p1[1], chi1, p2[0], p2[1], chi2, p2[0] - p1[0], p2[1] - p1[1]))
            print("   sigma_a %.3e sigma_s %.5f | pulls from par0 start: a %+.2f s %+.2f"
                  % (np.sqrt(C1[0, 0]), np.sqrt(C1[1, 1]),
                     (p1[0] - B.A_TRUE[res]) / np.sqrt(C1[0, 0]), (p1[1] - B.S_TRUE[res]) / np.sqrt(C1[1, 1])))

main()
