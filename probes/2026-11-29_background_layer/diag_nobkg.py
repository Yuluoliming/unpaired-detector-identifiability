# -*- coding: utf-8 -*-
"""K8 diagnostic: the same joint fit with the background switched off, to see whether sigma_s is right
for a pure Gaussian signal (the toy then has no template, no k, no cov_moments)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B

def main():
    rng = np.random.default_rng(20261133)
    recs = B.load()
    T = 60
    for res in ("Z", "J"):
        rs = recs[res]
        # strip the background: no same-sign entries, no model tail in the control region
        rs2 = []
        for r in rs:
            r2 = dict(r)
            for key in ("sw", "sc"):
                r2[key] = np.zeros_like(r[key])
            r2["dc"] = np.zeros_like(r["dc"])
            r2["dw"] = np.zeros_like(r["dw"])
            rs2.append(r2)
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_m"], "k0": 0.0, "k1": 0.0} for r in rs2]
        N_m0 = [r["fit"]["N_m"] for r in rs2]
        A_, S_, sa_, ss_ = [], [], [], []
        for _ in range(T):
            data = [B.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], B.A_TRUE[res], B.S_TRUE[res])
                    for r, t in zip(rs2, truth)]
            par0 = [0.0, 1.0]; steps = [1e-5, 1e-5]
            for t in truth:
                par0 += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
                steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
            par, Cov, chi2, ndf = B.fit_joint(par0, rs2, res, data, "B", N_m0, np.array(steps))
            st2 = np.array(steps); st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov))[:2]), 1e-9)
            par, Cov, chi2, ndf = B.fit_joint(par, rs2, res, data, "B", N_m0, st2)
            A_.append(par[0]); S_.append(par[1])
            sa_.append(np.sqrt(Cov[0, 0])); ss_.append(np.sqrt(Cov[1, 1]))
        A_, S_, sa_, ss_ = map(np.array, (A_, S_, sa_, ss_))
        print("%s no-background T=%d: a pull width %.3f mean %+.2f | s pull width %.3f mean %+.2f | chi2/ndf %.3f"
              % (res, T, ((A_ - B.A_TRUE[res]) / sa_).std(ddof=1), ((A_ - B.A_TRUE[res]) / sa_).mean(),
                 ((S_ - B.S_TRUE[res]) / ss_).std(ddof=1), ((S_ - B.S_TRUE[res]) / ss_).mean(),
                 chi2 / ndf))
main()
