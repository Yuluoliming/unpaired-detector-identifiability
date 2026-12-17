# -*- coding: utf-8 -*-
"""Is the fit's covariance consistent with the toys? At the truth, take the one-step Gauss-Newton
displacement d = -(J'J)^-1 J'r for each toy and compare sd(d_s) with the sigma the fit would quote.
Also print, per cell, the stated sd of each residual row against the toys' empirical sd of that row."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B

def jac(par, recs, res, data, N_m0, steps):
    r0 = B.residuals(np.array(par, float), recs, res, data, "B", N_m0)
    J = np.zeros((r0.size, len(par)))
    for j in range(len(par)):
        h = steps[j]
        pp = np.array(par, float); pp[j] += h
        pm = np.array(par, float); pm[j] -= h
        J[:, j] = (B.residuals(pp, recs, res, data, "B", N_m0)
                   - B.residuals(pm, recs, res, data, "B", N_m0)) / (2.0 * h)
    return J, r0

def main():
    T = int(os.environ.get("T", "100"))
    rng = np.random.default_rng(20261135)
    recs = B.load()
    for res in ("Z", "J"):
        rs = recs[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        N_m0 = [r["fit"]["N_m"] for r in rs]
        par = [B.A_TRUE[res], B.S_TRUE[res]]
        steps = [1.0e-3, 1.0e-3]
        for t in truth:
            par += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
            steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
        ds, da, sig_s, sig_a = [], [], [], []
        rows_sd_model, rows_sd_emp, row_r = [], [], []
        for _ in range(T):
            data = [B.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], B.A_TRUE[res], B.S_TRUE[res])
                    for r, t in zip(rs, truth)]
            J, r0 = jac(par, rs, res, data, N_m0, np.array(steps))
            A = J.T @ J
            Cov = np.linalg.pinv(A)
            d = -Cov @ (J.T @ r0)
            ds.append(d[1]); da.append(d[0])
            sig_s.append(np.sqrt(Cov[1, 1])); sig_a.append(np.sqrt(Cov[0, 0]))
            rows_sd_model.append(np.ones_like(r0))   # residuals are already whitened
            rows_sd_emp.append(r0)
        ds, da = np.array(ds), np.array(da)
        print("== %s  T=%d" % (res, T))
        print("   sd(d_s) %.3e  vs median sigma_s %.3e  ratio %.3f"
              % (ds.std(ddof=1), np.median(sig_s), ds.std(ddof=1) / np.median(sig_s)))
        print("   sd(d_a) %.3e  vs median sigma_a %.3e  ratio %.3f"
              % (da.std(ddof=1), np.median(sig_a), da.std(ddof=1) / np.median(sig_a)))
        R = np.array(rows_sd_emp)
        print("   whitened residuals: mean over rows of Var %.3f  max %.3f  min %.3f  (should be 1)"
              % (float(np.mean(R.var(axis=0, ddof=1))), float(np.max(R.var(axis=0, ddof=1))),
                 float(np.min(R.var(axis=0, ddof=1)))))
        # per cell: rows 0..nc-1 control, nc window total, nc+1 prior, nc+2..nc+4 moments
        i = 0
        for rec, t in zip(rs, truth):
            nc = rec["xc"].size
            v = R[:, i:i + nc + 5].var(axis=0, ddof=1)
            print("   cell %2d control rows sd %.3f-%.3f | window count %.3f | prior %.3f | mean %.3f var %.3f charge %.3f"
                  % (rec["cell"], v[:nc].min(), v[:nc].max(), v[nc], v[nc + 1], v[nc + 2], v[nc + 3], v[nc + 4]))
            i += nc + 5
main()
