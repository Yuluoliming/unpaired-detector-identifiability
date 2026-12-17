# -*- coding: utf-8 -*-
"""At the fitted point, is the quoted sigma_s right? Scan s, refit everything else, and measure how far
s must move for Delta chi2 = 1. Compare with sqrt(Cov[1,1]) from the joint fit."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_joint as B

def residuals_s(par_red, s, recs, res, data, N_m0):
    par = np.concatenate([[par_red[0], s], par_red[1:]])
    return B.residuals(par, recs, res, data, "B", N_m0)

def fit_at_s(s, par_red, recs, res, data, N_m0, steps, iters=6):
    par = np.array(par_red, float)
    for _ in range(iters):
        r0 = residuals_s(par, s, recs, res, data, N_m0)
        J = np.zeros((r0.size, par.size))
        for j in range(par.size):
            h = steps[j]
            pp = par.copy(); pp[j] += h
            pm = par.copy(); pm[j] -= h
            J[:, j] = (residuals_s(pp, s, recs, res, data, N_m0)
                       - residuals_s(pm, s, recs, res, data, N_m0)) / (2.0 * h)
        A = J.T @ J
        b = J.T @ r0
        par = par + np.linalg.solve(A + np.eye(par.size) * 1e-12 * np.trace(A) / par.size, -b)
    r0 = residuals_s(par, s, recs, res, data, N_m0)
    return float(r0 @ r0), par

def main():
    T = int(os.environ.get("T", "15"))
    rng = np.random.default_rng(20261136)
    recs = B.load()
    for res in ("Z", "J"):
        rs = recs[res]
        truth = [{"N_m": r["fit"]["N_m"], "N_c": r["fit"]["N_c"], "k0": r["fit"]["k0"], "k1": r["fit"]["k1"]} for r in rs]
        N_m0 = [r["fit"]["N_m"] for r in rs]
        par0 = [0.0, 1.0]; steps = [1e-5, 1e-5]
        for t in truth:
            par0 += [t["N_m"], t["N_c"], t["k0"], t["k1"]]
            steps += [max(t["N_m"] * 1e-4, 1e-3), max(t["N_c"] * 1e-4, 1e-3), 1e-4, 1e-4]
        steps = np.array(steps)
        dchi, sig = [], []
        for _ in range(T):
            data = [B.gen(r, res, rng, t["N_m"], t["N_c"], t["k0"], t["k1"], B.A_TRUE[res], B.S_TRUE[res])
                    for r, t in zip(rs, truth)]
            par, Cov, chi2, ndf = B.fit_joint(par0, rs, res, data, "B", N_m0, steps)
            st2 = steps.copy(); st2[:2] = np.maximum(1e-3 * np.sqrt(np.abs(np.diag(Cov))[:2]), 1e-9)
            par, Cov, chi2, ndf = B.fit_joint(par, rs, res, data, "B", N_m0, st2)
            s0 = par[1]; q0 = chi2
            # scan s: +-1 and +-2 sigma of the quoted error, refitting a and the nuisances
            sg = np.sqrt(Cov[1, 1]); sig.append(sg)
            red0 = np.concatenate([[par[0]], par[2:]])
            red_steps = np.concatenate([[st2[0]], st2[2:]])
            out = []
            for k in (-2, -1, 1, 2):
                sv = s0 + k * sg
                q, red = fit_at_s(sv, red0, rs, res, data, N_m0, red_steps)
                out.append((k, q - q0))
            # the sigma implied by Delta chi2 = 1 from the +/-1 points (linear in (delta/sigma)^2)
            up = dict(out)[1]; dn = dict(out)[-1]
            s_up = sg / np.sqrt(max(up, 1e-9)); s_dn = sg / np.sqrt(max(dn, 1e-9))
            dchi.append(0.5 * (s_up + s_dn) / sg)
        dchi = np.array(dchi); sig = np.array(sig)
        print("== %s T=%d  median quoted sigma_s %.3e | implied sigma_s from Delta chi2=1: median ratio %.3f  (10-90%% %.2f-%.2f)"
              % (res, T, np.median(sig), np.median(dchi),
                 np.percentile(dchi, 10), np.percentile(dchi, 90)))
        print("   ratios:", " ".join("%.2f" % v for v in dchi))
main()
