# -*- coding: utf-8 -*-
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-29_background_layer"))
sys.path.insert(0, HERE)
import bg_joint as BJ

def gn(par, steps, rs, res, data, N_m0, iters, damp):
    par = np.array(par, float)
    hist = []
    for it in range(iters):
        Cfix = BJ.whiteners(par, rs, res, data, "B", N_m0)
        r0 = BJ.residuals(par, rs, res, data, "B", N_m0, Cfix)
        J = np.zeros((r0.size, par.size))
        for j in range(par.size):
            h = steps[j]
            pp, pm = par.copy(), par.copy()
            pp[j] += h
            pm[j] -= h
            J[:, j] = (BJ.residuals(pp, rs, res, data, "B", N_m0, Cfix)
                       - BJ.residuals(pm, rs, res, data, "B", N_m0, Cfix)) / (2.0 * h)
        A = J.T @ J
        d = np.linalg.solve(A + np.eye(par.size) * 1e-12 * np.trace(A) / par.size, -(J.T @ r0))
        par = par + damp * d
        hist.append((float(r0 @ r0), float(par[0]), float(par[1]), float(np.max(np.abs(d)))))
    Cfix = BJ.whiteners(par, rs, res, data, "B", N_m0)
    r0 = BJ.residuals(par, rs, res, data, "B", N_m0, Cfix)
    return par, float(r0 @ r0), hist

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
    for damp in (1.0, 0.5, 0.25):
        par, chi2, hist = gn(par0, np.array(steps), rs, res, data, N_m0, 120, damp)
        tail = hist[-3:]
        print(res, "damp %.2f  a %.7f s %.9f chi2 %.5f  last steps |d| %.1e %.1e %.1e" %
              (damp, par[0], par[1], chi2, tail[0][3], tail[1][3], tail[2][3]))
        print("   a,s over last iterations:", ["%.6f/%.6f" % (h[1], h[2]) for h in hist[-4:]])
