# -*- coding: utf-8 -*-
"""Does the J/psi failure come from the window mean rows trusting the model too much?

The twelve-parameter fit whitens the window's four numbers with bg_like.window_cov, which counts the
data's Poisson noise, the template's own counting noise and the template's moment variances -- and
nothing else.  The model's per-cell window mean is not in there, yet it is not exact: changing the
model's weight by a hundred per cent moves it by up to 1.42 MeV (jpsi_wt_sens.py), while the fit's
quoted sigma for that row is 0.09 to 0.44 MeV (kdiag_meansig.py).  A per-cell mean offset of one
MeV is therefore a 4 to 6 sigma statement about a quantity the model does not predict that well.

This script adds a floor to the mean row's variance, C[1,1] += mean_floor**2, and refits.  The floor
is a model-side systematic, the same number for every cell of a resonance; the scan shows how far the
twelve parameters move and whether chi2/ndf comes down to one.

Known answers, written before the run:
  F1  with mean_floor = 0 the fit reproduces data_fit_<res>.json's parameters to 1e-6 relative (a
      regression on nothing having been changed);
  F2  for J/psi, chi2/ndf falls from 1.88 to below 1.2 by mean_floor = 1.5 MeV, and eps_g0 moves back
      from 6.1 times its prior to within 3;
  F3  for Z, mean_floor = 1.5 MeV moves no parameter by more than 0.3 of its quoted sigma (its rows
      are already 3 MeV wide, so a 1.5 MeV floor is a modest addition).

usage:  python -B kfloor.py J 0 0.5 1.0 1.5 3.0
        python -B kfloor.py Z 0 1 3
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K      # noqa: E402
import bg_like as L   # noqa: E402
import bg_joint as J8  # noqa: E402

FLOOR = [0.0]


def whiteners_floor(par, res, recs, data, base, der, S):
    """kfit.whiteners with the mean row's variance floored; FLOOR[0] is the floor in GeV."""
    cells = K.CELLS[res]
    theta, Lr, per = K.unpack(par, res)
    fw, mean, var, chg, M = K.model_moments(theta, res, base, der, S)
    out = []
    for c in cells:
        rec = recs[cells.index(c)]
        N_m, N_c, k0, k1 = per[c]
        C4c = L.window_cov(rec, fw[c] * N_m, mean[c], var[c], chg[c], k0, k1,
                           m_res=K.MRES[res], q2_m=K.Q2)
        C4c = np.array(C4c, float)
        C4c[1, 1] += FLOOR[0] ** 2
        out.append(J8._safe_chol(C4c))
    return out


K.whiteners = whiteners_floor


def main():
    res = sys.argv[1]
    floors = [float(x) for x in sys.argv[2:]] or [0.0]
    recs_all = K.layer_arrays()
    recs = recs_all[res]
    base, der, S = K.model(res)
    data = K.data_four(res)
    for c, r in zip(K.CELLS[res], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[res], recs)}
    d0 = json.load(open(os.path.join(HERE, "data_fit_%s.json" % res), encoding="utf-8"))
    par_sol = np.array(d0["par"], float)
    par0 = K.start(res, recs, data, base, sigma=0.0)
    out = {}
    print("== %s: mean-row floor scan" % res, flush=True)
    print("  floor  start   chi2   ndf  chi2/ndf  iters   eps_g0/prior  eps_g1/prior  max|dpar|/sigma"
          , flush=True)
    for fl in floors:
        FLOOR[0] = fl
        for tag, p0 in (("sol", par_sol), ("cold", par0)):
            t0 = time.time()
            o = K.fit2(p0, res, recs, data, base, der, S, N_m0, iters=60, tol=1e-8)
            p = np.array(o["par"], float)
            sg = np.sqrt(np.maximum(np.diag(o["cov_sol"]), 1e-300))
            mv = float(np.max(np.abs(p - par_sol) / sg))
            print("  %.2f   %-4s  %7.2f  %4d  %8.4f  %5d   %+8.3f     %+8.3f      %.3f   (%.0f s)"
                  % (fl, tag, o["chi2_sol"], o["ndf"], o["chi2_sol"] / o["ndf"], o["iters"],
                     p[5] / K.PRIOR[5], p[11] / K.PRIOR[11], mv, time.time() - t0), flush=True)
            key = "%.3f_%s" % (fl, tag)
            out[key] = {"floor": fl, "start": tag, "par": p.tolist(), "sigma": sg.tolist(),
                        "chi2": o["chi2_sol"], "ndf": int(o["ndf"]), "iters": int(o["iters"]),
                        "chi2_ndf": o["chi2_sol"] / o["ndf"], "max_dpar_over_sigma": mv}
            if fl == 0.0 and tag == "sol":
                r = np.abs(p[:12] - par_sol[:12]) / np.maximum(np.abs(par_sol[:12]), 1e-300)
                print("       F1 regression: max relative change of the twelve %.2e (line 1e-6)"
                      % float(r.max()), flush=True)
    p = os.path.join(HERE, "kfloor_%s.json" % res)
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
