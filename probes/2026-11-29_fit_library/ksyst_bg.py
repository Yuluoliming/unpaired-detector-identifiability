"""Data-side systematic variations: move the window four numbers by one stated amount and refit.

The systematic table of the data stage asks, for each input that is not a fit parameter, how far the twelve
parameters move when that input is wrong by its own one sigma.  Three such inputs live on the data side and are
moved here, all against the adopted baseline (mean floor = MEASURED):

  background level    +- sB, the layer's own sd of the window background (the K1b factor is already in it)
  background method   +- a fraction of B: J/psi 15 per cent (the same-sign template sits 7 to 23 per cent under
                      the sideband straight line, so half that spread is the one-sigma method error);
                      Z -100 per cent (the alternative there is to switch the subtraction off, a lever arm,
                      not a one-sigma error)
  signal tail         +- 0.2 N_m pairs: the tail nuisance's prior width, moved as a truth shift rather than a
                      change of the prior (kfit's TAIL_SIGMA)
  energy loss truth   +- 3 MeV on the model's window mean, through the kernel's d(mean)/d(eps): the prior's
                      one-sigma worth of energy-loss mis-modelling

Adding pairs is done as a sample (count, mean, variance and charge pooled with the unbiased formulas), shifting a
mean is done directly.  Every variation starts from the baseline solution, so the shift is the knob's effect, not
the difference of two independent fits.

Usage: python ksyst_bg.py Z|J [iters] [tol]
Writes ksyst_bg_<res>.json next to this file.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K
import bg_like as L

RES = sys.argv[1] if len(sys.argv) > 1 else "Z"
K.MEAN_FLOOR[RES] = K.MEAN_FLOOR_MEASURED[RES]   # the adopted mean-row floor is the baseline, not a variation
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
BW = json.load(open(os.path.join(os.path.dirname(HERE), "2026-11-29_background_layer",
                                "b_for_weights.json"), encoding="utf-8"))["cells"]


def pooled(dat, n_add, bm, vb, qb):
    """The data's window four numbers after adding n_add pairs with moments (bm, vb, qb)."""
    n, mean, var, q = float(dat["n_tot"]), float(dat["mom"][0]), float(dat["mom"][1]), float(dat["mom"][2])
    n2 = n + n_add
    mean2 = (n * mean + n_add * bm) / n2
    ss = (n - 1.0) * var + n * mean * mean + (n_add - 1.0) * vb + n_add * bm * bm
    var2 = (ss - n2 * mean2 * mean2) / max(n2 - 1.0, 1.0)
    q2 = (n * q + n_add * qb) / n2
    return {"n_tot": n2, "mom": np.array([mean2, var2, q2])}


def run(tag, dd, par0, recs, base, der, S, N_m0, bl, sig0, out):
    o = K.fit(par0, RES, recs, dd, base, der, S, N_m0, iters=ITERS, tol=TOL)
    dpar = np.array(o["par"])[:12] - par0[:12]
    sig = np.sqrt(np.maximum(np.diag(o["cov_sol"]), 1e-300))[:12]
    shift = dpar / sig0
    print("%-16s chi2/ndf %.3f -> %.3f | max|shift| %.2f sigma (%s) iters %d" %
          (tag, bl["chi2_sol"] / bl["ndf"], o["chi2_sol"] / o["ndf"], float(np.max(np.abs(shift))),
           K.NAMES[int(np.argmax(np.abs(shift)))], o["iters"]), flush=True)
    print("   " + " ".join("%s %+.2f" % (n, s) for n, s in zip(K.NAMES, shift)), flush=True)
    out["variations"][tag] = {"par": np.array(o["par"])[:12].tolist(), "sigma": sig.tolist(),
                              "dpar": dpar.tolist(), "shift_in_sigma0": shift.tolist(),
                              "sigma_ratio": (sig / sig0).tolist(), "chi2_sol": float(o["chi2_sol"]),
                              "ndf": int(o["ndf"]), "iters": int(o["iters"])}


def main():
    recs = K.layer_arrays()[RES]
    base, der, S = K.model(RES)
    data = K.data_four(RES)
    for c, r in zip(K.CELLS[RES], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[RES], recs)}
    bl = json.load(open(os.path.join(HERE, "data_fit_floor_%s.json" % RES), encoding="utf-8"))
    par0 = np.array(bl["par"], float)
    sig0 = np.array(bl["sigma_sol"], float)[:12]
    theta, Lr, per = K.unpack(par0, RES)
    fw, mean, var, chg, M = K.model_moments(theta, RES, base, der, S)

    bg, sB, B = {}, {}, {}
    for k, c in enumerate(K.CELLS[RES]):
        rec = recs[k]
        N_m, N_c, k0, k1 = per[c]
        p = L.predict(rec, 0.0, mean[c], var[c], chg[c], k0, k1, m_res=K.MRES[RES])
        bg[c] = (p["mean"], p["var"], p["charge"])
        B[c] = float(BW[RES][str(c)]["B"])
        sB[c] = float(BW[RES][str(c)]["sB"])
        print("cell %-2d B(model k) %.1f  layer B %.1f  sB %.1f  share %.3f | bg mean %.4f charge %+.4f | "
              "signal mean %.4f charge %+.4f" % (c, p["n"], B[c], sB[c], BW[RES][str(c)]["B_over_window"],
                                                 p["mean"], p["charge"], mean[c], chg[c]), flush=True)

    FRAC = {"J": 0.15, "Z": 1.0}[RES]
    N_m_fit = {c: float(per[c][0]) for c in K.CELLS[RES]}
    dmean_eps = {c: (der[c][5]["mean"] + der[c][11]["mean"]) * 0.003 for c in K.CELLS[RES]}

    out = {"res": RES, "names": K.NAMES, "baseline_par": par0[:12].tolist(), "baseline_sigma": sig0.tolist(),
           "baseline_chi2_sol": float(bl["chi2_sol"]), "ndf": int(bl["ndf"]),
           "method_fraction": FRAC, "variations": {}}

    for tag, nf in (("bg_stat_plus", lambda c: +sB[c]), ("bg_stat_minus", lambda c: -sB[c]),
                    ("bg_method_plus", lambda c: +FRAC * B[c]), ("bg_method_minus", lambda c: -FRAC * B[c])):
        dd = {c: pooled(data[c], nf(c), *bg[c]) for c in K.CELLS[RES]}
        for c in K.CELLS[RES]:
            dd[c]["dc"] = data[c]["dc"]
        run(tag, dd, par0, recs, base, der, S, N_m0, bl, sig0, out)

    for tag, sgn in (("tail_plus", +1.0), ("tail_minus", -1.0)):
        dd = {c: pooled(data[c], sgn * K.L.TAIL_SIGMA * N_m_fit[c], mean[c], var[c], chg[c])
              for c in K.CELLS[RES]}
        for c in K.CELLS[RES]:
            dd[c]["dc"] = data[c]["dc"]
        run(tag, dd, par0, recs, base, der, S, N_m0, bl, sig0, out)

    for tag, sgn in (("eps_truth_plus", +1.0), ("eps_truth_minus", -1.0)):
        dd = {c: {"n_tot": float(data[c]["n_tot"]),
                  "mom": np.array([float(data[c]["mom"][0]) + sgn * dmean_eps[c],
                                   float(data[c]["mom"][1]), float(data[c]["mom"][2])]),
                  "dc": data[c]["dc"]} for c in K.CELLS[RES]}
        run(tag, dd, par0, recs, base, der, S, N_m0, bl, sig0, out)

    p = os.path.join(HERE, "ksyst_bg_%s.json" % RES)
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
