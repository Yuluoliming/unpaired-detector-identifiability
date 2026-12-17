"""Move each fit-side knob by one stated amount and record how far the twelve parameters move.

The data stage's systematic table (prereg sections 7 to 9, still a proposal) asks for one line per input that is
not fitted: move the input by its one-sigma amount, redo the fit, quote the shift of the twelve parameters.  This
script covers the knobs that live inside the likelihood itself:

  floor        the window mean row's model-side error (MEAN_FLOOR, adopted 0.09066 Z / 0.00267 J/psi GeV)
  yield        sigma_delta, the per-cell normalisation prior (design 20 % Z, 30 % J/psi; 5 % and free bracket it)
  tail         TAIL_SIGMA, the prior width on the signal tail N_c - N_m (0.20)
  charge       the charge row's own model-side error (inflated by a stated multiple of its width)
  eps          the 3 MeV energy-loss prior width (PRIOR[5], PRIOR[11])

Every variation starts from the baseline solution, so the reported shift is the change of the answer under the
knob, not a difference of two independent fits.  The baseline row is therefore a convergence check (shift zero to
the tolerance) and its sigma is the reference width of every pull in the table.

Usage: python ksyst.py Z|J [iters] [tol]
Writes ksyst_<res>.json next to this file.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kfit as K
import bg_like as L
import bg_joint as J8

RES = sys.argv[1] if len(sys.argv) > 1 else "Z"
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
TAIL0 = float(L.TAIL_SIGMA)
PRIOR0 = K.PRIOR.copy()

FLOOR = None      # GeV, None = use the adopted measured floor
QF = 0.0          # charge row inflated by QF times its own width


def whiteners_var(par, res, recs, data, base, der, S):
    """kfit.whiteners plus the charge-row inflation (and the mean floor, which it already has)."""
    fl = K.MEAN_FLOOR_MEASURED[res] if FLOOR is None else FLOOR
    theta, Lr, per = K.unpack(par, res)
    fw, mean, var, chg, M = K.model_moments(theta, res, base, der, S)
    out = []
    for k, c in enumerate(K.CELLS[res]):
        rec = recs[k]
        N_m, N_c, k0, k1 = per[c]
        C4c = np.array(L.window_cov(rec, fw[c] * N_m, mean[c], var[c], chg[c], k0, k1,
                                    m_res=K.MRES[res], q2_m=K.Q2), float)
        if fl:
            C4c[1, 1] += fl * fl
        if QF:
            C4c[3, 3] *= 1.0 + QF * QF
        out.append(J8._safe_chol(C4c))
    return out


K.whiteners = whiteners_var

VAR = [
    ("baseline", dict(floor="measured", sd=None, tail=TAIL0, qf=0.0, eps=0.003)),
    ("floor_off", dict(floor=0.0, sd=None, tail=TAIL0, qf=0.0, eps=0.003)),
    ("floor_x2", dict(floor="x2", sd=None, tail=TAIL0, qf=0.0, eps=0.003)),
    ("yield_5", dict(floor="measured", sd=0.05, tail=TAIL0, qf=0.0, eps=0.003)),
    ("yield_free", dict(floor="measured", sd=1e6, tail=TAIL0, qf=0.0, eps=0.003)),
    ("tail_x2", dict(floor="measured", sd=None, tail=2.0 * TAIL0, qf=0.0, eps=0.003)),
    ("charge_x3", dict(floor="measured", sd=None, tail=TAIL0, qf=3.0, eps=0.003)),
    ("eps_x10", dict(floor="measured", sd=None, tail=TAIL0, qf=0.0, eps=0.03)),
]


def main():
    global FLOOR, QF
    recs = K.layer_arrays()[RES]
    base, der, S = K.model(RES)
    data = K.data_four(RES)
    for c, r in zip(K.CELLS[RES], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[RES], recs)}
    bl = json.load(open(os.path.join(HERE, "data_fit_floor_%s.json" % RES), encoding="utf-8"))
    par0 = np.array(bl["par"], float)
    sig0 = np.array(bl["sigma_sol"], float)[:12]   # sigma_sol covers every parameter, the twelve come first
    print("baseline from data_fit_floor_%s.json: chi2/ndf %.3f  sigma_sol read" %
          (RES, bl["chi2_sol"] / bl["ndf"]), flush=True)

    out = {"res": RES, "names": K.NAMES, "baseline_par": par0.tolist(), "baseline_sigma": sig0.tolist(),
           "baseline_chi2_sol": float(bl["chi2_sol"]), "ndf": int(bl["ndf"]),
           "tail_sigma0": TAIL0, "prior0": PRIOR0.tolist(), "iters": ITERS, "tol": TOL,
           "variations": {}}
    for tag, v in VAR:
        FLOOR = K.MEAN_FLOOR_MEASURED[RES] * 2.0 if v["floor"] == "x2" else v["floor"]
        if FLOOR == "measured":
            FLOOR = K.MEAN_FLOOR_MEASURED[RES]
        QF = v["qf"]
        L.TAIL_SIGMA = v["tail"]
        K.PRIOR = PRIOR0.copy()
        K.PRIOR[5] = v["eps"]
        K.PRIOR[11] = v["eps"]
        o = K.fit(par0, RES, recs, data, base, der, S, N_m0, iters=ITERS, tol=TOL, sig_delta=v["sd"])
        dpar = np.array(o["par"])[:12] - par0[:12]
        sig = np.sqrt(np.maximum(np.diag(o["cov_sol"]), 1e-300))[:12]
        shift = dpar / sig0
        print("%-11s floor %.5f sd %-6s tail %.2f qf %.1f eps %.3f | chi2/ndf %.3f -> %.3f | "
              "max|shift| %.2f sigma (%s)  iters %d" %
              (tag, FLOOR, v["sd"], v["tail"], QF, v["eps"],
               bl["chi2_sol"] / bl["ndf"], o["chi2_sol"] / o["ndf"],
               float(np.max(np.abs(shift))), K.NAMES[int(np.argmax(np.abs(shift)))], o["iters"]), flush=True)
        out["variations"][tag] = {"knob": {"floor": FLOOR, "sig_delta": v["sd"], "tail_sigma": v["tail"],
                                         "charge_qf": QF, "eps_prior": v["eps"]},
                                  "par": np.array(o["par"])[:12].tolist(),
                                  "sigma": sig.tolist(),
                                  "dpar": dpar.tolist(),
                                  "shift_in_sigma0": shift.tolist(),
                                  "sigma_ratio": (sig / sig0).tolist(),
                                  "chi2_sol": float(o["chi2_sol"]),
                                  "ndf": int(o["ndf"]),
                                  "iters": int(o["iters"])}
    L.TAIL_SIGMA = TAIL0
    K.PRIOR = PRIOR0
    FLOOR = None
    QF = 0.0
    p = os.path.join(HERE, "ksyst_%s.json" % RES)
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print("wrote", p, flush=True)
    print("---- shifts in units of the baseline sigma ----", flush=True)
    print("%-11s" % "knob" + "".join("%9s" % n.replace("_g", "/g") for n in K.NAMES), flush=True)
    for tag, _ in VAR:
        v = out["variations"][tag]
        print("%-11s" % tag + "".join("%9.2f" % s for s in v["shift_in_sigma0"]), flush=True)


if __name__ == "__main__":
    main()
