# -*- coding: utf-8 -*-
"""The low-mass-tail row on the two-pass baseline, as the production fit sees it (Ziqing, 2026-11-29).

Direction, as corrected: adding a low-mass tail to the model lowers the model window mean, which is the same as
raising the data window mean by Delta_c.  Delta_c is the J/psi core-minus-wide difference, data minus model
(kcore2.json): 2.5 to 6.8 MeV, larger in the four ipt = 3 cells.

The row is the joint fit (the production baseline of kbase.json, whose twelve numbers are shared between Z and
J/psi): the denominators stay frozen at the baseline's pass-one solution, the whiteners at the baseline
solution, and only the J/psi window means move.  Shifts are quoted in units of the baseline's own statistical
errors.

Known answer and predictions, written before this run:
  K1  refitting the unshifted baseline stays within 0.01 sigma and its chi2 is the baseline's 623.99 to 0.5;
  T1  tail added moves a_g0 and a_g1 by -2.0 to -2.9 sigma, kappa_g0 by -1.4 to -2.2, kappa_g1 by -1.0 to
      -1.7, and everything else by less than 0.2;
  T2  tail added lowers chi2 by 8 to 16;
  T3  the two directions are mirror images to 10 per cent in the four leading shifts.

usage: python -B ktail2.py   (writes ktail2.json)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import kbase as KB   # sets up the paths, the model choice and the fit factory

KB.RES = ("Z", "J")
KF = KB.KF


def main():
    t0 = time.time()
    kb = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    kt = json.load(open(os.path.join(HERE, "kwin_tail.json"), encoding="utf-8"))
    x2 = np.array(kb["par"], float)
    x1 = np.array(kb["par_pass1"], float)
    ctx = {r: KB.setup(r) for r in KB.RES}
    ctx["sd"] = KB.sd_of(x1, ctx)
    KB.refreeze(np.array(kb["par_start"], float), ctx)
    sig = np.array(kb["sigma"], float)
    r0 = KB.r_of(x2, ctx)
    print("baseline in the frozen metric: chi2 %.3f  sigma(a_g0) %.3e" % (r0 @ r0, sig[0]), flush=True)

    out = {"note": "tail added to the model = data window mean raised by Delta_c; joint two-pass baseline, "
                   "denominators frozen at the pass-one solution, whiteners at the baseline solution",
           "delta_MeV": kt["delta_MeV"], "sigma_source": "kbase.json sigma (two-pass joint)",
           "chi2_baseline_frozen": float(r0 @ r0), "runs": {}}

    xb, h, it, mv, c = KB.gn(x2, ctx, iters=5, tol=1e-2)
    mv = (xb - x2) / sig
    print("K1 unshifted refit: chi2 %.3f, max move %.2e sigma, iters %d"
          % (c, np.abs(mv).max(), it), flush=True)
    out["runs"]["baseline"] = {"chi2": c, "max_move_over_sigma": float(np.abs(mv).max()), "iters": int(it),
                               "par": xb.tolist()}

    base = {c: {k: (np.array(v, float).copy() if isinstance(v, np.ndarray) else v) for k, v in b["data"].items()}
            for c, b in [(r, ctx[r]) for r in KB.RES]}
    raw = {r: ctx[r]["data"] for r in KB.RES}
    for name, sgn in (("tail_added", +1.0), ("tail_removed", -1.0)):
        for res in KB.RES:
            b = ctx[res]
            b["data"] = {}
            for cell, v in raw[res].items():
                vv = dict(v)
                vv["mom"] = np.array(v["mom"], float).copy()
                if res == "J":
                    vv["mom"][0] += sgn * kt["delta_MeV"][str(cell)] * 1e-3   # MeV to GeV
                b["data"][cell] = vv
        xr, h, it, mvr, chi2 = KB.gn(x2, ctx, iters=40, tol=1e-2)
        move = (xr - x2) / sig
        print("%-12s chi2 %8.3f (%+.3f)  iters %2d  " % (name, chi2, chi2 - out["chi2_baseline_frozen"], it)
              + " ".join("%s %+.2f" % (n, v) for n, v in zip(KF.NAMES, move)), flush=True)
        out["runs"][name] = {"chi2": chi2, "delta_chi2": chi2 - out["chi2_baseline_frozen"], "iters": int(it),
                             "par": xr.tolist(),
                             "delta_theta": (xr[:12] - x2[:12]).tolist(),
                             "move_over_sigma": move.tolist(),
                             "sigma_ratio": (np.sqrt(np.diag(KB.stats(xr, ctx)["cov"]))[:12] / sig[:12]).tolist()}
        for res in KB.RES:
            ctx[res]["data"] = raw[res]
    json.dump(out, open(os.path.join(HERE, "ktail2.json"), "w", encoding="utf-8"), indent=1)
    print("wrote ktail2.json  %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
