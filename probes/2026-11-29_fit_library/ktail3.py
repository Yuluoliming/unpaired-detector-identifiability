# -*- coding: utf-8 -*-
"""The low-mass-tail row on the per-resonance two-pass baseline (Ziqing, 2026-11-29).

The systematics table quotes each row in units of that resonance's own statistical error, so the tail row is
re-measured the same way: the J/psi fit of kmetric.py (pass one Neyman, pass two with the control-bin
denominators frozen at the pass-one solution), then the window means moved by the core-minus-wide difference
Delta_c in each direction and the fit repeated in the same frozen metric.

Direction: adding a low-mass tail to the model lowers the model window mean, which is the same as raising the
data window mean, so "tail added" is data mean + Delta_c.

Predictions, written before the run:
  T1  the unshifted baseline reproduces kmetric's J/psi chi2 449.326 to 0.3 and stays within 0.01 sigma;
  T2  tail added moves a_g0 and a_g1 by -1.8 to -3.0 sigma, kappa_g0 by -1.2 to -2.2, kappa_g1 by -0.8 to
      -1.7, everything else by less than 0.5;
  T3  tail added raises chi2 by more than 2, i.e. at the frozen-denominator baseline the data do not prefer the
      full Delta_c tail (the Neyman-metric scan preferred t = 1.97).

usage: python -B ktail3.py   (writes ktail3.json)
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
import kmetric as KM

KF = KM.KF
RES = "J"


def main():
    t0 = time.time()
    kt = json.load(open(os.path.join(HERE, "kwin_tail.json"), encoding="utf-8"))
    b = KM.T.setup(RES)
    par0 = np.array(json.load(open(os.path.join(HERE, KM.BASE[RES]), encoding="utf-8"))["par"], float)
    mN = KM.Metric(RES, b).freeze(par0)
    p1, c1, it1, s1 = KM.gn(mN, par0)
    sd = KM.sd_of(p1, RES, b)
    mF = KM.Metric(RES, b, sd).freeze(p1)
    p2, c2, it2, s2 = KM.gn(mF, p1)
    print("baseline: pass1 %.3f, pass2 %.3f (kmetric %.3f), iters %d" % (c1, c2, 449.326, it2), flush=True)
    out = {"note": "tail added = data window mean raised by Delta_c; per-resonance two-pass metric",
           "delta_MeV": kt["delta_MeV"], "chi2_pass1": c1, "chi2_pass2": c2, "sigma": s2.tolist(),
           "theta": p2[:12].tolist(), "runs": {}}
    base_m = {c: dict(v) for c, v in b["data"].items()}
    for name, sgn in (("tail_added", +1.0), ("tail_removed", -1.0)):
        data = {}
        for c, v in base_m.items():
            vv = dict(v)
            vv["mom"] = np.array(v["mom"], float).copy()
            vv["mom"][0] += sgn * kt["delta_MeV"][str(c)] * 1e-3
            data[c] = vv
        b2 = dict(b)
        b2["data"] = data
        m2 = KM.Metric(RES, b2, sd).freeze(p2)
        p3, c3, it3, s3 = KM.gn(m2, p2)
        move = (p3 - p2) / s2
        print("%-12s chi2 %8.3f (%+.3f) iters %d  " % (name, c3, c3 - c2, it3)
              + " ".join("%s %+.2f" % (n, v) for n, v in zip(KF.NAMES, move)), flush=True)
        out["runs"][name] = {"chi2": c3, "delta_chi2": c3 - c2, "iters": int(it3),
                             "delta_theta": (p3[:12] - p2[:12]).tolist(),
                             "move_over_sigma": move.tolist()}
    json.dump(out, open(os.path.join(HERE, "ktail3.json"), "w", encoding="utf-8"), indent=1)
    print("wrote ktail3.json  %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
