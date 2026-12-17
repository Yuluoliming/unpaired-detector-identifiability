# -*- coding: utf-8 -*-
"""Does the cut placement explain the J/psi window-mean misfit?  (Fable's check of the subagent's numbers.)

The fit carries a floor of 2.67 MeV on the J/psi mean rows because, without it, the model's window means sit 4 to
11 row errors from the data in a pattern that alternates with the pT bin (NOTE.md of the fit library, 2026-11-29),
and no parameter can absorb it.  The subagent measured that cutting on the post-kernel pT raises the model's mean
by 1.0, 1.8, 3.1, 4.8 MeV in the four cells of pT bin 2 and by 0.1 to 0.6 MeV in those of pT bin 3 (W1).  If that
is the pattern, then with the offsets applied the fit should close better WITHOUT the floor.

Same machinery as jsa_fit.py (offsets as theta-independent shifts of the model's four window numbers), at three
floors: 0, 0.5 MeV, 2.67 MeV.  Start: the adopted J/psi solution.  Probe, sandbox; nothing here may be quoted.

Written before the run (2026-12-03):
  T0  floor 2.67 MeV, no offsets: chi2 440.228 (the subagent's reproduction) to 1e-3.
  T1 (0.6)  floor 0: chi2 with the W1 offsets is lower than without by more than 30.
  T2 (0.5)  floor 0: |eps_g0| / prior with the W1 offsets is less than half of its value without.
  T3 (0.6)  floor 0: the eight window-mean rows' sum of squares drops by more than half with W1.
If T1 fails, the cut placement is not what the floor was covering.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jsa_fit as F  # noqa: E402  (sets KF_J_MODEL and the measured floor, imports kfit as K)

K, RES = F.K, F.RES


def mean_rows(par, recs, data, base, der, Sd, N_m0):
    r = K.residuals(par, RES, recs, data, base, der, Sd, N_m0)
    idx, pos = [], 0
    for rec in recs:
        idx.append(pos + len(rec["xc"]) + 1)
        pos += len(rec["xc"]) + 5
    return r[idx]


def main():
    recs = K.layer_arrays()[RES]
    base, der, Sd = K.model(RES)
    data = K.data_four(RES)
    for c, r in zip(K.CELLS[RES], recs):
        data[c]["dc"] = r["dc"]
    N_m0 = {c: float(r["fit"]["N_m"]) for c, r in zip(K.CELLS[RES], recs)}
    bl = json.load(open(os.path.join(F.FIT, "data_fit_floor_J_jpg2full.json"), encoding="utf-8"))
    par0 = np.array(bl["par"], float)
    prior = np.array(K.PRIOR, float)
    out = {}
    for floor in (0.00267, 0.0005, 0.0):
        K.MEAN_FLOOR[RES] = floor
        for tag in ("none", "W1", "W2"):
            K.model_moments = F.mm0 if tag == "none" else F.make(F.offsets(tag), True)
            try:
                o = K.fit(par0, RES, recs, data, base, der, Sd, N_m0, iters=80, tol=1e-3)
                mr = mean_rows(o["par"], recs, data, base, der, Sd, N_m0)
            finally:
                K.model_moments = F.mm0
            th = o["par"][:12]
            out["%g_%s" % (floor, tag)] = {"floor": floor, "offsets": tag, "chi2": float(o["chi2_sol"]),
                                            "iters": int(o["iters"]), "theta_over_prior": (th / prior).tolist(),
                                            "mean_rows": mr.tolist(), "mean_rows_ss": float(mr @ mr)}
            print("floor %.2f MeV  %-4s chi2 %8.3f  it %2d  mean rows ss %7.2f  [%s]  a0 %+.2f k0 %+.2f eps0 %+.2f a1 %+.2f k1 %+.2f eps1 %+.2f"
                  % (floor * 1e3, tag, o["chi2_sol"], o["iters"], mr @ mr, " ".join("%+.1f" % v for v in mr),
                     th[0] / prior[0], th[1] / prior[1], th[5] / prior[5], th[6] / prior[6], th[7] / prior[7],
                     th[11] / prior[11]), flush=True)
    n, w = out["0_none"], out["0_W1"]
    out["tests"] = {"T0": abs(out["0.00267_none"]["chi2"] - 440.228) < 1e-3,
                    "T1": n["chi2"] - w["chi2"] > 30,
                    "T2": abs(w["theta_over_prior"][5]) < 0.5 * abs(n["theta_over_prior"][5]),
                    "T3": w["mean_rows_ss"] < 0.5 * n["mean_rows_ss"]}
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "floor_test_by_fable.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
