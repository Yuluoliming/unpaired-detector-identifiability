# -*- coding: utf-8 -*-
"""Refit of the J/psi block with the table that has the trigger steps cut after the kernel and the correction layer.

Table: probes/2026-12-03_jpsi_table_cut_after_kernel/jtc_table.json (a Sonnet subagent's compile; weights W1).
Everything else is the adopted single-resonance J/psi fit (kfit.fit, start = data_fit_floor_J_jpg2full.json's
solution), at three floors on the window-mean rows: 0, 0.5 MeV, 2.67 MeV.  Reference, same machinery with the
adopted table (floor_test_by_fable.json, "none"): chi2 636.413 / 482.067 / 440.228.
Probe, sandbox; nothing here may be quoted.  The charge row still carries Q2 = 0.01 (changed in a later step).

Written before the run (2026-12-03):
  R1 (0.7)  no floor: chi2 between 440 and 480 (the offsets-at-theta-0 version gave 476.1; the new table also lets
            kappa move the mean, which can only help).
  R2 (0.6)  no floor: |eps_g0| / prior below 2 and |eps_g1| / prior below 1.5.
  R3 (0.5)  no floor: the eight mean rows' sum of squares below 30.
  R4 (0.6)  floor 2.67 MeV: chi2 between 436 and 446.
  R5 (0.5)  no floor: kappa_g0 and kappa_g1 each within 0.1 prior width of the adopted solution's.
usage: python -B jrefit.py   -> jrefit.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
FIT = os.path.join(PROBES, "2026-11-29_fit_library")
TABLE = os.path.join(PROBES, "2026-12-03_jpsi_table_cut_after_kernel", "jtc_table.json")
os.environ["KF_J_MODEL"] = TABLE
sys.path.insert(0, FIT)
import kfit as K  # noqa: E402

RES = "J"


def mean_rows(r, recs):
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
    bl = json.load(open(os.path.join(FIT, "data_fit_floor_J_jpg2full.json"), encoding="utf-8"))
    par0 = np.array(bl["par"], float)
    prior = np.array(K.PRIOR, float)
    th_ad = par0[:12] / prior
    out = {"table": TABLE, "adopted_theta_over_prior": th_ad.tolist(), "runs": {}}
    for floor in (0.00267, 0.0005, 0.0):
        K.MEAN_FLOOR[RES] = floor
        o = K.fit(par0, RES, recs, data, base, der, Sd, N_m0, iters=80, tol=1e-3)
        r = K.residuals(o["par"], RES, recs, data, base, der, Sd, N_m0)
        mr = mean_rows(r, recs)
        th = o["par"][:12]
        sg = np.array(o.get("sigma_sol", np.full(o["par"].size, np.nan)), float)[:12]
        out["runs"]["%g" % floor] = {"floor": floor, "chi2": float(o["chi2_sol"]), "iters": int(o["iters"]),
                                     "theta": th.tolist(), "theta_over_prior": (th / prior).tolist(),
                                     "sigma_over_prior": (sg / prior).tolist(), "mean_rows_stat_only": mr.tolist(),
                                     "mean_rows_ss": float(mr @ mr), "par": o["par"].tolist()}
        print("floor %.2f MeV chi2 %8.3f it %2d  mean rows (stat-only) ss %7.2f [%s]"
              % (floor * 1e3, o["chi2_sol"], o["iters"], mr @ mr, " ".join("%+.1f" % v for v in mr)), flush=True)
        print("   theta/prior " + " ".join("%s %+.2f" % (n, v) for n, v in zip(K.NAMES, th / prior)), flush=True)
        print("   sigma/prior " + " ".join("%.3f" % v for v in sg / prior), flush=True)
    z = out["runs"]["0"]
    out["tests"] = {"R1": 440 <= z["chi2"] <= 480,
                    "R2": abs(z["theta_over_prior"][5]) < 2 and abs(z["theta_over_prior"][11]) < 1.5,
                    "R3": z["mean_rows_ss"] < 30,
                    "R4": 436 <= out["runs"]["0.00267"]["chi2"] <= 446,
                    "R5": abs(z["theta_over_prior"][1] - th_ad[1]) < 0.1 and abs(z["theta_over_prior"][7] - th_ad[7]) < 0.1}
    out["tests"] = {k: bool(v) for k, v in out["tests"].items()}
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "jrefit.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
