# -*- coding: utf-8 -*-
"""The joint fit with the pieces of the rebuild switched on one at a time.

Machinery: kbase1.py (prior once, two passes, tolerance 1e-4, errors from the Jacobian at the pass-two solution).
Start: kjoint.json's solution.  For every variant: whiteners frozen at the start, two passes; then whiteners
refrozen at that solution and two passes again.  The second result is the reading (the start is the old
solution, far from some of the new ones); the first result of V0 is the known answer.

  V0  adopted: old J/psi table, floors 90.66 MeV (Z) and 2.67 MeV (J/psi), charge variance Q2 = 0.01
  V1  new J/psi table (steps cut after the kernel and the correction layer, weights W1), floors as adopted
  V2  V1 with no floor on the J/psi mean rows
  V3  V1 with no floor on either resonance
  V4  V3 with the charge row's variance measured in the data's window (kcharge.py's wrapper)
The Z table is the adopted one in all variants (unweighted pool): its rebuild is a later step.
Probe, sandbox; nothing here may be quoted; the baseline kbase1.json is not touched.

Written before the run (2026-12-03):
  J1        V0, first result: chi2 620.2158 to 1e-3 (kbase1.json).
  J2 (0.6)  V3: chi2 between 640 and 720.
  J3 (0.6)  V3: sigma(a_g0) and sigma(a_g1) are below 0.4 of the baseline's (the Z mean rows count again).
  J4 (0.5)  V3: both eps within 1.5 prior widths of zero.
  J5 (0.5)  V3: the thirteen mean rows' sum of squares is below 60.
  J6 (0.6)  V4 against V3: sigma(d_g0) and sigma(d_g1) shrink to between 0.15 and 0.30;
     (0.4)  kappa_g1 moves by less than one V3 sigma.
usage: python -B jointrefit.py  -> jointrefit.json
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
sys.path.insert(0, FIT)
import kcharge as KC  # noqa: E402  (wraps bg_like.window_cov; off unless MODE["on"])

K1, KB, KF, RES = KC.K1, KC.KB, KC.KF, KC.RES
FLOOR = dict(KF.MEAN_FLOOR_MEASURED)
ADOPTED_TABLE = os.environ["KF_J_MODEL"]      # set by kbase.py at import: ktheta_v5_J_jpg2full_full.json
VARIANTS = [("V0", False, {"Z": 1, "J": 1}, False), ("V1", True, {"Z": 1, "J": 1}, False),
            ("V2", True, {"Z": 1, "J": 0}, False), ("V3", True, {"Z": 0, "J": 0}, False),
            ("V4", True, {"Z": 0, "J": 0}, True)]


def rows_of(ctx, offset):
    idx, pos = [], 0
    for res in RES:
        cells = KF.CELLS[res]
        for k in range(len(cells)):
            nb = len(ctx[res]["recs"][k]["xc"])
            idx.append(pos + nb + offset)
            pos += nb + 5
        pos += (12 if res == RES[0] else 0) + len(cells)
    return idx


def run(new_table, floors, charge, x0):
    if new_table:
        os.environ["KF_J_MODEL"] = TABLE
    else:
        os.environ["KF_J_MODEL"] = ADOPTED_TABLE
    for i, r in enumerate(RES):
        KF.MEAN_FLOOR[r] = FLOOR["Z" if i == 0 else "J"] * floors["Z" if i == 0 else "J"]
    ctx = K1.context(prior_once=True)
    res = []
    x = x0
    for _ in range(2):
        KC.TABLE.clear()
        KC.MODE["on"] = False
        KC.measured(ctx, x)
        KC.MODE["on"] = charge
        KB.refreeze(x, ctx)
        o = K1.two_pass(x, ctx)
        r = KB.r_of(o["x2"], ctx)
        res.append({"chi2_1": o["chi2_1"], "chi2_2": o["chi2_2"], "iters": o["iters"], "nrow": o["nrow"],
                    "theta": o["x2"][:12].tolist(), "sigma": o["sigma"][:12].tolist(), "par": o["x2"].tolist(),
                    "mean_rows": r[rows_of(ctx, 1)].tolist(), "var_rows": r[rows_of(ctx, 2)].tolist(),
                    "charge_rows": r[rows_of(ctx, 3)].tolist()})
        x = o["x2"]
    KC.MODE["on"] = False
    return res


def main():
    kj = json.load(open(os.path.join(FIT, "kjoint.json"), encoding="utf-8"))
    kb1 = json.load(open(os.path.join(FIT, "kbase1.json"), encoding="utf-8"))
    x0 = np.array(kj["par"], float)
    prior = np.array(KF.PRIOR, float)
    th0, sg0 = np.array(kb1["theta"]), np.array(kb1["sigma"][:12])
    tier = lambda r: "data" if r <= 0.316 else ("prior" if r >= 0.949 else "partial")
    out = {"names": list(KF.NAMES), "baseline": {"theta": th0.tolist(), "sigma": sg0.tolist()}, "variants": {}}
    for tag, nt, fl, ch in VARIANTS:
        first, second = run(nt, fl, ch, x0)
        th, sg = np.array(second["theta"]), np.array(second["sigma"])
        second.update({"rho": (sg / prior).tolist(), "tier": [tier(v) for v in sg / prior],
                       "move_over_baseline_sigma": ((th - th0) / sg0).tolist(),
                       "sigma_over_baseline": (sg / sg0).tolist(), "theta_over_prior": (th / prior).tolist()})
        out["variants"][tag] = {"new_table": nt, "floors": fl, "charge_measured": ch, "first": first,
                                "second": second}
        ss = lambda v: float(np.dot(v, v))
        print("%s  chi2 first %.4f  refrozen %.4f  iters %s | mean rows ss %.1f  var rows ss %.1f  charge rows ss %.1f"
              % (tag, first["chi2_2"], second["chi2_2"], second["iters"], ss(second["mean_rows"]),
                 ss(second["var_rows"]), ss(second["charge_rows"])), flush=True)
        print("    theta/prior " + " ".join("%+.2f" % v for v in th / prior), flush=True)
        print("    rho         " + " ".join("%.3f" % v for v in sg / prior), flush=True)
        print("    move        " + " ".join("%+.2f" % v for v in (th - th0) / sg0), flush=True)
    v = out["variants"]
    v3, v4 = v["V3"]["second"], v["V4"]["second"]
    s3, s4 = np.array(v3["sigma"]), np.array(v4["sigma"])
    out["tests"] = {
        "J1": bool(abs(v["V0"]["first"]["chi2_2"] - kb1["chi2_pass2"]) < 1e-3),
        "J2": bool(640 <= v3["chi2_2"] <= 720),
        "J3": bool(s3[0] / sg0[0] < 0.4 and s3[6] / sg0[6] < 0.4),
        "J4": bool(abs(v3["theta_over_prior"][5]) < 1.5 and abs(v3["theta_over_prior"][11]) < 1.5),
        "J5": bool(float(np.dot(v3["mean_rows"], v3["mean_rows"])) < 60),
        "J6a": bool(0.15 <= s4[4] / s3[4] <= 0.30 and 0.15 <= s4[10] / s3[10] <= 0.30),
        "J6b": bool(abs(v4["theta"][7] - v3["theta"][7]) / s3[7] < 1.0)}
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "jointrefit.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
