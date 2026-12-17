# -*- coding: utf-8 -*-
"""Expected errors of the held-out readings (delta, s) per cell, for a rule that says BEFORE the fit which cells are judged
(probe; CPU).

Label: probe; exploratory numbers, not results.  One check (Fable); no second implementation.

Why.  On 2026-12-03 the psi(2S) cells 17 and 18 were left out of the combined values because their fit ran to a bound,
a rule written after the fact; on 2026-12-09 the same rule, with fields that moved by a fraction of an error, left out
cell 17 only.  A rule that reads the fit's own outcome cannot be frozen.  Proposal (for Ziqing, not a decision): a cell
is judged only if both of its readings would be "set by the data" in the sense already decided on 2026-11-26 (the error
from the data alone is at most one third of the prior width), with the error taken from the EXPECTED spectrum, not from
the fit to the data:
    expected error of s      <= 0.15 / 3 = 0.05          (prior of the resolution stretch, 15 %)
    expected error of delta  <= 2e-3 / 3 = 6.67 [1e-4]   (prior of the scale, 2e-3)
The expected spectrum of a cell is the fixed-template fit's expectation (delta = 0, s = 1, fitted yields and background):
it depends on the data through the yields and the background level, not through the residuals of delta or s.

Method.  Templates of phase B (tag _p1, model N), data and build exactly as interp/gi_fit.py.  Per cell: fit_fixed on
the data (gives the expectation mu), closure on the data (the phase-B reading), closure on mu (the expected errors).

Known answers (set before the first run)
  KE1  the closure on the data reproduces interp/gi_fit_results_p1.json per cell: |delta| within 1e-6 [1e-4], |s| within 1e-9.
  KE2  the closure on the expectation returns delta = 0 and s = 1: |delta| < 1e-2 [1e-4], |s - 1| < 1e-4, in every cell.
Predictions (written before the first run, with my probability)
  PE1 (0.7) all eight Upsilon cells meet the rule, in both same-sign configurations.
  PE2 (0.6) of the psi(2S) cells, exactly 17 and 18 fail the rule.
  PE3 (0.6) where the fit to the data is away from its bounds and within 3 errors of (0, 1), the expected errors are within
            20 % of the fitted ones.
Output: gt_asimov_errors.json.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "interp"))
import gi_fit as GF  # noqa: E402

NF, HF = GF.NF, GF.HF
LIM_S, LIM_D = 0.15 / 3.0, 20.0 / 3.0
CONF = [("psi2S|rule, SS all", "psi2S", False, None, ("D", "psi2S_os", "psi2S_ss_all")),
        ("Ups|glob|weighted, reference N", "Ups", True, "N", ("G", "Ups_os_glob", "Ups_ss_glob")),
        ("Ups|glob, SS all|weighted, reference N", "Ups", True, "N", ("G", "Ups_os_glob", "Ups_ss_all")),
        ("Jpsi|rule, SS all", "Jpsi", False, None, ("D", "Jpsi_os", "Jpsi_ss_all"))]


def main():
    t0 = time.time()
    sys.stdout.reconfigure(encoding="utf-8")
    GF.TAG, GF.SM = "_p1", ""
    M = {l: GF.load_model(l) for l in ("psi2S", "Y1S", "Y2S", "Y3S", "Jpsi")}
    data = {"D": dict(np.load(os.path.join(GF.NI_DIR, "ni_data.npz"))), "G": dict(np.load(os.path.join(GF.HERE, "gi_data.npz")))}
    ref = json.load(open(os.path.join(GF.HERE, "gi_fit_results_p1.json"), encoding="utf-8"))["configurations"]
    res = {"label": "probe; exploratory", "rule": {"expected_err_s_at_most": LIM_S, "expected_err_delta1e4_at_most": LIM_D,
                                                  "source": "one third of the prior width (0.15 and 2e-3), the 3x rule of 2026-11-26"},
           "configurations": {}}
    ke1_d, ke1_s, ke2_d, ke2_s = 0.0, 0.0, 0.0, 0.0
    pe3 = []
    for name, reg, wt, rf, (src, o, s) in CONF:
        B = NF.build(reg, ["N"], wt, rf, data[src][o], data[src][s], M)
        rc = ref[name]["variants"]["N"]["cells"]
        cells = {}
        for c, d in B["cells"].items():
            T, T2 = d["T"]["N"], d["T2"]["N"]
            a = (d["ss"], B["fe"], T, T2, d["poles"], B["de"], B["x"])
            f0 = HF.fit_fixed(d["os"], *a)
            cd = HF.closure(d["os"], *a)
            ca = HF.closure(np.asarray(f0["mu"], dtype=np.float64), *a)
            r = rc[str(c)]
            ke1_d, ke1_s = max(ke1_d, abs(cd["delta1e4"] - r["delta1e4"])), max(ke1_s, abs(cd["s"] - r["s"]))
            ke2_d, ke2_s = max(ke2_d, abs(ca["delta1e4"])), max(ke2_s, abs(ca["s"] - 1.0))
            judged = bool(np.isfinite(ca["err_s"]) and np.isfinite(ca["err_delta1e4"]) and ca["err_s"] <= LIM_S and ca["err_delta1e4"] <= LIM_D)
            sig = float((f0["p"][0] * np.asarray(f0["tm"][0])).sum())
            cells[str(c)] = {"n_data": float(d["os"].sum()), "first_line_yield": sig,
                             "data_fit": {q: cd[q] for q in ("delta1e4", "err_delta1e4", "s", "err_s", "at_bound")},
                             "expected": {"err_delta1e4": ca["err_delta1e4"], "err_s": ca["err_s"], "delta1e4": ca["delta1e4"], "s": ca["s"],
                                          "at_bound": bool(ca["at_bound"])},
                             "judged_by_the_rule": judged}
            near = (not cd["at_bound"]) and abs(cd["delta1e4"]) < 3 * cd["err_delta1e4"] and abs(cd["s"] - 1) < 3 * cd["err_s"]
            if near:
                pe3.append((name, int(c), ca["err_delta1e4"] / cd["err_delta1e4"], ca["err_s"] / cd["err_s"]))
            print("%-40s cell %2d  n %7.0f  fit delta %+7.2f +- %5.2f  s %.4f +- %.4f %s | expected err delta %5.2f  s %.4f  -> %s"
                  % (name, c, d["os"].sum(), cd["delta1e4"], cd["err_delta1e4"], cd["s"], cd["err_s"], "B" if cd["at_bound"] else " ",
                     ca["err_delta1e4"], ca["err_s"], "judged" if judged else "reported only"), flush=True)
        res["configurations"][name] = {"region": reg, "cells": cells, "judged": [int(c) for c in cells if cells[c]["judged_by_the_rule"]],
                                       "reported_only": [int(c) for c in cells if not cells[c]["judged_by_the_rule"]]}
    U1 = res["configurations"]["Ups|glob|weighted, reference N"]
    U2 = res["configurations"]["Ups|glob, SS all|weighted, reference N"]
    P = res["configurations"]["psi2S|rule, SS all"]
    rat = np.array([[a, b] for _, _, a, b in pe3]) if pe3 else np.zeros((0, 2))
    res["tests"] = {"KE1": {"largest_abs_diff_delta1e4": ke1_d, "largest_abs_diff_s": ke1_s, "pass": bool(ke1_d < 1e-6 and ke1_s < 1e-9)},
                    "KE2": {"largest_abs_delta1e4": ke2_d, "largest_abs_s_minus_1": ke2_s, "pass": bool(ke2_d < 1e-2 and ke2_s < 1e-4)},
                    "PE1": {"reported_only": {"rule on both signs": U1["reported_only"], "rule on OS, all SS": U2["reported_only"]},
                            "hit": bool(not U1["reported_only"] and not U2["reported_only"])},
                    "PE2": {"reported_only": P["reported_only"], "hit": bool(sorted(P["reported_only"]) == [17, 18])},
                    "PE3": {"cells": len(pe3), "ratio_expected_over_fitted_min_max_delta": [float(rat[:, 0].min()), float(rat[:, 0].max())] if len(pe3) else None,
                            "ratio_expected_over_fitted_min_max_s": [float(rat[:, 1].min()), float(rat[:, 1].max())] if len(pe3) else None,
                            "hit": bool(len(pe3) and (np.abs(rat - 1.0) <= 0.2).all())}}
    res["wall_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "gt_asimov_errors.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("tests: " + json.dumps(res["tests"], default=float))
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
