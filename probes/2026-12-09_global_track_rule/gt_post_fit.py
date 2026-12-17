# -*- coding: utf-8 -*-
"""The posterior of the fields carried to the held-out readings: spectrum fits of psi(2S) and the Upsilon lines with the
templates of every posterior draw (probe; CPU).

Label: probe; exploratory numbers, not results.  One check (Fable); no second implementation.

Question.  G4 compares, per cell of a held-out resonance, how far the template's peak must still be moved (delta) and by
how much its width must still be stretched (s), with zero and one.  The error of that comparison has three parts
(decided 2026-11-28): the statistical error of the fit, the error of the prediction that comes from the posterior of the
trained fields, and the rows of the systematic table.  This script measures the second part: the spread of delta and s,
per cell and combined, over field vectors drawn from N(x_hat, H^-1) (gt_posterior_draws.py), with templates rebuilt for
every draw (gt_post_templates.sh, interp/gi_model.py unchanged) and the fits of interp/gi_fit.py's machinery unchanged
(ni_fit.build / work, ho_fit.combine).

Configurations (model N only)
  psi2S|rule, SS all                          charmonium data of 12-04 under the rule, all same-sign pairs times a line
  Ups|glob|weighted, reference N              rule on both signs (the reading declared first on 2026-12-09)
  Ups|glob, SS all|weighted, reference N      rule on opposite sign, all same-sign pairs

Cell sets for the combined values (fixed here, not by the fit's outcome)
  psi2S: "six" = 2 3 7 8 12 13 (the two endcap cells 17, 18 left out), "all" = the eight cells
  Ups  : "all" = the eight cells

Environment
  GT_POST_SMOKE  1: smoke templates (gi_*_post_<key>_smoke.npz), keys central and draw00; no comparison with phase B
  NI_WORKERS     processes (default 6)

Known answer (set before the first run)
  KF1  (real mode) the key "central" reproduces interp/gi_fit_results_p1.json (same fields, templates rebuilt): for the
       three configurations and every cell, |delta - delta_p1| < 1e-3 [1e-4] and |s - s_p1| < 1e-5.
Predictions (written 2026-12-09 before any run of this script, with my probability)
  PF1 (0.6) the spread of the Upsilon's combined delta over the draws lies between 0.08 and 0.25 [1e-4] (the statistical
       error is 0.31): the J/psi pins the scale at almost the Upsilon's mean 1/pT, so the posterior adds less than the
       statistical error but not nothing.
  PF2 (0.6) the spread of the Upsilon's combined s lies between 0.0015 and 0.005 (statistical 0.0036).
  PF3 (0.6) the spread of psi(2S)'s combined delta (six cells) is within a factor 2 of the Upsilon's.
  PF4 (0.7) no cell that is away from its bounds in "central" reaches a bound in any draw.

Second use (GT_POST_NAME=var): the variants of the solve under the rule (gt_fields.npz: windows 1.5 / 2.5 sigma68 and
frozen, Z pass weight off, same-sign factor 1.5 / 2.0, |dxy| < 0.05 cm, and "record" = no rule) in place of the draws;
the held-out templates are otherwise unchanged.  Each key is read as a shift against main_n2p0: these are rows of the
systematic table carried to delta and s.  KF1 applies (main_n2p0 rebuilt reproduces phase B).
Predictions for this use (written 2026-12-09 before any run, Upsilon combined, "rule on OS, all SS"):
  PW1 (0.6) window 1.5 sigma68 moves s by +0.002 to +0.008 and window 2.5 by -0.006 to -0.001 (K of the inner eta bins is
       0.068, 0.073, 0.077 in the three windows; a smaller K makes the template narrower); the frozen window moves s by
       -0.025 to -0.010.
  PW2 (0.5) windows 1.5 and 2.5 each move delta by less than 0.2 [1e-4] in absolute value.
  PW3 (0.7) same-sign factor 1.5 and 2.0, |dxy| < 0.05 cm and "Z pass weight off" each move delta by less than 0.1 and s
       by less than 0.003.
  PW4 (0.6) "record" (fields solved without the rule) moves s by -0.004 to -0.001 and delta by less than 0.05.
Output: gt_<name>_fit<_smoke>.json (per configuration and cell: central value, statistical error, the values of the draws,
their standard deviation with ddof = 1, the mean shift; the same for the combined values).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "interp"))
import gi_fit as GF  # noqa: E402   (module level only: imports ni_fit, ho_fit; main() is not run)

NF, HF = GF.NF, GF.HF
SMOKE = os.environ.get("GT_POST_SMOKE", "") == "1"
SFX = "_smoke" if SMOKE else ""
# GT_POST_NAME = post (default): draws of the posterior, fields file gt_fields_post<_smoke>.npz, central key "central".
# GT_POST_NAME = var           : variants of the solve, fields file gt_fields.npz, central key "main_n2p0"; the other keys
#                                are read as shifts against it (rows of the systematic table), not as a spread.
NAME = os.environ.get("GT_POST_NAME", "post")
CENTRAL = "central" if NAME == "post" else "main_n2p0"
FIELDS = os.path.join(HERE, "gt_fields_post%s.npz" % SFX) if NAME == "post" else os.path.join(HERE, "gt_fields.npz")
if os.environ.get("GT_POST_FIELDS"):                       # another fields file whose keys include main_n2p0 (e.g. gt_fields_jmaps.npz)
    FIELDS = os.path.join(HERE, os.environ["GT_POST_FIELDS"])
SETS = {"psi2S": {"six": [2, 3, 7, 8, 12, 13], "all": [2, 3, 7, 8, 12, 13, 17, 18]}, "Ups": {"all": [2, 3, 7, 8, 12, 13, 17, 18]}}
CONF = [("psi2S|rule, SS all", "psi2S", False, None, ("D", "psi2S_os", "psi2S_ss_all")),
        ("Ups|glob|weighted, reference N", "Ups", True, "N", ("G", "Ups_os_glob", "Ups_ss_glob")),
        ("Ups|glob, SS all|weighted, reference N", "Ups", True, "N", ("G", "Ups_os_glob", "Ups_ss_all"))]
LINES_USED = ("psi2S", "Y1S", "Y2S", "Y3S")


def load(line, key):
    GF.TAG, GF.SM = "_%s_%s" % (NAME, key), SFX
    return GF.load_model(line)


def sd(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.std(a, ddof=1)) if a.size > 1 else float("nan")


def main():
    t0 = time.time()
    sys.stdout.reconfigure(encoding="utf-8")
    keys = list(np.load(FIELDS).files)
    if SMOKE:
        keys = ["central", "draw00"]
    draws = [k for k in keys if k != CENTRAL]
    data = {"D": dict(np.load(os.path.join(GF.NI_DIR, "ni_data.npz"))), "G": dict(np.load(os.path.join(GF.HERE, "gi_data.npz")))}
    tasks = []
    for key in keys:
        M = {l: load(l, key) for l in LINES_USED}
        for name, reg, wt, ref, (src, o, s) in CONF:
            for l in GF.LINES[reg]:
                if "N" not in M[l]["h"]:
                    raise SystemExit("variant N missing for line %s, key %s" % (l, key))
            B = NF.build(reg, ["N"], wt, ref, data[src][o], data[src][s], M)
            for c, d in B["cells"].items():
                tasks.append((key + "||" + name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
    print("%d cell fits: %d keys x %d configurations (%s)" % (len(tasks), len(keys), len(CONF), "smoke" if SMOKE else "real"), flush=True)
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("NI_WORKERS", "6"))) as ex:
        for name, c, out in ex.map(NF.work, tasks):
            got.setdefault(name, {})[int(c)] = out["N"][0]
    res = {"label": "probe; exploratory", "mode": "smoke" if SMOKE else "real", "name": NAME, "keys": keys, "central_key": CENTRAL,
           "other_keys_in_the_order_of_the_lists": draws, "fields_file": FIELDS, "configurations": {}}
    for name, reg, wt, ref, _ in CONF:
        cen = got[CENTRAL + "||" + name]
        cells = {}
        for c in sorted(cen):
            dv = [got[k + "||" + name][c] for k in draws]
            cells[str(c)] = {"central": {q: cen[c][q] for q in ("delta1e4", "err_delta1e4", "s", "err_s", "at_bound", "fixed_chi2", "fixed_ndf")},
                             "draws_delta1e4": [d["delta1e4"] for d in dv], "draws_s": [d["s"] for d in dv],
                             "draws_at_bound": [bool(d["at_bound"]) for d in dv],
                             "sd_delta1e4": sd([d["delta1e4"] for d in dv]), "sd_s": sd([d["s"] for d in dv]),
                             "mean_shift_delta1e4": float(np.mean([d["delta1e4"] for d in dv]) - cen[c]["delta1e4"]) if dv else float("nan"),
                             "mean_shift_s": float(np.mean([d["s"] for d in dv]) - cen[c]["s"]) if dv else float("nan")}
        comb = {}
        for sname, cl in SETS[reg].items():
            def cmb(k, q, e):
                g = got[k + "||" + name]
                return HF.combine([g[c][q] for c in cl], [g[c][e] for c in cl])
            cd, cs = cmb(CENTRAL, "delta1e4", "err_delta1e4"), cmb(CENTRAL, "s", "err_s")
            dd = [cmb(k, "delta1e4", "err_delta1e4")["mean"] for k in draws]
            ds = [cmb(k, "s", "err_s")["mean"] for k in draws]
            comb[sname] = {"cells": cl, "central_delta1e4": cd, "central_s": cs, "draws_delta1e4": dd, "draws_s": ds,
                           "sd_delta1e4": sd(dd), "sd_s": sd(ds),
                           "mean_shift_delta1e4": float(np.mean(dd) - cd["mean"]) if dd else float("nan"),
                           "mean_shift_s": float(np.mean(ds) - cs["mean"]) if ds else float("nan")}
            print("%-42s %-4s delta %+6.2f +- %.2f (stat) +- %.2f (s.d. over the other keys)   s %.4f +- %.4f (stat) +- %.4f (s.d. over the other keys)"
                  % (name, sname, cd["mean"], cd["err"], comb[sname]["sd_delta1e4"], cs["mean"], cs["err"], comb[sname]["sd_s"]), flush=True)
            if NAME != "post":
                for k, a, b in zip(draws, dd, ds):
                    print("      %-12s shift of delta %+6.3f   shift of s %+8.5f" % (k, a - cd["mean"], b - cs["mean"]), flush=True)
        res["configurations"][name] = {"region": reg, "cells": cells, "combined": comb}
    tests = {}
    if not SMOKE:
        ref = json.load(open(os.path.join(GF.HERE, "gi_fit_results_p1.json"), encoding="utf-8"))["configurations"]
        worst_d, worst_s, n = 0.0, 0.0, 0
        for name, _, _, _, _ in CONF:
            rc = ref[name]["variants"]["N"]["cells"]
            for c, v in res["configurations"][name]["cells"].items():
                worst_d = max(worst_d, abs(v["central"]["delta1e4"] - rc[c]["delta1e4"]))
                worst_s = max(worst_s, abs(v["central"]["s"] - rc[c]["s"]))
                n += 1
        tests["KF1"] = {"cells_compared": n, "largest_abs_diff_delta1e4": worst_d, "largest_abs_diff_s": worst_s,
                        "pass": bool(worst_d < 1e-3 and worst_s < 1e-5)}
    if not SMOKE and NAME == "post":
        U = res["configurations"]["Ups|glob, SS all|weighted, reference N"]["combined"]["all"]
        U2 = res["configurations"]["Ups|glob|weighted, reference N"]["combined"]["all"]
        P = res["configurations"]["psi2S|rule, SS all"]["combined"]["six"]
        tests["PF1"] = {"sd_delta_Ups_all_SS": U["sd_delta1e4"], "sd_delta_Ups_rule_both": U2["sd_delta1e4"],
                        "hit": bool(0.08 <= U["sd_delta1e4"] <= 0.25 and 0.08 <= U2["sd_delta1e4"] <= 0.25)}
        tests["PF2"] = {"sd_s_Ups_all_SS": U["sd_s"], "sd_s_Ups_rule_both": U2["sd_s"],
                        "hit": bool(0.0015 <= U["sd_s"] <= 0.005 and 0.0015 <= U2["sd_s"] <= 0.005)}
        r = P["sd_delta1e4"] / U["sd_delta1e4"] if U["sd_delta1e4"] > 0 else float("nan")
        tests["PF3"] = {"sd_delta_psi2S_six": P["sd_delta1e4"], "ratio_to_Ups": r, "hit": bool(0.5 <= r <= 2.0)}
        nb = 0
        for name, _, _, _, _ in CONF:
            for c, v in res["configurations"][name]["cells"].items():
                if not v["central"]["at_bound"]:
                    nb += int(any(v["draws_at_bound"]))
        tests["PF4"] = {"cells_free_in_central_that_reach_a_bound_in_a_draw": nb, "hit": bool(nb == 0)}
    res["tests"] = tests
    res["wall_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "gt_%s_fit%s.json" % (NAME, SFX)), "w", encoding="utf-8"), indent=1, default=float)
    print("tests: " + json.dumps(tests, default=float))
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
