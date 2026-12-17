# -*- coding: utf-8 -*-
"""How much do the fields, and through them the peak predicted for the Upsilon, depend on the pass weight of the
J/psi model?  One more two-pass solve, identical to 'main_n2.0' of gt_run.py except that the J/psi model pairs are NOT
multiplied by the probability that both muons have a global track (the J/psi DATA stay under the rule).  PROBE, GPU.

Why.  With the kernel alone (no fitted correction) the four resonances ask for different peak shifts in the spectrum
fits of 2026-12-04 (units 1e-4): J/psi -9.03 +- 0.11, Z -9.23 +- 0.18, Upsilon -8.18 +- 0.31, psi(2S) -8.40 +- 0.67
(`probes/2026-12-09_horev1_kit/reference_results.json`, variant B).  So the Upsilon's offset (+1.11 +- 0.31 with the
fields) is there before any field.  In the same fits the J/psi template's peak moves by 0.46 when its pass weight is
dropped (variant N_nopass +0.64 against N +0.18), and the Upsilon's muons have the J/psi's mean 1/pT (0.0720 against
0.0755 per GeV), so whatever moves the J/psi's modelled peak should move the Upsilon's prediction almost one to one.
This run measures that lever instead of arguing it.

What it does.  Imports gt_run (not modified), adds the run 'jnopass' to its plan, replaces the pass-probability
function of the J/psi chain by one, and writes `gt_run_jw.json` and `gt_fields_jw.npz` (key `jnopass`).  The tests
block at the end of gt_run.main needs the runs of the main plan and is skipped here.

Known answer
  KJ1 (smoke and full): with the patch switched off (GT_JW_PATCH=0) the run 'jnopass' reproduces 'main_n2.0' of
      `gt_run<TAG>.json`: largest difference below 1e-6 posterior errors.  (Run it first.)

Predictions (written 2026-12-09 before the run; probabilities)
  PJ1 (0.6) the common scale moves by less than 0.5 of its posterior error; the mean of L over the 8 eta bins rises
            by 0.4 to 1.5 MeV (on 2026-12-04 the weight lowered L by 0.46 to 1.35 MeV per bin).
  PJ2 (0.5) the Upsilon's combined delta, with templates made from these fields, is lower than with 'main_n2.0' by
            0.25 to 0.6 (1e-4).   [judged after the templates and the fit, in the NOTE]
  PJ3 (0.6) the J/psi's own delta with these fields and the template without the pass weight (N_nopass) is within
            0.25 of zero.          [judged after the fit]
  PJ4 (0.6) K of the four inner eta bins moves by less than 0.002 in the mean.

usage: [NC_SMOKE=1] [GT_JW_PATCH=0] python -B gt_run_jweight.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gt_run as GR  # noqa: E402

PATCH = os.environ.get("GT_JW_PATCH", "1") == "1"
NAME = "jnopass" if PATCH else "jnopass_patch_off"


def main():
    base_tag = GR.TAG
    GR.PLAN[NAME] = GR.PLAN["main_n2.0"]
    GR.RUNS[:] = [NAME]
    GR.TAG = base_tag + "_jw"
    if PATCH:
        GR.DA.eps_net = lambda net, sc, D, *a, **k: np.ones_like(np.asarray(D, dtype=np.float64))
    try:
        GR.main()
    except KeyError as e:                                  # the tests block of gt_run.main (needs the main plan's runs)
        print("tests block of gt_run.main skipped (%s is not part of this variant)" % e, flush=True)
    new = json.load(open(os.path.join(HERE, "gt_run%s_jw.json" % base_tag), encoding="utf-8"))["runs"][NAME]
    ref = json.load(open(os.path.join(HERE, "gt_run%s.json" % base_tag), encoding="utf-8"))["runs"]["main_n2.0"]
    E, SD = np.array(new["est"]), np.array(ref["sd"])
    d = (E - np.array(ref["est"])) / SD
    out = {"label": "probe; the J/psi model without its pass weight; data readings are not results", "run": NAME, "patch": PATCH,
           "largest_move_in_posterior_errors": float(np.max(np.abs(d[:40]))),
           "scale_moves": [float(v) for v in d[0:8]], "K_moves": [float(v) for v in d[16:24]], "L_moves": [float(v) for v in d[24:32]],
           "common_scale_move_in_errors": float(d[40]), "common_scale_1e-3": [float(1e3 * E[40]), float(1e3 * np.array(ref["est"])[40])],
           "L_mean_MeV": [float(1e3 * E[24:32].mean()), float(1e3 * np.array(ref["est"])[24:32].mean())],
           "K_inner_mean": [float(E[18:22].mean()), float(np.array(ref["est"])[18:22].mean())],
           "chi2": new["chi2"], "chi2_main": ref["chi2"]}
    T = out["tests"] = {}
    if not PATCH:
        T["KJ1"] = {"largest_difference_in_posterior_errors": out["largest_move_in_posterior_errors"], "pass": bool(out["largest_move_in_posterior_errors"] < 1e-6)}
    else:
        dl = out["L_mean_MeV"][0] - out["L_mean_MeV"][1]
        T["PJ1"] = {"common_scale_move_in_errors": out["common_scale_move_in_errors"], "L_mean_rise_MeV": dl, "hit": bool(abs(out["common_scale_move_in_errors"]) < 0.5 and 0.4 <= dl <= 1.5)}
        dk = out["K_inner_mean"][0] - out["K_inner_mean"][1]
        T["PJ4"] = {"K_inner_move": dk, "hit": bool(abs(dk) < 0.002)}
    json.dump(out, open(os.path.join(HERE, "gt_run_jweight%s%s.json" % (base_tag, "" if PATCH else "_patch_off")), "w", encoding="utf-8"), indent=1)
    print("scale moves [posterior errors] " + " ".join("%+.2f" % v for v in out["scale_moves"]) + " | common %+.2f" % out["common_scale_move_in_errors"], flush=True)
    print("K moves " + " ".join("%+.2f" % v for v in out["K_moves"]) + " | L moves " + " ".join("%+.2f" % v for v in out["L_moves"]), flush=True)
    print("L mean [MeV] %.2f (main %.2f) | K inner %.4f (main %.4f) | chi2 %s" % (out["L_mean_MeV"][0], out["L_mean_MeV"][1], out["K_inner_mean"][0], out["K_inner_mean"][1], json.dumps(new["chi2"])), flush=True)
    print("tests: " + json.dumps(T), flush=True)


if __name__ == "__main__":
    main()
