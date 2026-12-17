# -*- coding: utf-8 -*-
"""The row "the Z's truth sample against the full simulation's generator", folded onto the readings: the two-pass
solve 'main_n2.0' of gt_run.py repeated with the Z MODEL's mass raised by a fixed amount.  PROBE, GPU.

Why.  The probe of 2026-12-09 (`probes/2026-12-09_z_truth_window_means/`) measured the full simulation's generator
against our Z sample in the window 81-101 GeV: +37.1 MeV, of which about 30 MeV is the difference of the two width
conventions (not an error of our truth) and +6.6 +- 1.9 MeV is left (five cells together).  What that does to the
fields was never computed.  My arithmetic (two anchors at mean 1/pT of 0.0755 and 0.0280 per GeV, L unconstrained):
raising the Z's truth mass by eps raises the common scale by 1.59 eps and L by eps / 0.0475 GeV, and moves the
Upsilon's prediction by 0.073 eps.  The prior of L (3 MeV) holds L back, so the real response has to be measured.

How.  A truth mass larger by the relative amount eps is the same as both reconstructed muons of the Z model having a
pT larger by eps, i.e. the field E lowered by eps everywhere FOR THE Z BLOCK ONLY (pT_reco = pT_gen / (1 + r'),
r' = ... + E + ...).  gt_run is imported unchanged; the two methods through which a block evaluates the model
(BlockD.stats, BlockD.stats_and_jac) are wrapped so that the Z block sees x + shift.  The J/psi block is untouched.
The response is linear for shifts of this size, so the run uses a round +10 MeV at the pole (eps = 1.0966e-4) and the
readings are scaled to the measured 6.6 MeV afterwards.

Known answers (written 2026-12-09 before any run)
  KZT1  GT_ZT_MEV=0 reproduces 'main_n2.0' of `gt_run<TAG>.json`: largest difference below 1e-6 posterior errors
        (smoke pools; run first).
  KZT2  the wrapper does what it says, and with the right sign: on its first call for the Z block, the group means with
        the shift minus those without, divided by eps * 91.1876 GeV, are positive in every group that has model pairs
        and their median lies between 0.5 and 1.0 (the response of a mean in a window of 2 sigma68 to a shift of the
        whole line; the Upsilon probe of 2026-12-08 found 0.80 for such a window).
Predictions (written 2026-12-09 before any run; per +10 MeV; probabilities)
  PZT1 (0.6) the common scale rises by 0.05 to 0.16 (1e-3)  (unconstrained arithmetic: +0.174).
  PZT2 (0.6) the mean of L over the 8 eta bins rises by 0.5 to 2.2 MeV  (unconstrained: +2.3).
  PZT3 (0.7) K moves by less than 0.3 posterior errors in every eta bin.
  [after the templates and the fits, judged in the NOTE]
  PZT4 (0.6) the Upsilon's combined delta moves by less than 0.12 (1e-4) in absolute value  (arithmetic: +0.08).

usage: [NC_SMOKE=1] GT_ZT_MEV=10 python -B gt_run_ztruth.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gt_run as GR  # noqa: E402

MEV = float(os.environ.get("GT_ZT_MEV", "10"))
MZ = 91.1876
EPS = MEV * 1e-3 / MZ
NAME = "ztruth%g" % MEV if MEV != 0 else "ztruth0"
ND, S2 = GR.ND, GR.ND.S2
NG, NU = S2.NG, S2.NU
SHIFT = np.zeros(NU)
SHIFT[0:NG] = -EPS
SHIFT_T = GR.T64(SHIFT)
ORIG_STATS, ORIG_SJ = ND.BlockD.stats, ND.BlockD.stats_and_jac
SEEN = {}


def stats(self, x):
    if self.res != "Z" or isinstance(x, str) or getattr(self, "_zt_inside", False):
        return ORIG_STATS(self, x)
    xs = SHIFT_T if x is None else x + SHIFT_T
    out = ORIG_STATS(self, xs)
    if "ratio" not in SEEN and MEV != 0:                    # KZT2, once: the same call without the shift
        base = ORIG_STATS(self, x)
        have = (base["S0"] > 1e-20) & (out["S0"] > 1e-20)
        r = ((out["mu"] - base["mu"]) / (EPS * MZ))[have].cpu().numpy()
        SEEN["ratio"] = {"groups": int(have.sum()), "median": float(np.median(r)), "min": float(r.min()), "max": float(r.max()),
                         "share_positive": float((r > 0).mean())}
    return out


def stats_and_jac(self, x):
    if self.res != "Z":
        return ORIG_SJ(self, x)
    self._zt_inside = True
    try:
        return ORIG_SJ(self, x + SHIFT_T)
    finally:
        self._zt_inside = False


def main():
    base_tag = GR.TAG
    GR.PLAN[NAME] = GR.PLAN["main_n2.0"]
    GR.RUNS[:] = [NAME]
    GR.TAG = base_tag + "_zt_%g" % MEV
    ND.BlockD.stats, ND.BlockD.stats_and_jac = stats, stats_and_jac
    try:
        GR.main()
    except KeyError as e:                                  # the tests block of gt_run.main (needs the main plan's runs)
        print("tests block of gt_run.main skipped (%s is not part of this variant)" % e, flush=True)
    new = json.load(open(os.path.join(HERE, "gt_run%s_zt_%g.json" % (base_tag, MEV)), encoding="utf-8"))["runs"][NAME]
    ref = json.load(open(os.path.join(HERE, "gt_run%s.json" % base_tag), encoding="utf-8"))["runs"]["main_n2.0"]
    E, E0, SD = np.array(new["est"]), np.array(ref["est"]), np.array(ref["sd"])
    d = (E - E0) / SD
    out = {"label": "probe; the Z model's mass raised by a fixed amount; data readings are not results", "run": NAME, "shift_MeV": MEV, "eps": EPS,
           "largest_move_in_posterior_errors": float(np.max(np.abs(d[:40]))),
           "scale_moves": [float(v) for v in d[0:8]], "K_moves": [float(v) for v in d[16:24]], "L_moves": [float(v) for v in d[24:32]],
           "scale_moves_1e-3": [float(1e3 * v) for v in (E - E0)[0:8]], "L_moves_MeV": [float(1e3 * v) for v in (E - E0)[24:32]],
           "common_scale_move_in_errors": float(d[40]), "common_scale_1e-3": [float(1e3 * E[40]), float(1e3 * E0[40])],
           "L_mean_MeV": [float(1e3 * E[24:32].mean()), float(1e3 * E0[24:32].mean())],
           "K_inner_mean": [float(E[18:22].mean()), float(E0[18:22].mean())],
           "chi2": new["chi2"], "chi2_main": ref["chi2"]}
    T = out["tests"] = {}
    if MEV == 0:
        T["KZT1"] = {"largest_difference_in_posterior_errors": out["largest_move_in_posterior_errors"], "pass": bool(out["largest_move_in_posterior_errors"] < 1e-6)}
    else:
        r = SEEN.get("ratio")
        T["KZT2"] = dict(r or {}, **{"pass": bool(r is not None and r["share_positive"] == 1.0 and 0.5 < r["median"] < 1.0)})
        per10 = 10.0 / MEV
        ds = per10 * (out["common_scale_1e-3"][0] - out["common_scale_1e-3"][1])
        dl = per10 * (out["L_mean_MeV"][0] - out["L_mean_MeV"][1])
        T["PZT1"] = {"common_scale_rise_1e-3_per_10_MeV": ds, "hit": bool(0.05 <= ds <= 0.16)}
        T["PZT2"] = {"L_mean_rise_MeV_per_10_MeV": dl, "hit": bool(0.5 <= dl <= 2.2)}
        km = per10 * float(np.max(np.abs(d[16:24])))
        T["PZT3"] = {"largest_K_move_in_posterior_errors_per_10_MeV": km, "hit": bool(km < 0.3)}
        out["folded_to_6p6_MeV"] = {"common_scale_1e-3": 0.66 * ds, "common_scale_in_posterior_errors": 0.66 * per10 * out["common_scale_move_in_errors"],
                                     "L_mean_MeV": 0.66 * dl, "error_of_the_input_MeV": 1.9}
    json.dump(out, open(os.path.join(HERE, "gt_run_ztruth_%g%s.json" % (MEV, base_tag)), "w", encoding="utf-8"), indent=1)
    print("Z truth +%g MeV: largest move %.3g posterior errors ; common scale %+.4f (1e-3), %+.3f errors ; mean L %+.3f MeV ; inner K %+.4f"
          % (MEV, out["largest_move_in_posterior_errors"], out["common_scale_1e-3"][0] - out["common_scale_1e-3"][1], out["common_scale_move_in_errors"],
             out["L_mean_MeV"][0] - out["L_mean_MeV"][1], out["K_inner_mean"][0] - out["K_inner_mean"][1]), flush=True)
    print("tests: " + json.dumps(T), flush=True)


if __name__ == "__main__":
    main()
