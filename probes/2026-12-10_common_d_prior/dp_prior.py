# -*- coding: utf-8 -*-
"""A prior of its own for the phi-average of O (the d at each eta) in step two of the field route.  PROBE.

Label: probe; my implementation (Fable), no second implementation.  A PROPOSAL, not adopted: the main configuration
keeps the prior of section 8.3 of the candidate text until Ziqing decides.  Closed worlds only; no data is read.

Why.  Since 2026-12-10 the 116 charge rows are part of the main configuration, and they determine the direction the
mass rows cannot see: the constant common to all eta in O ("the common d").  O's prior is still the one of version 1
of the route (nw_closed_form.priors): 0 +- sO on the average of each of the 8 x 12 coarse cells (sO = 2e-3 for
|eta| < 1.2, 8e-3 above) plus smoothness.  On the average over phi these terms act as
    level   sO / sqrt(12) on each coarse eta bin: 5.8e-4 (|eta| < 1.2), 2.3e-3 (above);
            a constant common to the eight bins: 1 / sqrt(sum_b 12 / sO_b^2) = 2.80e-4
    steps   0.5 (sO_i + sO_i+1) x (0.1 / (0.6 ell)) / sqrt(96) between neighbouring fine eta rows
The charge rows alone give the common d to about 1.04e-4, so the prior is 2.7 times the data's precision where the
rule of 2026-11-22 asks for at least 10: an injected common d of 1e-3 comes back at 88.5 percent (qc_run.json, world
Q1) and the posterior error is 0.35 of that width.  The scale had the same defect and got its own prior on 2026-12-04
(sp_prior.py; Ziqing: "先验可以放宽").  Nobody has decided this for O.

The rule proposed.  The average of O over phi gets the SAME FORM as the scale, K and L:
    level   the average over each coarse eta bin (6 fine rows): 0 +- sigma_b, the 8 bins independent
    steps   the difference of neighbouring fine eta rows:       0 +- 0.5 (sigma_i + sigma_i+1) x 0.1 / (0.6 ell)
with sigma = 2e-3 for |eta| < 1.2 and 2e-2 for |eta| >= 1.2: the frozen priors of d in the twelve-parameter family
(decision record 2026-11-22).  A constant common to the eight bins then has the prior width
1 / sqrt(4 / (2e-3)^2 + 4 / (2e-2)^2) = 0.995e-3, 9.6 times the charge rows' precision.
Untouched: the prior of O's phi structure, and everything of E, K and L (the scale keeps its prior of 2026-12-04).

How.  As sp_prior.matrix.  With v_i the average over phi of fine eta row i of O and u_b the average of the six v_i of
coarse bin b, the base matrix contains exactly
    sum_b (12 / sO_b^2) u_b u_b^T                                   (the 12 coarse cells of a bin share their mean)
    sum_i 96 w_i (v_i+1 - v_i)(v_i+1 - v_i)^T,  w_i = 1 / (0.5 (sO_i + sO_i+1) 0.1 / (0.6 ell))^2
These two are subtracted and the rule's two terms are added.

Known answers (written 2026-12-10 before the first run):
  KD1  my reading of the base matrix: for a pure profile O_ij = m_i (E = K = L = 0), x^T P_base x equals
       sum_b mean_b(m)^2 / l0_b^2 + sum_i (m_i+1 - m_i)^2 / t0_i^2 with the old widths above, to 1e-10 (relative).
  KD2  phi structure untouched: for random O with zero mean over phi in every fine eta row, x^T P x is the same
       under the base and the new matrix to 1e-10 (relative).
  KD3  a pure profile under the new matrix gives sum_b mean_b(m)^2 / sigma_b^2 + sum_i (m_i+1 - m_i)^2 / step_i^2
       to 1e-10 (relative).
  KD4  every element outside the O block is bit for bit that of the base matrix.
  KD5  the new matrix is positive definite (Cholesky succeeds).
  KD6  the width of a constant common to all of O, 1 / sqrt(1^T P 1): 2.80e-4 under the base and 0.995e-3 under the
       new matrix, each within 1 percent.
Prediction (2026-12-10, before the numbers; probability):
  PD1 (0.7) prior sd of the phi-average of O per coarse eta bin under the new matrix: the four bins with |eta| < 1.2
            between 1.4e-3 and 1.9e-3, the four with |eta| >= 1.2 between 0.9e-2 and 1.8e-2.
Variant "_x2" (added 2026-12-10 after the run of the proposal, before the variant was run).  The run showed that with
the wide prior the charge rows give the common d to 1.11e-4, not 1.04e-4 (the narrow per-bin priors had been helping
them), so the constant's width 0.995e-3 is 8.9 times the data's precision, short of the 10 the rule asks for.  The
variant doubles the LEVEL widths (4e-3 and 4e-2 per bin; steps as in the proposal): the mean of the four independent
bins of an |eta| group then has the family's prior of d of that group (2e-3 and 2e-2), and the constant common to
the eight bins has 1.99e-3, 17.9 times the charge rows' precision.  DP_LEVEL_FACTOR=2 DP_VARIANT=_x2.
  KD6 for the variant: the constant's width is LEVEL_FACTOR x 0.995e-3 within 1 percent.  PD1 is not judged for it.
Variant "_x2lev" (added 2026-12-10 after "_x2" and after the smoke of dp_data.py, before it was run).  The two runs
so far loosen the STEPS between fine eta rows together with the level (10 times for |eta| < 1.2, 25 times above),
because the form was copied from the scale.  The defect to repair is in the level only (the width of a constant),
and the loosened steps are what doubled the posterior error of the outermost bins.  This variant takes the levels
of "_x2" (4e-3 / 4e-2 per bin) and leaves the steps at their present widths: the smallest change that gives the
constant the width 1.99e-3.  DP_LEVEL_FACTOR=2 DP_STEPS=old DP_VARIANT=_x2lev.
usage: [DP_CPU=1] [DP_LEVEL_FACTOR=2 [DP_STEPS=old] DP_VARIANT=_x2|_x2lev] python -B dp_prior.py   -> dp_prior<VARIANT>.json
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
if os.environ.get("DP_CPU") == "1":                       # wiring checks on the CPU while the GPU is busy (the trick of qc_block.py)
    _dev = torch.device
    torch.device = lambda *a, **k: _dev("cpu") if (a and a[0] == "cuda") else _dev(*a, **k)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_scale_prior"))
sys.stdout.reconfigure(encoding="utf-8")
import sp_prior as SP  # noqa: E402

S2 = SP.S2
DEV, F64 = S2.DEV, S2.F64
NEg, NPg, NG, NU = S2.NEg, S2.NPg, S2.NG, S2.NU
DE = 0.1
ETA_ROW = np.asarray(S2.ETA_ROW, dtype=float)
SO_ROW = np.where(np.abs(ETA_ROW) < 1.2, 2e-3, 8e-3)       # nw_closed_form.priors: sO of each fine eta row
SIG_ROW = np.where(np.abs(ETA_ROW) < 1.2, 2e-3, 2e-2)      # the rule: the frozen prior of d of the two |eta| groups
LEVEL_FACTOR = float(os.environ.get("DP_LEVEL_FACTOR", "1"))   # variant (see the docstring): the level widths times this; the steps stay
VTAG = os.environ.get("DP_VARIANT", "")
STEPS_OLD = os.environ.get("DP_STEPS", "") == "old"            # variant "_x2lev": the steps between fine rows keep their present widths
BASE = SP.wide                                             # the prior of the main configuration (the scale's own prior included)
SP_INSTALL = SP.install                                    # the original, kept: dp_run.py replaces sp_prior.install by a wrapper around install() below
O = slice(NG, 2 * NG)


def old_widths(ell):
    """What the base matrix puts on the average of O over phi: sd of each coarse bin's level (8), sd of each step between fine rows (47)."""
    return SO_ROW.reshape(8, 6)[:, 0] / np.sqrt(12.0), 0.5 * (SO_ROW[1:] + SO_ROW[:-1]) * DE / (0.6 * ell) / np.sqrt(float(NPg))


def rule_widths(ell):
    stp = old_widths(ell)[1] if STEPS_OLD else 0.5 * (SIG_ROW[1:] + SIG_ROW[:-1]) * DE / (0.6 * ell)
    return LEVEL_FACTOR * SIG_ROW.reshape(8, 6)[:, 0], stp


def matrix(ell, lev, stp):
    """The base matrix with its two terms on the average of O over phi replaced by (lev, stp).  numpy (NU, NU)."""
    P = BASE(ell).cpu().numpy()
    V, U = SP.row_means()                                   # (48, NG), (8, NG): the same averages, applied to the O block
    D = V[1:] - V[:-1]
    l0, t0 = old_widths(ell)
    P[O, O] += (U.T * (1.0 / lev ** 2 - 1.0 / l0 ** 2)) @ U + (D.T * (1.0 / stp ** 2 - 1.0 / t0 ** 2)) @ D
    return P


def wide_d(ell):
    return torch.as_tensor(matrix(ell, *rule_widths(ell)), dtype=F64, device=DEV)


def install(on=True):
    """Point ns_step2 at the scale's wide prior (main configuration) or, with on, at the proposal for the phi-average of O as well."""
    SP_INSTALL("wide")
    if on:
        S2.prior = wide_d
    return "wide + phi-average of O" if on else "wide"


def common_width(P):
    """The prior width of a constant common to all of O: 1 / sqrt(1^T P 1)."""
    v = np.zeros(NU)
    v[O] = 1.0
    return float(1.0 / np.sqrt(v @ (P @ v)))


def profile_form(m, lev, stp):
    return float((m.reshape(8, 6).mean(axis=1) ** 2 / lev ** 2).sum() + (np.diff(m) ** 2 / stp ** 2).sum())


def main():
    ell = S2.ELL
    SP.install("wide")
    out = {"label": "probe; a proposal for the prior of the phi-average of O; not adopted", "ell": ell,
           "sigma_per_coarse_bin": [float(v) for v in SIG_ROW.reshape(8, 6)[:, 0]], "sO_per_coarse_bin": [float(v) for v in SO_ROW.reshape(8, 6)[:, 0]]}
    Pb = BASE(ell).cpu().numpy()
    l0, t0 = old_widths(ell)
    l1, t1 = rule_widths(ell)
    Pn = matrix(ell, l1, t1)
    K = out["known_answers"] = {}
    rng = np.random.default_rng(20261991)
    w1 = w2 = w3 = 0.0
    for _ in range(5):
        m = rng.normal(0.0, 1e-3, NEg)
        x = np.zeros(NU)
        x[O] = np.repeat(m, NPg)
        want0, want1 = profile_form(m, l0, t0), profile_form(m, l1, t1)
        w1 = max(w1, abs(float(x @ (Pb @ x)) - want0) / want0)
        w3 = max(w3, abs(float(x @ (Pn @ x)) - want1) / want1)
        e = rng.normal(0.0, 1e-3, (NEg, NPg))
        e -= e.mean(axis=1, keepdims=True)
        x = np.zeros(NU)
        x[O] = e.reshape(-1)
        a, b = float(x @ (Pb @ x)), float(x @ (Pn @ x))
        w2 = max(w2, abs(a - b) / a)
    K["KD1"] = {"largest_relative_difference": w1, "pass": bool(w1 < 1e-10)}
    K["KD2"] = {"largest_relative_difference": w2, "pass": bool(w2 < 1e-10)}
    K["KD3"] = {"largest_relative_difference": w3, "pass": bool(w3 < 1e-10)}
    same = np.array_equal(Pn[:NG], Pb[:NG]) and np.array_equal(Pn[2 * NG:], Pb[2 * NG:]) and np.array_equal(Pn[O, :NG], Pb[O, :NG]) and \
        np.array_equal(Pn[O, 2 * NG:], Pb[O, 2 * NG:])
    K["KD4"] = {"pass": bool(same)}
    Pt = torch.as_tensor(Pn, dtype=F64, device=DEV)
    try:
        torch.linalg.cholesky(Pt)
        K["KD5"] = {"pass": True}
    except Exception as e:                                          # noqa: BLE001
        K["KD5"] = {"pass": False, "error": str(e)[:200]}
    cw0, cw1 = common_width(Pb), common_width(Pn)
    K["KD6"] = {"base": cw0, "new": cw1, "pass": bool(abs(cw0 / 2.80e-4 - 1.0) < 0.01 and abs(cw1 / (LEVEL_FACTOR * 0.995e-3) - 1.0) < 0.01)}
    sd_old = SP.prior_sd(torch.as_tensor(Pb, dtype=F64, device=DEV))
    sd_new = SP.prior_sd(Pt)
    out["prior_sd"] = {n: {"base": float(a), "new": float(b)} for n, a, b in zip(SP.NAMES, sd_old, sd_new)}
    out["width_of_a_constant_common_to_all_of_O"] = {"base": cw0, "new": cw1}
    lo = np.abs(ETA_ROW.reshape(8, 6).mean(axis=1)) < 1.2
    T = out["predictions"] = {}
    v = sd_new[8:16]
    T["PD1"] = {"phi_average_of_O_per_bin": [float(u) for u in v], "hit": bool(np.all((v[lo] >= 1.4e-3) & (v[lo] <= 1.9e-3)) and np.all((v[~lo] >= 0.9e-2) & (v[~lo] <= 1.8e-2)))}
    others = np.r_[0:8, 16:32, 40:48]
    out["largest_relative_change_of_the_prior_sd_of_scale_K_L"] = float(np.max(np.abs(sd_new[others] / sd_old[others] - 1.0)))
    out["level_factor"] = LEVEL_FACTOR
    json.dump(out, open(os.path.join(HERE, "dp_prior%s.json" % VTAG), "w", encoding="utf-8"), indent=1)
    print("known answers: " + json.dumps(K))
    print("prior sd [1e-3]  phi-average of O per bin: base %s | new %s" % (" ".join("%.3f" % (1e3 * u) for u in sd_old[8:16]), " ".join("%.3f" % (1e3 * u) for u in sd_new[8:16])))
    print("                 common d (mean of the 8 bins): base %.4f | new %.4f ; a constant common to all of O: base %.4f | new %.4f" % (1e3 * sd_old[32], 1e3 * sd_new[32], 1e3 * cw0, 1e3 * cw1))
    print("                 differences of neighbouring bins: base %s | new %s" % (" ".join("%.3f" % (1e3 * u) for u in sd_old[33:40]), " ".join("%.3f" % (1e3 * u) for u in sd_new[33:40])))
    print("scale, K, L: largest relative change of the prior sd %.2e" % out["largest_relative_change_of_the_prior_sd_of_scale_K_L"])
    print("predictions: " + json.dumps(T))


if __name__ == "__main__":
    main()
