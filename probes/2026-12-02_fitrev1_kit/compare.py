# -*- coding: utf-8 -*-
"""Compare an answers.npz produced from FITREV1_payload/SPEC.md with reference.npz.

usage: python -B compare.py <answers.npz> [<out json>]

Every judged class of array has two measured lines (Ziqing, 2026-12-02 for the solutions; 2026-12-03 "the lines
of each class follow the proposed tiers"):

  lower   the largest difference from the reference among three correct implementations (literal.py, FITREV1
          by DeepSeek, FITREV2 by Sonnet), rounded up to two digits;
  upper   the difference made by the planted error (window variance with n for n - 1), rounded down.

At or under the lower line: agree.  At or over the upper line: disagree.  Between: grey.

  class                      unit                       lower     upper     measured (correct / planted)
  r_x0                       rel or abs                 2.3e-11   2.3e-3    2.282e-11 / 2.332e-3
  r_xt                       rel or abs                 8.6e-12   4.1e-4    8.548e-12 / 4.140e-4
  J_x0 x step                the residual's own unit    5.9e-11   2.2e-7    5.889e-11 / 2.262e-7
  x1, x2                     reference sigma            2.5e-5    1.8e-3    2.448e-5  / 1.816e-3
  r2                         abs                        4.1e-6    1.1e-3    4.071e-6  / 1.144e-3

The Jacobian is judged as |dJ_ij| * h_j: J_ij = (r_i(x + h_j) - r_i(x - h_j)) / (2 h_j), so a rounding difference
eps in r gives |dJ_ij| * h_j <= eps whatever the step.  In units of each column's largest element (the earlier
line, still printed) a small step magnifies the same rounding: correct and planted are 9.7 apart there, 3.8e3 here.

Reported, not judged: chi2, sigma, cov_theta, sd.  On these, stopping early (not an error) and the planted error
are 0.84 to 1.8 apart (lines_by_class.json), so no line separates them.  iters is reported as before.

How grey is read:
  * a fixed-point array (r_x0, r_xt, J_x0 x step) in grey: deterministic arithmetic differs by more than it did
    among three correct implementations.  Verdict "look": the row and the cause must be found by hand.
  * an iterated array (x1, x2, r2) in grey with every fixed-point array in "agree": the two implementations
    compute the same likelihood and the same derivative, so the difference can only come from the solver.
    Verdict "agree, with solver-level differences to report".

What the lines rest on: three implementations and one planted error.  Seven other planted errors were classified
against them (planted_errors.json): see NOTE.md.  A branch the data never exercises is invisible to any comparison.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")

LINES = {"r_x0": (2.3e-11, 2.3e-3), "r_xt": (8.6e-12, 4.1e-4), "J_step": (5.9e-11, 2.2e-7),
         "x": (2.5e-5, 1.8e-3), "r2": (4.1e-6, 1.1e-3)}
FIXED = ("r_x0", "r_xt", "J_step")
ITERATED = ("x", "r2")


def tier(cls, m):
    lo, hi = LINES[cls]
    return "agree" if m <= lo else ("disagree" if m >= hi else "grey")


def steps_at_x0():
    """The central-difference steps of SPEC section 6 at the start point (the columns of J_x0)."""
    sys.path.insert(0, HERE)
    import literal
    K = literal.Kit(os.path.join(ROOT, "task_book", "FITREV1_payload"))
    return literal.steps(K.a["x0"], K)


def verdict_of(tiers, problems):
    """tiers: {array name: (class, tier)}.  problems: missing arrays, wrong shapes, non-finite values."""
    if problems or any(t == "disagree" for _, t in tiers.values()):
        return "disagree"
    if any(c in FIXED and t == "grey" for c, t in tiers.values()):
        return "look: a fixed-point array differs by more than three correct implementations did"
    if any(c in ITERATED and t == "grey" for c, t in tiers.values()):
        return "agree, with solver-level differences to report"
    return "agree"


def main():
    ans = np.load(sys.argv[1])
    ref = np.load(os.path.join(HERE, "reference.npz"))
    keys_ref = [k for k in ref.files]
    rep = {"answers": os.path.abspath(sys.argv[1]), "missing": sorted(set(keys_ref) - set(ans.files)),
           "extra": sorted(set(ans.files) - set(keys_ref)), "arrays": {}, "problems": [],
           "lines": {k: list(v) for k, v in LINES.items()}}
    tiers = {}

    def judged(name, cls, m, unit):
        t = tier(cls, m)
        tiers[name] = (cls, t)
        rep["arrays"][name] = {"largest": m, "unit": unit, "class": cls, "lower": LINES[cls][0],
                               "upper": LINES[cls][1], "tier": t}

    def reported(name, m, unit):
        rep["arrays"][name] = {"largest": m, "unit": unit, "tier": "reported"}

    for k in keys_ref:
        if k not in ans.files:
            rep["problems"].append("missing " + k)
            continue
        a, b = np.asarray(ans[k], float), np.asarray(ref[k], float)
        if a.shape != b.shape:
            rep["arrays"][k] = {"shape": [list(a.shape), list(b.shape)]}
            rep["problems"].append("shape " + k)
            continue
        if not np.all(np.isfinite(a)):
            rep["problems"].append("not finite " + k)
        d = np.abs(a - b)
        if k in ("r_x0", "r_xt"):
            judged(k, k, float(np.max(d / np.maximum(np.abs(b), 1.0))), "rel or abs")
        elif k == "J_x0":
            reported(k, float(np.max(d / np.max(np.abs(b), axis=0))), "of column max")
            judged("J_x0_step", "J_step", float(np.max(d * steps_at_x0()[None, :])), "residual units")
        elif k.endswith(("_x1", "_x2")):
            judged(k, "x", float(np.max(d / ref[k.rsplit("_", 1)[0] + "_sigma"])), "sigma")
        elif k.endswith("_r2"):
            judged(k, "r2", float(d.max()), "abs")
        elif k.endswith(("_sd", "_sigma")):
            reported(k, float(np.max(d / np.abs(b))), "rel")
        elif k.endswith("_cov_theta"):
            s = np.sqrt(np.diag(b))
            reported(k, float(np.max(d / np.outer(s, s))), "of sigma_i sigma_j")
        else:  # chi2, iters
            reported(k, float(d.max()), "abs")
    rep["compared"] = len(rep["arrays"])
    rep["by_class"] = {c: {"largest": max([rep["arrays"][n]["largest"] for n, (cc, _) in tiers.items() if cc == c],
                                          default=None),
                           "tiers": sorted({t for _, (cc, t) in tiers.items() if cc == c})} for c in LINES}
    rep["verdict"] = verdict_of(tiers, rep["problems"])
    for k, v in rep["arrays"].items():
        if "largest" not in v:
            print("%-22s SHAPE %s" % (k, v["shape"]))
        elif v["tier"] == "reported":
            print("%-22s largest %.2e  reported  %s" % (k, v["largest"], v["unit"]))
        else:
            print("%-22s largest %.2e  %-8s lines %.1e / %.1e  %s" % (
                k, v["largest"], v["tier"].upper() if v["tier"] == "disagree" else v["tier"], v["lower"],
                v["upper"], v["unit"]))
    print("compared %d  problems %s  extra %s" % (rep["compared"], rep["problems"], rep["extra"]))
    print("by class: " + "; ".join("%s %.2e %s" % (c, v["largest"], "/".join(v["tiers"]))
                                   for c, v in rep["by_class"].items() if v["largest"] is not None))
    print("VERDICT: %s" % rep["verdict"])
    if len(sys.argv) > 2:
        json.dump(rep, open(sys.argv[2], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
