# -*- coding: utf-8 -*-
"""The closure residual as a row: how far does the fit move when its model is made exact at its own point?
(probe; CPU)

Label: probe; my check (Fable), no second implementation.  Sandbox numbers, not results.
The closure of a fit (tp_build.py, TP_WHAT=closure) gives, per cell and per number (window share, mean, variance,
charge), the exact engine pass at the fit's theta minus the fit's own model there.  Here that difference is added
to the model as a constant (it does not depend on theta), times a switch s, and the fit is run again from the
baseline's parameters to the fixed point of the freeze cycle:

  s =  0   nothing added: must give back the baseline (known answer KR0)
  s = +1   the model is exact at the baseline's point and keeps the tables' slopes around it: the move of the
           twelve is the first-order estimate of "baseline minus the fit with the exact model"
  s = -1   mirrored, to see whether the residual is in the linear range

The row of the model-choice table is |move at s = +1| in the baseline's statistical errors.  It replaces, for a
baseline made with the quadratic form in c, s, the two rows "c, s held" and "c, s expansion point" of the linear
tables (tp_choice_rows.py).

Known answer and predictions, written before the run (2026-12-04):
  KR0  s = 0: every one of the twelve within 1e-3 of its error of the stored baseline, chi2 within 1e-2.
  PR1 (0.7)  s = +1: none of a, kappa, d, eps (the eight) moves by more than 0.3 of its error.
  PR2 (0.6)  s = +1: the largest move of the twelve is one of c, s, and is below 0.5.
  PR3 (0.7)  the moves at s = +1 and s = -1 are opposite: for every entry above 0.05 the sum of the two is below
             20 per cent of the larger.
usage: [TP_BASE=kbase4_Vq.json] [TP_CLOSURE=tp_closure_Vq.json] python -B tp_closure_row.py -> tp_closure_row.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402

BASE = os.environ.get("TP_BASE", "kbase4_Vq.json")
CLOS = os.environ.get("TP_CLOSURE", "tp_closure_Vq.json")
EIGHT = (0, 1, 4, 5, 6, 7, 10, 11)
FOUR = (2, 3, 8, 9)

kb = F.configure_from(os.path.join(HERE, BASE))
cl = json.load(open(os.path.join(HERE, CLOS), encoding="utf-8"))
x0, th0, sg0 = np.array(kb["par"], float), np.array(kb["theta"], float), np.array(kb["sigma"][:12], float)
assert np.allclose(np.array(cl["theta_new"], float), th0, rtol=0, atol=1e-12), "the closure belongs to another point"
SW = {"s": 0.0}
RESID = {res: {int(c): {q: float(row[q]["exact_minus_linear"]) for q in ("fw", "mean", "var", "charge")} for c, row in cl["cells"][key].items()}
         for res, key in ((F.RES[0], "Z"), (F.RES[1], "J"))}
inner = F.KF.model_moments


def shifted(theta, res, base, der, S):
    fw, mean, var, chg, m = inner(theta, res, base, der, S)
    s = SW["s"]
    if s != 0.0:
        for c in F.KF.CELLS[res]:
            r = RESID[res][c]
            fw[c] = fw[c] + s * r["fw"]
            mean[c] = mean[c] + s * r["mean"]
            var[c] = var[c] + s * r["var"]
            chg[c] = chg[c] + s * r["charge"]
    return fw, mean, var, chg, m


F.KF.model_moments = shifted
runs = {}
for s in (0.0, 1.0, -1.0):
    SW["s"] = s
    o, _ = F.fit(x0, ctx=F.new_context())
    mv = (np.array(o["theta"], float) - th0) / sg0
    runs["%+d" % s] = {"s": s, "chi2": float(o["chi2"]), "move": mv.tolist(), "theta": np.array(o["theta"], float).tolist()}
    print("s %+d  chi2 %9.4f (%+.4f)  move in baseline errors: %s" % (s, o["chi2"], o["chi2"] - kb["chi2"], " ".join("%+.3f" % v for v in mv)), flush=True)
m0, mp, mm = (np.array(runs[k]["move"]) for k in ("+0", "+1", "-1"))
kr0 = {"largest_move": float(np.max(np.abs(m0))), "dchi2": float(runs["+0"]["chi2"] - kb["chi2"]),
       "pass": bool(np.max(np.abs(m0)) < 1e-3 and abs(runs["+0"]["chi2"] - kb["chi2"]) < 1e-2)}
big = np.abs(mp) > 0.05
asym = np.abs(mp + mm) / np.maximum(np.abs(mp), np.abs(mm))
k = int(np.argmax(np.abs(mp)))
out = {"label": "probe; the closure residual as a row of the model-choice table", "baseline": BASE, "closure": CLOS, "names": list(F.NAMES),
       "sigma": sg0.tolist(), "runs": runs, "row_abs_move": np.abs(mp).tolist(), "KR0": kr0,
       "PR1": {"largest_of_the_eight": float(np.max(np.abs(mp[list(EIGHT)]))), "of": F.NAMES[EIGHT[int(np.argmax(np.abs(mp[list(EIGHT)])))]],
               "hit": bool(np.max(np.abs(mp[list(EIGHT)])) <= 0.3)},
       "PR2": {"largest": float(abs(mp[k])), "of": F.NAMES[k], "hit": bool(k in FOUR and abs(mp[k]) < 0.5)},
       "PR3": {"entries_above_0.05": [F.NAMES[i] for i in np.where(big)[0]], "largest_asymmetry": float(np.max(asym[big])) if big.any() else None,
               "hit": bool((not big.any()) or np.max(asym[big]) < 0.2)}}
for key in ("KR0", "PR1", "PR2", "PR3"):
    print(key, json.dumps(out[key]))
json.dump(out, open(os.path.join(HERE, "tp_closure_row.json"), "w", encoding="utf-8"), indent=1)
