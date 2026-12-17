# -*- coding: utf-8 -*-
"""Why KU1 of tp_hold_starts.py failed: the second pass's control denominators come from the first pass's solution
(probe; CPU).

Label: probe; my check (Fable).  The fit is a two-pass estimator (kbase1.two_pass): pass 1 with the observed counts
in the control rows' denominators, pass 2 with the denominators frozen at the model of pass 1's solution.  With the
four free, pass 1's solution has its own c, s; with the four held it has not, so pass 2 gets other denominators.
Test: the four held at Vq's values, but pass 2 run with the denominators of the FREE problem's pass 1.

Known answer written before the run (2026-12-04):
  KT1  then the eight end within 1e-2 of an error of Vq (the restricted problem with the free problem's
       denominators has Vq's point as its minimum).
usage: python -B tp_hold_twopass.py -> tp_hold_twopass.json
"""
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402
FOUR, EIGHT = [2, 3, 8, 9], [0, 1, 4, 5, 6, 7, 10, 11]
kq = F.configure_from(os.path.join(HERE, "kbase4.json"))
thq, sgq = np.array(kq["theta"], float), np.array(kq["sigma"][:12], float)
SW = {"on": False}
mm = F.KF.model_moments
def held(theta, *a, **k):
    if not SW["on"]:
        return mm(theta, *a, **k)
    t = np.array(theta, float).copy(); t[FOUR] = thq[FOUR]
    return mm(t, *a, **k)
F.KF.model_moments = held
KB = F.KB
xq = np.array(kq["par"], float)
ctx = F.new_context()
F.freeze(ctx, xq)
ctx["sd"] = None
x1f = KB.gn(xq, ctx, tol=F.TOL if hasattr(F, "TOL") else F.F3.F.TOL)[0]
sdf = KB.sd_of(x1f, ctx)
ctx["sd"] = sdf
x2f = KB.gn(x1f, ctx, tol=F.F3.F.TOL)[0]
print("free problem:   pass 1 minus Vq, the twelve: " + " ".join("%+.2f" % v for v in (x1f[:12] - thq) / sgq))
print("                pass 2 minus Vq, the twelve: " + " ".join("%+.4f" % v for v in (x2f[:12] - thq) / sgq))
SW["on"] = True
ctx["sd"] = None
x1h = KB.gn(xq, ctx, tol=F.F3.F.TOL)[0]
sdh = KB.sd_of(x1h, ctx)
ctx["sd"] = sdh
x2h = KB.gn(x1h, ctx, tol=F.F3.F.TOL)[0]
ctx["sd"] = sdf
x2x = KB.gn(x1h, ctx, tol=F.F3.F.TOL)[0]
e = lambda x: ((x[:12] - thq) / sgq)[EIGHT]
print("held, own denominators:        pass 2 minus Vq, the eight: " + " ".join("%+.3f" % v for v in e(x2h)))
print("held, the free problem's ones: pass 2 minus Vq, the eight: " + " ".join("%+.4f" % v for v in e(x2x)))
out = {"names": list(F.NAMES), "free_pass1_minus_Vq": ((x1f[:12] - thq) / sgq).tolist(), "free_pass2_minus_Vq": ((x2f[:12] - thq) / sgq).tolist(),
       "held_own_denominators_minus_Vq": ((x2h[:12] - thq) / sgq).tolist(), "held_free_denominators_minus_Vq": ((x2x[:12] - thq) / sgq).tolist(),
       "KT1": {"largest_of_the_eight": float(np.max(np.abs(e(x2x)))), "pass": bool(np.max(np.abs(e(x2x))) < 1e-2)}}
print("KT1", json.dumps(out["KT1"]))
json.dump(out, open(os.path.join(HERE, "tp_hold_twopass.json"), "w", encoding="utf-8"), indent=1)
