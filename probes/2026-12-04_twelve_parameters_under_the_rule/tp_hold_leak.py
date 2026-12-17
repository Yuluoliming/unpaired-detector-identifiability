# -*- coding: utf-8 -*-
"""Which rows still see the fit's own c, s when the model's four are held? (probe; CPU; diagnostic of KU1's failure)

Label: probe; my check (Fable).  The model's four are held at Vq's values through a wrapper of KF.model_moments.
Two parameter vectors that differ only in the fit's c, s (Vq's values against zero) are compared:
  A  residuals at both, the whitening frozen at the first: rows that differ, by block (the four prior rows must)
  B  the whitening frozen at each, residuals at the first: rows that differ, by block (none should)
usage: python -B tp_hold_leak.py -> tp_hold_leak.json
"""
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402
FOUR = [2, 3, 8, 9]
kq = F.configure_from(os.path.join(HERE, "kbase4.json"))
thq = np.array(kq["theta"], float)
mm = F.KF.model_moments
def held(theta, *a, **k):
    t = np.array(theta, float).copy(); t[FOUR] = thq[FOUR]
    return mm(t, *a, **k)
F.KF.model_moments = held
xa = np.array(kq["par"], float)
xb = xa.copy(); xb[FOUR] = 0.0
ctx = F.new_context()
F.freeze(ctx, xa)
ra, rb = F.residuals(xa, ctx), F.residuals(xb, ctx)
b, n = F.blocks(ctx)
out = {"A": {}, "B": {}}
print("A  whitening frozen at the first vector; residuals at the two vectors")
for k, v in b.items():
    d = np.abs(ra[v] - rb[v])
    out["A"][k] = [float(d.max()), int((d > 1e-9).sum()), len(v)]
    print("   %-22s rows %4d  differing %4d  largest difference %.3e" % (k, len(v), (d > 1e-9).sum(), d.max()))
F.freeze(ctx, xb)
rc = F.residuals(xa, ctx)
print("B  whitening frozen at each vector; residuals at the first")
for k, v in b.items():
    d = np.abs(ra[v] - rc[v])
    out["B"][k] = [float(d.max()), int((d > 1e-9).sum()), len(v)]
    print("   %-22s rows %4d  differing %4d  largest difference %.3e" % (k, len(v), (d > 1e-9).sum(), d.max()))
json.dump(out, open(os.path.join(HERE, "tp_hold_leak.json"), "w", encoding="utf-8"), indent=1)
