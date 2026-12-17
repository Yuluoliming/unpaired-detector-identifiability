# -*- coding: utf-8 -*-
"""Diagnostic: at Vq's point, the same frozen context, compare residuals, Jacobian and gradient of the free problem
and of the problem with the model's four held at Vq's values (probe; CPU)."""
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
x1f = KB.gn(xq, ctx, tol=F.F3.F.TOL)[0]
ctx["sd"] = KB.sd_of(x1f, ctx)
rf, Jf = F.residuals(xq, ctx), F.jacobian(xq, ctx)
SW["on"] = True
rh, Jh = F.residuals(xq, ctx), F.jacobian(xq, ctx)
print("rows %d, parameters %d" % Jf.shape)
print("largest |r_free - r_held| %.3e" % np.max(np.abs(rf - rh)))
nrm = np.linalg.norm(Jf, axis=0)
dcol = np.linalg.norm(Jf - Jh, axis=0) / np.where(nrm > 0, nrm, 1.0)
print("relative difference of the Jacobian's columns, the twelve: " + " ".join("%.1e" % v for v in dcol[:12]))
print("  largest over the nuisance columns: %.2e (column %d)" % (dcol[12:].max(), 12 + int(np.argmax(dcol[12:]))))
gf, gh = Jf.T @ rf, Jh.T @ rh
sc = np.sqrt(np.diag(Jf.T @ Jf))
print("gradient / column norm, free, the twelve: " + " ".join("%+.1e" % v for v in (gf / sc)[:12]))
print("gradient / column norm, held, the twelve: " + " ".join("%+.1e" % v for v in (gh / np.sqrt(np.diag(Jh.T @ Jh)))[:12]))
print("  largest over the nuisance columns: free %.2e, held %.2e" % (np.max(np.abs((gf / sc)[12:])), np.max(np.abs((gh / np.sqrt(np.diag(Jh.T @ Jh)))[12:]))))
df = np.linalg.lstsq(Jf, -rf, rcond=None)[0]
dh = np.linalg.lstsq(Jh, -rh, rcond=None)[0]
print("one least-squares step in Vq's errors, free, the twelve: " + " ".join("%+.3f" % v for v in df[:12] / sgq))
print("one least-squares step in Vq's errors, held, the twelve: " + " ".join("%+.3f" % v for v in dh[:12] / sgq))
