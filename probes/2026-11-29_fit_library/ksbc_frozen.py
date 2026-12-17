# -*- coding: utf-8 -*-
"""SBC diagnostic: keep the window whitening frozen at the truth while the fit moves (quasi-likelihood test)."""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import kpois as KP
import kfit as KF
import kbase as KB

base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
x0 = np.array(base["par"], float); x0[:12] = 0.0
for r in KP.RES: KF.MEAN_FLOOR[r] = KP.FLOOR[r]
class A: pass
ar = A(); ar.world = "ney"; ar.toy = "gauss"; ar.floor = "on"; ar.oracle_sd = True
ar.iters = 40; ar.tol = 1e-2
ctx = KP.make_ctx()
KB.refreeze(x0, ctx)
held = {r: [np.array(L, float) for L in ctx[r]["C4"]] for r in KP.RES}
def frozen_refreeze(x, ctx):
    for r in KP.RES:
        ctx[r]["C4"] = [np.array(L, float) for L in held[r]]
KB.refreeze = frozen_refreeze
rng = np.random.default_rng(993300)
P = []
for i in range(200):
    th = rng.normal(scale=np.array(KF.PRIOR, float))
    r = KP.pull_one(x0, th, rng, ctx, ar)
    P.append(r["pull"])
P = np.array(P)
p = P.mean(axis=0); R = np.corrcoef(P, rowvar=False)
print("frozen-C4 SBC oracle 200 toys")
print("mean  " + " ".join("%+.2f" % v for v in p))
print("width " + " ".join("%.2f" % v for v in P.std(axis=0, ddof=1)))
print("e(R) %.2f   e(I) %.2f" % (float(P.shape[0] * p @ np.linalg.solve(R, p)), float(P.shape[0] * p @ p)))
json.dump({"world": "sbc_frozen_whitening", "toys": 200, "seed": 993300, "names": list(KF.NAMES),
           "mean": p.tolist(), "width": P.std(axis=0, ddof=1).tolist(), "pulls": P.tolist()},
          open(os.path.join(HERE, "ksbc_frozen200.json"), "w", encoding="utf-8"), indent=1)