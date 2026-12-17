# -*- coding: utf-8 -*-
"""SBC variant: draw the truth from the prior (arXiv:1804.06788) instead of using one fixed point."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import kpois as KP
import kfit as KF

ap = argparse.ArgumentParser()
ap.add_argument("--toys", type=int, default=40)
ap.add_argument("--seed", type=int, default=993100)
ap.add_argument("--floor", default="on")
ap.add_argument("--oracle-sd", action="store_true")
ap.add_argument("--out", default="")
a = ap.parse_args()
base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
x0 = np.array(base["par"], float); x0[:12] = 0.0
for r in KP.RES: KF.MEAN_FLOOR[r] = KP.FLOOR[r]
class A: pass
ar = A(); ar.world = "ney"; ar.toy = "gauss"; ar.floor = a.floor; ar.oracle_sd = a.oracle_sd
ar.iters = 40; ar.tol = 1e-2
rng = np.random.default_rng(a.seed)
ctx = KP.make_ctx()
P = []
for i in range(a.toys):
    th = rng.normal(scale=np.array(KF.PRIOR, float))
    r = KP.pull_one(x0, th, rng, ctx, ar)
    P.append(r["pull"])
P = np.array(P)
tag = "sbc_gauss_%s%s" % (a.floor, "_oracle" if a.oracle_sd else "")
print("world %s toys %d" % (tag, a.toys))
print("mean  " + " ".join("%+.2f" % v for v in P.mean(axis=0)))
print("width " + " ".join("%.2f" % v for v in P.std(axis=0, ddof=1)))
out = {"world": tag, "toys": a.toys, "seed": a.seed, "names": list(KF.NAMES),
       "mean": P.mean(axis=0).tolist(), "width": P.std(axis=0, ddof=1).tolist(), "pulls": P.tolist()}
if a.out:
    json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"), indent=1)