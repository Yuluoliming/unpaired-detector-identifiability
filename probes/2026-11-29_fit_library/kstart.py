# -*- coding: utf-8 -*-
"""Why the zero-injection pulls have a mean of up to half a sigma: start point or metric?

Three fits per toy on the same pseudo-data:
  A  start theta = 0, whiteners frozen at theta = 0   (what kinject.pull_one does, frozen 6.5)
  B  start theta = truth, whiteners frozen at truth
  C  start theta = 0, whiteners frozen at truth        (separates the metric from the path)
"""
import json
import os
import sys

os.environ.setdefault("KF_J_MODEL", "ktheta_v5_J_jpg2full_full.json")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402

import kfit as KF  # noqa: E402
import kbase as KB  # noqa: E402
import kinject as KI  # noqa: E402

N = 20
names = list(KF.NAMES)
base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
x_truth = np.array(base["par"], float)
ctx = KI.make_ctx()


def draw(rng):
    for res in KI.RES:
        b = ctx[res]
        pt = KB.block_par(x_truth, res)
        b["data"] = KF.toy_gauss(b["recs"], res, b["base"], b["der"], b["S"], rng, pt)
        b["N_m0"] = {c: float(pt[12 + 4 * k]) for k, c in enumerate(KF.CELLS[res])}


def fit(x0, freeze_at=None):
    ctx["sd"] = None
    KB.refreeze(x0 if freeze_at is None else freeze_at, ctx)
    x1, h1, it1, mv1, c1 = KB.gn(x0, ctx, iters=40, tol=1e-2)
    ctx["sd"] = KB.sd_of(x1, ctx)
    x2, h2, it2, mv2, c2 = KB.gn(x1, ctx, iters=40, tol=1e-2)
    st = KB.stats(x2, ctx, True)
    return x2[:12], np.array(st["sigma"][:12])


outs = {"A": [], "B": [], "C": []}
for i in range(N):
    draw(np.random.default_rng(20261210 + i))
    for tag in ("A", "B", "C"):
        start = x_truth.copy()
        if tag in ("A", "C"):
            start[:12] = 0.0
        freeze_at = x_truth.copy() if tag == "C" else None
        th, sg = fit(start, freeze_at)
        outs[tag].append((th - x_truth[:12]) / np.maximum(sg, 1e-300))

res = {}
for tag in ("A", "B", "C"):
    p = np.array(outs[tag])
    res[tag] = {"mean": p.mean(axis=0).tolist(), "width": p.std(axis=0, ddof=1).tolist()}
    print("%s  mean " % tag + " ".join("%+.2f" % v for v in p.mean(axis=0)), flush=True)
    print("   width " + " ".join("%.2f" % v for v in p.std(axis=0, ddof=1)), flush=True)
json.dump({"n": N, "runs": res}, open(os.path.join(HERE, "kstart.json"), "w", encoding="utf-8"), indent=1)
print("wrote kstart.json", flush=True)
