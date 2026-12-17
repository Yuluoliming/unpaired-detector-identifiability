# -*- coding: utf-8 -*-
"""Is the zero-injection offset the observed-count denominators?

The two-pass scheme freezes the control-region sd at the pass-1 solution, which itself
came from the observed counts.  Here the sd is frozen at the *truth* (the model prediction),
so the fit and the pseudo-data share one Poisson variance.  If the offset goes away, the
offset is the two-pass denominator, not the likelihood.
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

N = 50
base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
x_truth = np.array(base["par"], float)
ctx = KI.make_ctx()
sd_truth = KB.sd_of(x_truth, ctx)

pulls = []
for i in range(N):
    rng = np.random.default_rng(881000 + i)
    for res in KI.RES:
        b = ctx[res]
        pt = KB.block_par(x_truth, res)
        b["data"] = KF.toy_gauss(b["recs"], res, b["base"], b["der"], b["S"], rng, pt)
        b["N_m0"] = {c: float(pt[12 + 4 * k]) for k, c in enumerate(KF.CELLS[res])}
    ctx["sd"] = sd_truth
    KB.refreeze(x_truth, ctx)
    x1, h1, it1, mv1, c1 = KB.gn(x_truth, ctx, iters=60, tol=1e-3)
    st = KB.stats(x1, ctx, True)
    pulls.append((x1[:12] - x_truth[:12]) / np.array(st["sigma"][:12]))
p = np.array(pulls)
out = {"n": N, "mean": p.mean(axis=0).tolist(), "width": p.std(axis=0, ddof=1).tolist(),
       "sd_at_truth_MeV": {r: (np.asarray(sd_truth[r]) * 1e3).tolist() for r in KI.RES}}
json.dump(out, open(os.path.join(HERE, "ksd.json"), "w", encoding="utf-8"), indent=1)
print("mean  " + " ".join("%+.2f" % v for v in out["mean"]), flush=True)
print("width " + " ".join("%.2f" % v for v in out["width"]), flush=True)
