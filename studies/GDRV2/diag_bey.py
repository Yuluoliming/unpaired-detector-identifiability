# -*- coding: utf-8 -*-
"""Why is a covariance not finite at the first step of the BEY_a centre?"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import driver as D
import g3fit3 as G3
import g3fit as G

D.setup()
cfg = D.build("K")
models = D.refmodels()
which = cfg["which"]
used = cfg["used"]
t = np.zeros(12)
t[0] = 1e-2
t[6] = 1e-2
for res in which:
    s = D.sums_at(res, t, "1")
    s0 = s[:, 0]
    print(res, "bins with zero weight", int(np.count_nonzero(s0 <= 0)), "of", s0.size,
          "min", float(s0.min()), "used bins empty", int(np.count_nonzero(s0[used[res]] <= 0)))
    if np.count_nonzero(s0[used[res]] <= 0):
        print("   empty used bins", np.flatnonzero(used[res])[s0[used[res]] <= 0])
    # where do the masses go?
    st = G3.stats3(res, s)[0]
    print("   mean mass range", float(np.nanmin(st[:, 0])), float(np.nanmax(st[:, 0])))
# the same at theta = 0 for reference
for res in which:
    s = D.sums_at(res, np.zeros(12), "1")
    print(res, "at zero: min count", float(s[:, 0].min()))
# the centre iteration without the recompute
it = D.centre_iteration(G.flat({r: D.stats_at(r, np.zeros(12), "2") for r in which}, used),
                        D.stat_fn_of(cfg, which="2"), cfg["J"], cfg["C"], cfg["prior"], cfg["err"],
                        recompute=None)
print("no-recompute centre: fits", it["n_fits"], "converged", it["converged"], "max point",
      float(np.max(np.abs(it["theta"]))), "max prior-units", float(np.max(np.abs(it["theta"]) / D.PRIOR)))
print("theta", np.round(it["theta"], 5).tolist())
