# -*- coding: utf-8 -*-
"""Which J/psi cells ask for the extra wide component?  The window template scaled by 1.12 in one group of cells
at a time (experiments/bgscale.py scaled all eight: chi2 567.5 -> 537.7).  fitv2, start kbase2, fixed point.
Probe, sandbox.

Written before the run (2026-12-03):
  G0        all eight cells at 1.12: chi2 537.67 to 0.05 (bgscale.json).
  G1 (0.6)  the |eta| row 0 (cells 2, 3) alone gives more than half of the 29.9.
  G2 (0.5)  the pT-bin-3 cells (3, 8, 13, 18) give more than the pT-bin-2 cells (2, 7, 12, 17).
  G3 (0.5)  the four rows' separate gains add up to within 25 per cent of the gain of all eight.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-12-03_fit_v2"))
import fitv2 as F  # noqa: E402

kb = json.load(open(os.path.join(os.path.dirname(HERE), "2026-12-03_fit_v2", "kbase2.json"), encoding="utf-8"))
x0, th0, sg0, c0 = np.array(kb["par"]), np.array(kb["theta"]), np.array(kb["sigma"][:12]), kb["chi2"]
CELLS = list(F.KF.CELLS[F.RES[1]])
GROUPS = {"all eight": CELLS, "row 0 (|eta| < 0.6): 2, 3": [2, 3], "row 1 (0.6-1.2): 7, 8": [7, 8],
          "row 2 (1.2-1.8): 12, 13": [12, 13], "row 3 (1.8-2.4): 17, 18": [17, 18],
          "pT bin 2: 2, 7, 12, 17": [2, 7, 12, 17], "pT bin 3: 3, 8, 13, 18": [3, 8, 13, 18],
          "cell 3 only": [3]}
out = {}
for name, cells in GROUPS.items():
    ctx = F.new_context()
    keep = []
    for k, c in enumerate(CELLS):
        if c in cells:
            rec = ctx[F.RES[1]]["recs"][k]
            keep.append((rec, rec["sw"]))
            rec["sw"] = np.asarray(rec["sw"], float) * 1.12
    o, _ = F.fit(x0, ctx=ctx)
    for rec, sw in keep:
        rec["sw"] = sw
    mv = (o["theta"] - th0) / sg0
    out[name] = {"cells": cells, "chi2": o["chi2"], "gain": c0 - o["chi2"], "move": mv.tolist()}
    print("%-28s chi2 %8.3f  gain %+6.2f   kappa_g0 %+6.2f  kappa_g1 %+6.2f" % (name, o["chi2"], c0 - o["chi2"], mv[1], mv[7]),
          flush=True)
g = lambda n: out[n]["gain"]
rows = sum(g(n) for n in out if n.startswith("row"))
out["tests"] = {"G0": bool(abs(out["all eight"]["chi2"] - 537.671) < 0.05),
                "G1": bool(g("row 0 (|eta| < 0.6): 2, 3") > 0.5 * g("all eight")),
                "G2": bool(g("pT bin 3: 3, 8, 13, 18") > g("pT bin 2: 2, 7, 12, 17")),
                "G3": bool(abs(rows / g("all eight") - 1) < 0.25), "rows_sum": rows}
print(out["tests"])
json.dump(out, open(os.path.join(HERE, "bgscale_by_group.json"), "w", encoding="utf-8"), indent=1)
