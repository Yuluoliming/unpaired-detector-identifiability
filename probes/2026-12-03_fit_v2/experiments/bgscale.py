# -*- coding: utf-8 -*-
"""X4: the J/psi window background scaled by s relative to what the control bins give (probe, sandbox).

The systematic row "background method, 8 per cent" (subagent, redone by me: kappa_g0 -6.74 / +6.68 for s = 1.08 /
0.92) is not symmetric in chi2: 540.2 at s = 1.08 and 628.8 at s = 0.92 against 567.5.  The data prefer more
background in the window than the same-sign template times (k0 + k1 x) fitted on the control bins.  Scan s.
Implementation: the window-bin template counts sw of the eight J/psi cells are multiplied by s (the control bins
are untouched); fitv2, start kbase2.json, fixed point of the freeze cycle.

Written before the scan beyond 1.08 (2026-12-03):
  B1 (0.6)  the minimum is between s = 1.10 and 1.25 and lowers chi2 by 30 to 50.
  B2 (0.6)  at the minimum the eight J/psi variance rows' sum of squares is below 12 (29.7 at s = 1).
  B3 (0.5)  at the minimum kappa_g0 is more than 8 baseline errors below the baseline.
usage: python -B bgscale.py -> bgscale.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fitv2 as F  # noqa: E402

kb = json.load(open(os.path.join(os.path.dirname(HERE), "kbase2.json"), encoding="utf-8"))
x0, th0, sg0 = np.array(kb["par"]), np.array(kb["theta"]), np.array(kb["sigma"][:12])
S = [0.92, 1.00, 1.04, 1.08, 1.12, 1.16, 1.20, 1.26]
runs = []
for s in S:
    ctx = F.new_context()
    keep = [(rec, rec["sw"]) for rec in ctx[F.RES[1]]["recs"]]
    for rec, sw in keep:
        rec["sw"] = np.asarray(sw, float) * s
    o, _ = F.fit(x0, ctx=ctx)
    for rec, sw in keep:
        rec["sw"] = sw
    mv = (o["theta"] - th0) / sg0
    rows = {k: o["r"][o["rows"][k]].tolist() for k in ("J mean", "J variance", "J charge")}
    runs.append({"s": s, "chi2": o["chi2"], "cycles": o["freeze_cycles"], "move": mv.tolist(),
                 "theta": o["theta"].tolist(), "sigma": o["sigma"][:12].tolist(), "rows": rows,
                 "blocks": {k: v[0] for k, v in o["blocks"].items()}})
    print("s %.2f chi2 %8.3f  kappa_g0 %+6.2f kappa_g1 %+6.2f  var rows ss %5.1f [%s]  mean ss %5.1f  Jctrl %.1f"
          % (s, o["chi2"], mv[1], mv[7], float(np.dot(rows["J variance"], rows["J variance"])),
             " ".join("%+.1f" % v for v in rows["J variance"]), float(np.dot(rows["J mean"], rows["J mean"])),
             o["blocks"]["J control"][0]), flush=True)
c = np.polyfit(S, [r["chi2"] for r in runs], 2)
smin = -c[1] / (2 * c[0])
best = min(runs, key=lambda r: r["chi2"])
out = {"runs": runs, "parabola_min": [float(smin), float(np.polyval(c, smin)), float(1 / np.sqrt(c[0]))],
       "best_scanned": best["s"], "baseline_chi2": kb["chi2"]}
vs = float(np.dot(best["rows"]["J variance"], best["rows"]["J variance"]))
out["tests"] = {"B1": bool(1.10 <= smin <= 1.25 and 30 <= kb["chi2"] - np.polyval(c, smin) <= 50),
                "B2": bool(vs < 12), "B3": bool(best["move"][1] < -8)}
print("parabola: minimum at s = %.3f +- %.3f, chi2 %.2f (lower by %.1f); best scanned s = %.2f" % (
    smin, out["parabola_min"][2], out["parabola_min"][1], kb["chi2"] - out["parabola_min"][1], best["s"]))
print(out["tests"])
json.dump(out, open(os.path.join(HERE, "bgscale.json"), "w", encoding="utf-8"), indent=1)
