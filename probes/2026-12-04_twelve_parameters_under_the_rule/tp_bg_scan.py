# -*- coding: utf-8 -*-
"""Scan of the J/psi window background on the baseline: how much background do the window rows ask for? (probe; CPU)

Label: probe; my check (Fable), no second implementation.  Sandbox numbers, not results.
As experiment X4 of 2026-12-03 (probes/2026-12-03_fit_v2/experiments/bgscale.py) did on kbase2: the window-bin
counts of the same-sign template of the eight J/psi cells are multiplied by s and the joint fit is run to the fixed
point of the freeze cycle, for a list of s.  A parabola is fitted to chi2(s) over all points.
Why: tp_check_bg_row.py (three points) gave a minimum at s = 1.017 +- 0.025 on Vf and 1.062 +- 0.024 on Vq; the
second is 2.6 widths from 1, so the three-point parabola is not enough to say where the minimum is.
Known answer KS0: s = 1 gives back the baseline (chi2 within 1e-2, the twelve within 1e-3 of an error).
Predictions, written before the run (2026-12-04):
  PS1 (0.7)  the minimum of the fitted parabola lies between 1.04 and 1.08, its depth between 5 and 8 units of chi2.
  PS2 (0.6)  at the scan point nearest the minimum kappa_g0 is lower than the baseline's by 4 to 6 of its errors.
  PS3 (0.6)  the parabola describes the points: the largest |chi2 - parabola| over the scan is below 1.0.
usage: [TP_BASE=kbase4.json] python -B tp_bg_scan.py -> tp_bg_scan_<fit>.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402

BASE = os.environ.get("TP_BASE", "kbase4.json")
SCAN = (1.00, 0.92, 0.96, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.16)
kb = F.configure_from(os.path.join(HERE, BASE))
TAG = kb.get("adopted_from") or os.path.splitext(BASE)[0].replace("kbase4_", "")
x0, th0, sg0 = np.array(kb["par"]), np.array(kb["theta"]), np.array(kb["sigma"][:12])
runs = []
for s in SCAN:
    ctx = F.new_context()
    keep = [(rec, rec["sw"]) for rec in ctx[F.RES[1]]["recs"]]
    for rec, sw in keep:
        rec["sw"] = np.asarray(sw, float) * s
    o, _ = F.fit(x0, ctx=ctx)
    for rec, sw in keep:
        rec["sw"] = sw
    mv = (np.array(o["theta"]) - th0) / sg0
    runs.append({"s": s, "chi2": float(o["chi2"]), "move": mv.tolist(), "theta": np.array(o["theta"]).tolist()})
    print("s %.2f  chi2 %8.3f (%+7.3f)  kappa_g0 %.5f  move: %s" % (s, o["chi2"], o["chi2"] - kb["chi2"], o["theta"][1], " ".join("%+.2f" % v for v in mv)), flush=True)
ss, cc = np.array([r["s"] for r in runs]), np.array([r["chi2"] for r in runs])
p2, p1, p0 = np.polyfit(ss - 1.0, cc, 2)
smin, width, depth = 1.0 - p1 / (2 * p2), (1.0 / p2) ** 0.5, -(p1 ** 2) / (4 * p2) + (p0 - kb["chi2"])
dev = cc - np.polyval([p2, p1, p0], ss - 1.0)
near = runs[int(np.argmin(np.abs(ss - smin)))]
out = {"label": "probe; scan of the J/psi window background on the baseline", "baseline": TAG, "runs": runs,
       "parabola": {"s_min": float(smin), "width": float(width), "depth_below_baseline": float(depth), "largest_deviation": float(np.max(np.abs(dev)))},
       "KS0": {"dchi2": float(runs[0]["chi2"] - kb["chi2"]), "largest_move": float(np.max(np.abs(runs[0]["move"]))),
               "pass": bool(abs(runs[0]["chi2"] - kb["chi2"]) < 1e-2 and np.max(np.abs(runs[0]["move"])) < 1e-3)},
       "PS1": {"hit": bool(1.04 <= smin <= 1.08 and 5 <= -depth <= 8), "s_min": float(smin), "depth": float(depth)},
       "PS2": {"hit": bool(-6 <= near["move"][1] <= -4), "s": near["s"], "kappa_g0_move": near["move"][1], "kappa_g0": near["theta"][1]},
       "PS3": {"hit": bool(np.max(np.abs(dev)) < 1.0), "largest_deviation": float(np.max(np.abs(dev)))}}
for k in ("parabola", "KS0", "PS1", "PS2", "PS3"):
    print(k, json.dumps(out[k]))
json.dump(out, open(os.path.join(HERE, "tp_bg_scan_%s.json" % TAG), "w", encoding="utf-8"), indent=1)
