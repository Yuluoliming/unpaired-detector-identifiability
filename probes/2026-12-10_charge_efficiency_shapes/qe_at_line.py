# -*- coding: utf-8 -*-
"""For each efficiency shape: the amplitude that fakes a common d of 1e-3 (the line for d), and how often the charge
rows' chi2 would then be above the alarm line.  PROBE; arithmetic on qe_alarm.json (same straight lines in the
amplitude as qe_alarm.py; non-central chi2); not a run.   usage: python -B qe_at_line.py -> qe_at_line.json"""
import json
import os
import sys

import numpy as np
from scipy import optimize, stats

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "qe_alarm.json"), encoding="utf-8"))
df, width, line = R["null"]["mean"], R["null"]["width_sqrt_2_mean"], R["null"]["alarm_line"]
D_LINE = 1e-3
out = {"label": "probe; arithmetic on qe_alarm.json; not a run", "line_for_d": D_LINE, "null_mean": df, "alarm_line": line, "shapes": {}}
for name, s in R["shapes"].items():
    a = np.array([m["amplitude"] for m in s["measured"]])
    chi = np.array([m["chi2_at_the_centre"] for m in s["measured"]])
    d = np.array([m["faked_common_d"] for m in s["measured"]])
    pc, pd = np.polyfit(a, chi / a ** 2, 1), np.polyfit(a, d / a, 1)
    q = float(optimize.brentq(lambda v: v * np.polyval(pd, v) - D_LINE, 1e-5, 1.0))
    nc = float(q * q * np.polyval(pc, q))
    out["shapes"][name] = {"amplitude_that_fakes_the_line": q, "outside_the_measured_amplitudes": bool(q > a[-1] or q < a[0]), "chi2_at_the_centre": nc,
                           "in_widths_of_the_null": nc / width, "probability_above_the_alarm_line": float(stats.ncx2.sf(line, df, nc))}
    print("%-7s amplitude that fakes d = 1e-3: %.4f%s ; chi2 at the centre %.1f (%.2f widths) ; above the alarm line with probability %.3f"
          % (name, q, " (outside the measured amplitudes)" if out["shapes"][name]["outside_the_measured_amplitudes"] else "", nc, nc / width,
             out["shapes"][name]["probability_above_the_alarm_line"]))
json.dump(out, open(os.path.join(HERE, "qe_at_line.json"), "w", encoding="utf-8"), indent=1)
