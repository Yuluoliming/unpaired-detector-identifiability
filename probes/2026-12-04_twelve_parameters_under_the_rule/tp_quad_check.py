# -*- coding: utf-8 -*-
"""KQ3 judged on the form that is used: first-order term of (c_g0, s_g0, c_g1, s_g1) from the stencil, plus
1/2 v^T H v (probe; CPU; reads tp_quad<suffix>.json and the data errors; no pass is run).

Label: probe; my check (Fable).  Line as written in tp_build.py before the pass: 0.1 data errors in every mean
and variance entry of both resonances at the three off-stencil points (the c, s of Vf, Vg3, Vg4).
Also reported, not judged: the same for the charge entries; the size of (g_stencil - d_table) h per entry, i.e.
what the tables' small-step derivative of the four would have cost at a distance h = 5e-3.
usage: env TP_QFILE=tp_quad_cs0.json python -B tp_quad_check.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
QF = os.environ.get("TP_QFILE", "tp_quad_cs0.json")
Q = json.load(open(os.path.join(HERE, QF), encoding="utf-8"))
DW = json.load(open(os.path.join(HERE, "kbase4_Vf.json"), encoding="utf-8"))["data_window"]
h = Q["h"]
out = {"label": "probe; KQ3 on the form with the stencil's first-order term", "file": QF, "line": 0.1, "points": {}, "first_order": {}}
worst = {n: (0.0, None) for n in Q["check_points"]}
worst_q = {n: (0.0, None) for n in Q["check_points"]}
fo = (0.0, None)
for key in ("J", "Z"):
    for c, row in Q[key].items():
        if c not in DW[key]:
            continue
        for q in ("mean", "var", "charge"):
            r = row[q]
            sd = DW[key][c]["sd_" + q]
            dg = np.array(r["g_stencil"]) - np.array(r["d_table"])
            H = np.array(r["H"])
            for i in range(4):
                val = abs(dg[i]) * h / sd
                if q != "charge" and val > fo[0]:
                    fo = (val, (key, c, q, i))
            for n, v in Q["check_points"].items():
                v = np.array(v)
                dev = r["check_in_data_errors"][n]["exact_minus_linear"] - (float(dg @ v) + 0.5 * float(v @ H @ v)) / sd
                out["points"].setdefault(n, {}).setdefault(key, {}).setdefault(c, {})[q] = dev
                tgt = worst_q if q == "charge" else worst
                if abs(dev) > tgt[n][0]:
                    tgt[n] = (abs(dev), (key, c, q))
big = max(v[0] for v in worst.values())
out["KQ3"] = {"largest_in_data_errors": big, "per_point": {n: {"largest": v[0], "where": v[1]} for n, v in worst.items()}, "pass": bool(big < 0.1)}
out["charge_reported"] = {n: {"largest": v[0], "where": v[1]} for n, v in worst_q.items()}
out["first_order"] = {"largest_(g_stencil-d_table)h_in_data_errors": fo[0], "where": fo[1]}
for n in Q["check_points"]:
    print("point %-4s v = %s" % (n, " ".join("%+.2e" % u for u in Q["check_points"][n])))
    for key in ("J", "Z"):
        cells = list(out["points"][n][key].keys())
        print("   %s mean " % key + " ".join("%+.3f" % out["points"][n][key][c]["mean"] for c in cells))
        print("   %s var  " % key + " ".join("%+.3f" % out["points"][n][key][c]["var"] for c in cells))
print("KQ3 (form used):", json.dumps(out["KQ3"]))
print("charge entries (reported):", json.dumps(out["charge_reported"]))
print("first-order: largest (g_stencil - d_table) h =", "%.2f data errors at %s" % fo)
json.dump(out, open(os.path.join(HERE, QF.replace(".json", "_check.json")), "w", encoding="utf-8"), indent=1, default=str)
