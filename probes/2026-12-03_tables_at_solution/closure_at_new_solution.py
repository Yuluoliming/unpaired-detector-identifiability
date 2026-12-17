# -*- coding: utf-8 -*-
"""Closure of the tables (expanded at theta_ref) at theta_new: exact kernel pass minus base + d x (theta_new - theta_ref),
J/psi and Z, in absolute units and in data errors; Z also with c and s of theta_new put back to theta_ref in both.
Measurement, no known answer.  Predictions (written first): all J/psi entries < 0.5 data errors (0.5); all Z entries
< 0.5 (0.4); a Z entry above 1 is a variance row and vanishes with c, s put back (0.6).  Probe level."""
import json, os, sys, time
import numpy as np
os.environ["JTC_MODE"] = "real"; os.environ["ZT_MODE"] = "real"
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import jtc_build_ref as JB
import zt_build_ref as ZB
t0 = time.time()
TN = np.array([9.078869e-04, 1.346029e-01, -3.689480e-03, 6.503221e-04, 1.167195e-04, -1.137943e-03, 1.242159e-03, 1.454056e-01, 6.838079e-05, 1.775974e-04, 1.251280e-04, -2.428755e-03])
TR = JB.TREF
TNcs = TN.copy()
for k in (2, 3, 8, 9):
    TNcs[k] = TR[k]
kst = json.load(open(os.path.join(JB.FIT, "kstage.json"), encoding="utf-8"))
res = {"theta_new": TN.tolist(), "theta_ref": TR.tolist(), "cells": {}}

def errs(c, s_, base):
    return {"fw": base["fw"] / np.sqrt(s_["data_window"]), "mean": s_["sd_mean"], "var": s_["sd_var"], "charge": float(np.sqrt(s_["sd_charge"]))}

def compare(tag, tab, moments, theta, cells, kdict):
    out = {}
    for c in cells:
        base = tab["theta0"][str(c)]; s_ = kdict.get(str(c))
        row = {}
        for key in ("fw", "mean", "var", "charge"):
            lin = base[key] + sum(tab["d"][str(k)][str(c)][key] * (theta[k] - TR[k]) for k in range(12))
            row[key] = {"exact_minus_linear": moments[c][key] - lin}
            if s_ is not None:
                row[key]["in_data_errors"] = row[key]["exact_minus_linear"] / errs(c, s_, base)[key]
        out[str(c)] = row
    res["cells"][tag] = out

# J/psi
rec5 = np.load(JB.C.REC5); rec5 = {k: rec5[k] for k in rec5.files}
hi, lo = JB.C.files(200, 50)
files = [(p, False) for p in hi] + [(p, True) for p in lo]
mult = JB.mult_for(hi, lo)
out = JB.E.run(JB.E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, 20261204), {"new": TN}, {"new": ["W1.after.all"]})
tabJ = json.load(open(os.path.join(H, "jtc_table.json")))
compare("J", tabJ, JB.E.moments_of(out[("new", "W1.after.all")]), TN, JB.CELLS8, kst["J"]["cells"])
# Z
pool, W, nf = ZB.build_pool()
out = ZB.E.run([(pool, W, [20261129], None)], {"new": TN, "new_cs": TNcs}, {"new": ["ATU.none.all"], "new_cs": ["ATU.none.all"]})
tabZ = json.load(open(os.path.join(H, "zt_table.json")))
compare("Z", tabZ, ZB.E.moments_of(out[("new", "ATU.none.all")]), TN, ZB.CELLS, kst["Z"]["cells"])
compare("Z_cs_at_ref", tabZ, ZB.E.moments_of(out[("new_cs", "ATU.none.all")]), TNcs, ZB.CELLS, kst["Z"]["cells"])
res["wall_s"] = time.time() - t0
json.dump(res, open(os.path.join(H, "closure_at_new_solution.json"), "w"), indent=1)
for tag in ("J", "Z", "Z_cs_at_ref"):
    print(tag)
    mx = {}
    for c, r in res["cells"][tag].items():
        print(" %3s mean %+.3f var %+.3f | share %+.3f charge %+.3f" % (c, r["mean"].get("in_data_errors", float("nan")), r["var"].get("in_data_errors", float("nan")), r["fw"].get("in_data_errors", float("nan")), r["charge"].get("in_data_errors", float("nan"))))
        for k in ("fw", "charge", "mean", "var"):
            v = r[k].get("in_data_errors")
            if v is not None and abs(v) > abs(mx.get(k, (0, ""))[0]):
                mx[k] = (v, c)
    print("  largest:", {k: (round(v[0], 3), v[1]) for k, v in mx.items()})
print("wall %.0f s" % res["wall_s"])
