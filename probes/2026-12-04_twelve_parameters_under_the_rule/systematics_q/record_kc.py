# -*- coding: utf-8 -*-
"""Adds the KC record to ksyst_table2.json (Fable's decision 2026-12-04: KC failure recorded as it is, nothing rerun)."""
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "ksyst2_rows.json"), encoding="utf-8"))
T = json.load(open(os.path.join(HERE, "ksyst_table2.json"), encoding="utf-8"))
N = R["names"]
runs = R["runs"]
EIGHT = ["a_g0", "kappa_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "d_g1", "eps_g1"]
idx = [N.index(n) for n in EIGHT]
pairs = {"bg_stat": "bgstat", "bg_method": "bgmeth", "eps_truth": "epstruth", "tail": "tail"}
signed, on8 = {}, {}
for nm, a in pairs.items():
    for res in ("Z", "J"):
        p = np.array(runs["%s+_%s" % (a, res)]["shift_sigma"])
        m = np.array(runs["%s-_%s" % (a, res)]["shift_sigma"])
        signed["%s_%s" % (nm, res)] = {"names": N, "plus_shift_sigma": p.tolist(), "minus_shift_sigma": m.tolist()}
        ratio = np.abs(p + m) / (np.abs(p - m) / 2 + 0.1)
        r8 = ratio[idx]
        on8["%s_%s" % (nm, res)] = {"largest_ratio": float(r8.max()), "at": EIGHT[int(np.argmax(r8))], "within_0.3": bool(r8.max() <= 0.3)}
fail = {}
for k, v in R["KC_ratio"].items():
    for i, x in enumerate(v):
        if x > 0.3:
            fail["%s:%s" % (k, N[i])] = x
T["KC_as_written"] = {"pass": False, "line": 0.3, "failing": fail,
    "reason": ("KC as written fails for bg_method J (c_g1) and eps_truth J (c_g0, s_g0). On this baseline the model is of second "
               "order in c_g0, s_g0, c_g1, s_g1, so the shifts of those four under a + and a - modification need not be opposite. "
               "An independent implementation of the bg_method J row (Fable's tp_check_bg_row.py, same baseline) gives c_g1 -1.21 at +8 per cent "
               "and +0.80 at -8 per cent (asymmetry 0.34), and kappa_g0 -6.74 / +6.63. Recorded as it is by Fable's decision of 2026-12-04; "
               "nothing repaired, no row rerun."),
    "ratio_max_per_row": {k: max(v) for k, v in R["KC_ratio"].items()}}
T["KC_on_the_eight"] = {"parameters": EIGHT, "line": 0.3, "per_row": on8,
                        "note": "same ratio |p+m|/(|p-m|/2+0.1), computed from the stored shifts, over the eight parameters only"}
T["pair_row_signed_shifts_sigma"] = signed
json.dump(T, open(os.path.join(HERE, "ksyst_table2.json"), "w", encoding="utf-8"), indent=1)
print("KC_as_written", json.dumps(T["KC_as_written"]["failing"]))
for k, v in on8.items():
    print(k, round(v["largest_ratio"], 3), v["at"], v["within_0.3"])
