# -*- coding: utf-8 -*-
"""Adds to ksyst_table2.json: the KC record as written (failed, nothing restated), the absolute asymmetry,
the signed shifts of every +/- row, and the Gauss-Newton iteration counts.  Probe numbers."""
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "ksyst2_rows.json"), encoding="utf-8"))
X = json.load(open(os.path.join(HERE, "ksyst2_extra.json"), encoding="utf-8"))
T = json.load(open(os.path.join(HERE, "ksyst_table2.json"), encoding="utf-8"))
N = R["names"]
runs = R["runs"]
pairs = {"bg_stat": "bgstat", "bg_method": "bgmeth", "eps_truth": "epstruth", "tail": "tail"}
signed, absasym = {}, {}
best = (0.0, None, None)
for nm, a in pairs.items():
    for res in ("Z", "J"):
        p = np.array(runs["%s+_%s" % (a, res)]["shift_sigma"])
        m = np.array(runs["%s-_%s" % (a, res)]["shift_sigma"])
        key = "%s_%s" % (nm, res)
        signed[key] = {"names": N, "plus_shift_sigma": p.tolist(), "minus_shift_sigma": m.tolist()}
        asy = np.abs(p + m) / 2
        i = int(np.argmax(asy))
        absasym[key] = {"per_parameter": dict(zip(N, asy.tolist())), "largest": float(asy[i]), "at": N[i]}
        if asy[i] > best[0]:
            best = (float(asy[i]), key, N[i])
fail = {}
for k, v in R["KC_ratio"].items():
    for i, x in enumerate(v):
        if x > 0.3:
            fail["%s:%s" % (k, N[i])] = x
T["KC_as_written"] = {"pass": False, "line": 0.3, "failing": fail,
    "ratio_max_per_row": {k: max(v) for k, v in R["KC_ratio"].items()},
    "note": ("Recorded as it is (Fable's decision 2026-12-04); no line changed, nothing rerun, KC is not restated as passed. "
             "The failing entry is kappa_g1 of eps_truth on the J/psi, ratio 0.395 against the line 0.3; the line is relative and has no floor on the size of the entry.")}
T["KC_absolute_asymmetry_sigma"] = {"definition": "|shift(+) + shift(-)| / 2 in statistical errors, per row and parameter",
                                    "per_row": absasym, "largest_value": best[0], "largest_row": best[1], "largest_parameter": best[2]}
T["pair_row_signed_shifts_sigma"] = signed
# iteration counts (last freeze cycle, two passes; cap 40)
it = {}
it["reference"] = R["KA"]["gn_iters"]
for k, v in R["KB"].items():
    if isinstance(v, dict):
        it["KB:" + k] = v["gn_iters"]
for k, v in runs.items():
    it["rows:" + k] = v["gn_iters"]
it["extra:reference"] = X["gn_iters_ref"]
it["extra:k2_off"] = X["gn_iters_k2_off"]
it["extra:class_tied"] = X["gn_iters_class_tied"]
it["extra:k2"] = X["k2"]["gn_iters"]
it["extra:class"] = X["class"]["gn_iters"]
mv = {"reference": R["KA"]["gn_last_move"]}
for k, v in runs.items():
    mv["rows:" + k] = v["gn_last_move"]
mv["extra:k2"] = X["k2"]["gn_last_move"]
mv["extra:class"] = X["class"]["gn_last_move"]
T["gn_iterations_last_freeze_cycle"] = {"cap": 40, "iters_two_passes": it, "last_move_two_passes": mv,
    "largest": max(max(v) for v in it.values()),
    "at_cap": [k for k, v in it.items() if max(v) >= 40],
    "note": "iters is the number of Gauss-Newton steps taken in each of the two passes of the last freeze cycle; the 24 + 3 + 3 fits of the rows script and the five of the extra script; for the extra script's class fit, entries are the last two gn calls"}
T["class"]["note"] = X["class"].get("note")
json.dump(T, open(os.path.join(HERE, "ksyst_table2.json"), "w", encoding="utf-8"), indent=1)
print("KC_as_written", json.dumps(fail))
print("largest absolute asymmetry", best)
print("largest iters", T["gn_iterations_last_freeze_cycle"]["largest"], "at cap:", T["gn_iterations_last_freeze_cycle"]["at_cap"])
print({k: v for k, v in it.items() if max(v) >= 10})
