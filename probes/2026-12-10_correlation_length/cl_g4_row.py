# -*- coding: utf-8 -*-
"""The row "correlation length" of section 9 on the 32 held-out tests: its size, and what it does to the pulls.
PROBE; stored files only; my check (Fable); NOT a judgment (sections 7 to 9 are not frozen).

Inputs: 2026-12-10_g4_decided_assembly/g4d.json (the 32 tests with the error assembled as decided, assembly ALL),
2026-12-09_global_track_rule/gt_cl_fit.json (the spectrum fits with the fields solved at the neighbouring lengths
0.354 and 0.177; cl_heldout.sh).
Size of the row for a test: the larger of the two absolute shifts (neighbour minus 0.25) of that test's quantity.
This is one grid step of the choice, which the data do not resolve on the short side: an upper bound.
The row is added in quadrature to the total of assembly ALL.  It was added after the readings were known; an added
row can only lower a pull.

Known answer (written before running)
  KR  every test's value in g4d.json equals the central value of the same cell (or combination) in gt_cl_fit.json
      within 1e-9 (the pairing of the two files is right).
Prediction (written 2026-12-10 before running)
  PR (0.75)  no pull changes by more than 0.08; the largest pull stays the Upsilon's combined delta, between 1.96
             and 1.98.
usage: python -B cl_g4_row.py   -> cl_g4_row.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
G = json.load(open(os.path.join(PROBES, "2026-12-10_g4_decided_assembly", "g4d.json"), encoding="utf-8"))
C = json.load(open(os.path.join(PROBES, "2026-12-09_global_track_rule", "gt_cl_fit.json"), encoding="utf-8"))["configurations"]


def shifts(t):
    """(central, [draw at 0.354, draw at 0.177]) of the test's quantity in gt_cl_fit.json."""
    cf = C[t["configuration"]]
    q = "delta1e4" if t["quantity"] == "delta" else "s"
    if len(t["cells"]) == 1:
        c = cf["cells"][str(t["cells"][0])]
        return c["central"][q], c["draws_" + q]
    for name, comb in cf["combined"].items():
        if comb["cells"] == t["cells"]:
            return comb["central_" + q]["mean"], comb["draws_" + q]
    raise KeyError("no combination with cells %s in %s" % (t["cells"], t["configuration"]))


def main():
    out = {"label": "probe; the correlation-length row on the 32 held-out tests; NOT a judgment", "line": G["line"], "tests": []}
    worst_pair, big = 0.0, 0.0
    for t in G["tests"]:
        cen, dr = shifts(t)
        worst_pair = max(worst_pair, abs(cen - t["value"]))
        sh = [d - cen for d in dr]
        row = float(max(abs(s) for s in sh))
        tot = float(np.hypot(t["total"], row))
        pull = (t["value"] - t["expectation"]) / tot
        big = max(big, abs(pull - t["pull"]))
        out["tests"].append({"configuration": t["configuration"], "label": t["label"], "quantity": t["quantity"], "judged": t["judged"], "value": t["value"],
                             "shift_at_0.354": sh[0], "shift_at_0.177": sh[1], "row": row, "stat": t["stat"], "row_over_stat": row / t["stat"],
                             "total_before": t["total"], "total": tot, "pull_before": t["pull"], "pull": pull})
    T = out["tests"]
    out["known_answer_KR"] = {"largest_difference_of_the_central_values": worst_pair, "pass": bool(worst_pair < 1e-9)}
    j = [t for t in T if t["judged"]]
    top = max(j, key=lambda t: abs(t["pull"]))
    out["summary"] = {"judged_tests": len(j), "above_the_line": int(sum(abs(t["pull"]) > G["line"] for t in j)), "largest_pull": top["pull"],
                      "largest_pull_test": "%s %s %s" % (top["configuration"], top["label"], top["quantity"]), "largest_change_of_a_pull": big,
                      "largest_row_over_stat": max(t["row_over_stat"] for t in T)}
    is_ups_comb = top["configuration"].startswith("Ups") and top["label"].startswith("combined") and top["quantity"] == "delta"
    out["prediction_PR"] = {"largest_change_of_a_pull": big, "largest_pull": top["pull"], "hit": bool(big <= 0.08 and is_ups_comb and 1.96 <= abs(top["pull"]) <= 1.98)}
    json.dump(out, open(os.path.join(HERE, "cl_g4_row.json"), "w", encoding="utf-8"), indent=1)
    print("KR: largest difference of the central values %.2e -> %s" % (worst_pair, worst_pair < 1e-9))
    for t in T:
        if not t["label"].startswith("cell"):
            print("%-42s %-24s %-5s shift at 0.354 %+.4f, at 0.177 %+.4f ; row %.4f = %.2f stat ; pull %+.3f -> %+.3f" % (
                t["configuration"], t["label"], t["quantity"], t["shift_at_0.354"], t["shift_at_0.177"], t["row"], t["row_over_stat"], t["pull_before"], t["pull"]))
    cells = [t for t in T if t["label"].startswith("cell")]
    w = max(cells, key=lambda t: t["row_over_stat"])
    print("single cells: largest row / stat %.2f (%s %s %s) ; largest change of a pull over all tests %.3f" % (w["row_over_stat"], w["configuration"], w["label"], w["quantity"], big))
    print("summary: " + json.dumps(out["summary"]))
    print("prediction: " + json.dumps(out["prediction_PR"]))


if __name__ == "__main__":
    main()
