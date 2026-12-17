# -*- coding: utf-8 -*-
"""Probe: turn the HEPData tables fetched by fetch_tables.sh into one small file, coefficients.json.

Run with the interpreter's isolated mode; this script imports nothing from the project and executes nothing from
the fetched folders:   python -I -X utf8 parse_tables.py

Output, per source ("CMS", "ATLAS_unregularised", "ATLAS_regularised"):
  y_bins [[lo, hi], ...], pt_edges [...], and for each coefficient "A0".."A7" (CMS: "A0".."A4"):
  value[y bin][pt bin], error[y bin][pt bin] (statistical and systematic added in quadrature).
"""
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def num(e):
    if "symerror" in e:
        return abs(float(e["symerror"]))
    a = e.get("asymerror", {})
    return 0.5 * (abs(float(a.get("minus", 0))) + abs(float(a.get("plus", 0))))


def read(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    names = [h["name"].strip() for h in d["headers"]]
    edges, cols = [], {n: {"value": [], "error": []} for n in names[1:]}
    for row in d["values"]:
        x = row["x"][0]
        if not edges:
            edges.append(float(x["low"]))
        edges.append(float(x["high"]))
        for n, y in zip(names[1:], row["y"]):
            cols[n]["value"].append(float(y["value"]))
            cols[n]["error"].append(math.sqrt(sum(num(e) ** 2 for e in y.get("errors", []))))
    return d["description"], edges, cols


def main():
    out = {}
    # CMS: one table per |y| bin, all coefficients in it
    src = {"y_bins": [[0.0, 1.0], [1.0, 2.1]], "mass_window_GeV": [81.0, 101.0], "record": "ins1359451", "arxiv": "1504.03512"}
    for t in (1, 2):
        desc, edges, cols = read(os.path.join(HERE, "hepdata", "ins1359451", "Table_%d.json" % t))
        src.setdefault("pt_edges", edges)
        assert src["pt_edges"] == edges
        for n, c in cols.items():
            if re.fullmatch(r"A[0-7]", n):
                src.setdefault(n, {"value": [], "error": []})
                src[n]["value"].append(c["value"])
                src[n]["error"].append(c["error"])
    out["CMS"] = src
    # ATLAS: one table per coefficient and |y| bin
    for label, first in (("ATLAS_unregularised", (22, 42)), ("ATLAS_regularised", (32, 52))):
        src = {"y_bins": [[0.0, 1.0], [1.0, 2.0]], "record": "ins1466778", "arxiv": "1606.00689"}
        for t0 in first:
            for t in range(t0, t0 + 8):
                desc, edges, cols = read(os.path.join(HERE, "hepdata", "ins1466778", "Table_%d.json" % t))
                (n, c), = cols.items()
                assert re.fullmatch(r"A[0-7]", n), (t, n)
                assert ("unregularised" in desc) == (label == "ATLAS_unregularised"), (t, desc)
                src.setdefault("pt_edges", edges)
                assert src["pt_edges"] == edges
                src.setdefault(n, {"value": [], "error": []})
                src[n]["value"].append(c["value"])
                src[n]["error"].append(c["error"])
        assert all(len(src["A%d" % i]["value"]) == 2 for i in range(8))
        out[label] = src
    with open(os.path.join(HERE, "coefficients.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    for k, s in out.items():
        print(k, "pt edges", s["pt_edges"])
        for n in sorted(x for x in s if re.fullmatch(r"A[0-7]", x)):
            for j, yb in enumerate(s["y_bins"]):
                print("   %s |y| %g-%g: " % (n, yb[0], yb[1]) + " ".join("%+.3f" % v for v in s[n]["value"][j]))
        print("   typical error of A1, first |y| bin: " + " ".join("%.3f" % v for v in s["A1"]["error"][0]))


if __name__ == "__main__":
    main()
