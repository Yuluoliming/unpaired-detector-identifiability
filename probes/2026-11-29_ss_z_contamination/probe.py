# -*- coding: utf-8 -*-
"""Is there a real Z inside the same-sign sample?  If a Z->mumu event gets one muon's charge
mis-reconstructed it lands in dimuon_pairs_ss_v1 and sits at 91 GeV, where the template would wrongly
count it as background.  Count the same-sign window pairs that look like a Z (both muons above 20 GeV,
mass within 91.1876 +- 5.19) and compare with the layer's B.

usage: python -B probe.py           (CPU, a couple of minutes)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "task_book", "G3_payload"), os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

from otus_fastsim.anchors import cells as grid   # noqa: E402

SETUP = {"cells": (4, 8, 9, 13, 14, 19), "lo": 60.0, "hi": 120.0, "win": (81.0, 101.0)}
MRES = 91.1876
NEAR = (MRES - 5.19, MRES + 5.19)     # a window of +-5.19 GeV around the peak: 86.0 to 96.38
D = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
B = json.load(open(os.path.join(ROOT, "probes", "2026-11-29_background_layer", "b_for_weights.json")))["cells"]["Z"]


def read(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(D, folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= SETUP["lo"]) & (m < SETUP["hi"])
            v = {k: np.asarray(d[k][keep], dtype=np.float64) for k in ("pt1", "eta1", "pt2", "eta2")}
            out.append((m[keep], v))
    return out


def count(parts, ss):
    cells = SETUP["cells"]
    res = {c: {} for c in cells}
    for c in cells:
        for k in ("win", "both20", "both20_near", "both30_near"):
            res[c][k] = 0
    for m, v in parts:
        cell = np.asarray(grid.assign(v["pt1"], v["eta1"], v["pt2"], v["eta2"])["cell"])
        soft = np.minimum(v["pt1"], v["pt2"])
        inwin = (m > SETUP["win"][0]) & (m < SETUP["win"][1])
        both20 = soft > 20.0
        both30 = soft > 30.0
        near = (m > NEAR[0]) & (m < NEAR[1])
        for c in cells:
            s = cell == c
            r = res[c]
            r["win"] += int(np.sum(s & inwin))
            r["both20"] += int(np.sum(s & inwin & both20))
            r["both20_near"] += int(np.sum(s & inwin & both20 & near))
            r["both30_near"] += int(np.sum(s & inwin & both30 & near))
    return res


def main():
    ss = count(read("dimuon_pairs_ss_v1"), True)
    os_ = count(read("dimuon_pairs_v1"), False)
    rows = []
    for c in SETUP["cells"]:
        r = ss[c]
        b = B[str(c)]["B"]
        rows.append({"cell": c, "ss_window": r["win"], "ss_both20": r["both20"],
                     "ss_both20_near": r["both20_near"], "ss_both30_near": r["both30_near"],
                     "B": b, "frac_of_B": r["both20_near"] / b if b > 0 else None,
                     "os_window": os_[c]["win"], "os_both20": os_[c]["both20"]})
    print("%-5s %8s %8s %10s %10s %10s %8s" % ("cell", "SS win", "SS b20", "SS b20 near", "SS b30 near", "B", "of B"))
    for r in rows:
        print("%-5d %8d %8d %11d %11d %10.1f %8s" % (r["cell"], r["ss_window"], r["ss_both20"],
              r["ss_both20_near"], r["ss_both30_near"], r["B"],
              "-" if r["frac_of_B"] is None else "%.4f%%" % (100 * r["frac_of_B"])))
    tot = {k: sum(r[k] for r in rows) for k in ("ss_window", "ss_both20", "ss_both20_near", "B")}
    print("total SS window %d, both-pT>20 %d, near the peak %d, B %.1f -> %.4f%% of B"
          % (tot["ss_window"], tot["ss_both20"], tot["ss_both20_near"], tot["B"],
             100 * tot["ss_both20_near"] / tot["B"]))
    print("OS window counts (all / both-pT>20): %d / %d"
          % (sum(r["os_window"] for r in rows), sum(r["os_both20"] for r in rows)))
    json.dump({"near_half_width": 5.19, "rows": rows}, open(os.path.join(HERE, "ss_z_contamination.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
