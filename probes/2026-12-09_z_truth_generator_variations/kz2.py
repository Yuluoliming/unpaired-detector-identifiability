import json, glob, os, sys
H = os.path.dirname(os.path.abspath(__file__))
ztw = json.load(open(os.path.join(H, "..", "2026-12-09_z_truth_window_means", "ztw.json")))
fs = sorted(glob.glob(os.path.join(H, "perfile", "REF", "part_*.json")))[:24]
R = [json.load(open(f)) for f in fs]
out = {"files_used": [r["file"] for r in R][:1] + ["..."] + [r["file"] for r in R][-1:], "n_files": len(R), "cells": {}}
worst = 0.0
for c in ["4", "8", "9", "13", "14", "all5"]:
    ref = ztw["five_cells"] if c == "all5" else ztw["cells"][c]
    for wn, key in (("wgt", "ours_weighted_mean_GeV"), ("unw", "ours_unweighted_mean_GeV")):
        sw = sum(r["cells"][c][wn + "_1"][0] for r in R); swm = sum(r["cells"][c][wn + "_1"][1] for r in R)
        mine = swm / sw; d = abs(mine - ref[key]); worst = max(worst, d)
        out["cells"]["%s_%s" % (c, wn)] = {"mine": mine, "ztw.json": ref[key], "abs_diff_GeV": d}
    out["cells"][c + "_pairs"] = {"mine": sum(r["cells"][c]["wgt_1"][2] for r in R), "ztw.json": ref["ours_pairs"]}
out["worst_abs_diff_GeV"] = worst; out["pass_1e-6"] = bool(worst < 1e-6)
json.dump(out, open(os.path.join(H, "kz2.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:2500])
