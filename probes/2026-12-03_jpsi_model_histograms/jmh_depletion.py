"""How much of the corrected-mass range near the two ends is depleted by the generator-level band 2.60-3.55: the same
subset of files (30 hi + 8 lo, theta_0, seed 20261205) through the same pass with the generator band 2.60-3.55 and with
2.50-3.65; ratio of the 10 MeV bin sums (all cells together and per cell).  Probe level."""
import json, os, sys
import numpy as np
os.environ["JMH_MODE"] = "real"
import jmh_build as B
C, E = B.C, B.E
rec5 = np.load(C.REC5); rec5 = {k: rec5[k] for k in rec5.files}
hi, lo = C.files(30, 8)
files = [(p, False) for p in hi] + [(p, True) for p in lo]
mult = (len(lo) * C.RHO + len(hi)) / (len(lo) * C.RHO)
res = {}
for tag, band in (("std", (2.60, 3.55)), ("wide", (2.50, 3.65))):
    C.MWIN = band
    blocks = ((p, {"w1": ex["w1"]}, sl) for p, ex, sl in E.blocks_from_files(files, rec5, (7.0, 12.0), 5_000_000, mult, 20261205))
    out = B.run_hist(blocks, {"theta_0": np.zeros(12)})
    res[tag] = out["theta_0"]["cells"]
tot = lambda tag: np.sum([np.array(res[tag][c]["h10_w"]) for c in res[tag]], axis=0)
r = tot("std") / tot("wide")
print("ratio standard/wide of the 10 MeV bins, all cells: first 8 bins", np.round(r[:8], 3), "last 8", np.round(r[-8:], 3), "middle", np.round(r[40:45], 4))
per = {c: (np.array(res["std"][c]["h10_w"]) / np.array(res["wide"][c]["h10_w"])).tolist() for c in res["std"]}
json.dump({"ratio_all": r.tolist(), "ratio_per_cell": {str(c): v for c, v in per.items()}, "files": [len(hi), len(lo)]}, open("jmh_depletion.json", "w"))
for c in per:
    print(c, "first 5", np.round(per[c][:5], 3), "last 5", np.round(per[c][-5:], 3))
