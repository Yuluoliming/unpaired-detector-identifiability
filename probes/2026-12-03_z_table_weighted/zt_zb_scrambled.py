# -*- coding: utf-8 -*-
"""Why ZB failed: zuw.py concatenated the files' [first muons | second muons] blocks, but the kernel pairs muon i with
muon n0 + i of the whole pool, so zuw.json's pool pairs muons of different events.  This script repeats ZB with the
zuw layout.  Prediction written before: the stride-2 shifts then reproduce zuw.json to the ZB lines (fw 1e-8, dmean 1e-8
GeV, dvar 1e-8, dcharge 1e-10), and the unit-weight base is zuw.json's 'none' (fw 0.447 in cell 4), not the adopted
0.9515.  Probability 0.85.
"""
import json, os
import numpy as np
os.environ.setdefault("ZT_MODE", "real")
import zt_build as B
E = B.E
pool, W, nf = B.build_pool(scrambled=True)
out = E.run([(pool, W, B.SEED, np.arange(0, pool["n"], 2))], {"t0": None}, {"t0": ["none.none.all", "ATU.none.all"]})
m = {k[1]: E.moments_of(v) for k, v in out.items()}
zuw = json.load(open(os.path.join(B.FIT, "zuw.json"), encoding="utf-8"))
worst = {"fw": 0, "dmean": 0, "dvar": 0, "dcharge": 0, "none_fw": 0, "none_mean": 0}
for c in B.CELLS:
    a, b = m["ATU.none.all"][c], m["none.none.all"][c]
    mine = {"fw": a["fw"] / b["fw"] - 1, "dmean": a["mean"] - b["mean"], "dvar": a["var"] / b["var"] - 1, "dcharge": a["charge"] - b["charge"]}
    ref = zuw["shift"]["ATU"][str(c)]
    for k in mine:
        worst[k] = max(worst[k], abs(mine[k] - ref[k]))
    worst["none_fw"] = max(worst["none_fw"], abs(b["fw"] - zuw["cells"]["none"][str(c)]["fw"]))
    worst["none_mean"] = max(worst["none_mean"], abs(b["mean"] - zuw["cells"]["none"][str(c)]["mean"]))
    print(c, "none fw %.5f (zuw %.5f)  dmean %+.5f (zuw %+.5f) GeV" % (b["fw"], zuw["cells"]["none"][str(c)]["fw"], mine["dmean"], ref["dmean"]))
worst["passed"] = bool(worst["fw"] <= 1e-8 and worst["dmean"] <= 1e-8 and worst["dvar"] <= 1e-8 and worst["dcharge"] <= 1e-10)
print("worst", worst)
json.dump(worst, open(os.path.join(B.HERE, "zt_zb_scrambled.json"), "w"), indent=1)
