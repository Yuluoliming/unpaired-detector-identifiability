# -*- coding: utf-8 -*-
"""T3 V0: list branches of the three input ROOT files (no event data read)."""
import json
import os
import time

import uproot

FILES = {
    "mc_12353": r"D:\cms_opendata\12353\DYJetsToLL.root",
    "data_doublemu": r"D:\otus_program_data\dimuon_anchor\data\Run2012BC_DoubleMuParked_Muons.root",
    "data_doublee": r"D:\otus_program_data\dimuon_anchor\data\Run2012B_DoubleElectron.root",
}

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "verify", "V0_branches.json")

res = {}
for key, path in FILES.items():
    t0 = time.time()
    f = uproot.open(path)
    t_open = time.time() - t0
    trees = [k for k in f.keys(cycle=False)]
    info = {"path": path, "size": os.path.getsize(path), "open_seconds": round(t_open, 3), "keys": trees}
    trees_real = [k for k in f.keys(cycle=False) if hasattr(f[k], "num_entries")]
    info["trees"] = {}
    for t in trees_real:
        o = f[t]
        info["trees"][t] = {"num_entries": int(o.num_entries), "branches": list(o.keys())}
    res[key] = info
    f.close()

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)

for key, info in res.items():
    for t, d in info["trees"].items():
        print(f"== {key} tree={t} entries={d['num_entries']} branches={len(d['branches'])} open={info['open_seconds']}s")
        print("   " + ", ".join(d["branches"]))
print("wrote", OUT)
