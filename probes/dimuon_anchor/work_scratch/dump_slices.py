import json,sys
from pathlib import Path
d=json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
print("region | abseta | apt | n_window | mu | sigma[MeV] | rel% | tail% | usable")
for k,v in d["regions"].items():
    for s in v["slices"]:
        if not s.get("usable"): continue
        f=s["fit"]
        print(f'{k:6s} | {s["abseta"][0]:.1f}-{s["abseta"][1]:.1f} | {s["apt"][0]:5.1f}-{s["apt"][1]:6.1f} | '
              f'{int(s["n_window"]):>9,} | {f["mu"]:9.4f} | {f["sigma"]*1000:8.2f} | {f["rel_sigma"]*100:6.3f} | '
              f'{f["tail_frac_3sig"]*100:6.2f} | {s.get("usable")}')
