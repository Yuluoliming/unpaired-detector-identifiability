# -*- coding: utf-8 -*-
import json, math
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json"
d = json.load(open(p, encoding="utf-8"))
s = d["steps"]
print("status", d.get("status"), "wall", round(d.get("wall_s", 0)))
print("step                     mu           sigma     chi2/ndf          n")
for k in d.get("step_order", []):
    v = s.get(k)
    if not v:
        print("%-22s MISSING" % k); continue
    if "error" in v:
        print("%-22s FAILED %s" % (k, str(v["error"])[:40])); continue
    f = v.get("fit_0p02") or {}
    print("%-22s %12.6f %9.6f %9.3f %12d" % (k, f.get("mu", float("nan")), f.get("sigma", float("nan")), f.get("chi2_ndf", float("nan")), v.get("run", {}).get("n_entries", 0)))
