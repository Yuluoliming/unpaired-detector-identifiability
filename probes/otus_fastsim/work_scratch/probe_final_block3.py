import json, numpy as np
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
j = d["resonances"]["jpsi"]
print("jpsi keys", list(j))
print("mixed", j.get("mixed_scope_reference"))
print("summary", list(j["summary"]))
print(json.dumps(j["summary"].get("pooled"), ensure_ascii=False)[:300])
# find any ratio fields
import re
s = json.dumps(j, ensure_ascii=False)
print("ratio_mu count", s.count("ratio_mu"), "same_cell", s.count("same_cell_ratio"))
for c in j["cells"][:2]:
    print("cell keys", list(c))
for s2 in ("jpsi","psi2s","ups1s"):
    m = json.load(open(rf"D:/otus_program_data/otus_fastsim/priors/fsr_v1/{s2}_fsr_v1_manifest.json", encoding="utf-8"))
    print(s2, "manifest keys", list(m), "production keys", list(m.get("production", {})))
