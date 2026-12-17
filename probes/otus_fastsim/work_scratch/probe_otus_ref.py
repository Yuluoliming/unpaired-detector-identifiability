import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
o = d["otus_reference"]
print("keys", list(o))
print(json.dumps({k: o[k] for k in o if k not in ("cells",)}, ensure_ascii=False)[:2500])
