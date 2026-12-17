import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
o = d["otus_reference"]["variants"]
print("variants", list(o))
for k, v in o.items():
    print("==", k, "keys", list(v)[:20])
    for kk in v:
        if "pooled" in kk or "vs" in kk:
            print("   ", kk, json.dumps(v[kk], ensure_ascii=False)[:1200])
