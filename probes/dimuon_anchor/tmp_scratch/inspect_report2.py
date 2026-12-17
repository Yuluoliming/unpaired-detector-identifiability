import json, os
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v26_meanlim.json"
print("exists", os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else None)
d = json.load(open(p))
for k, v in d.items():
    if k != "per_bin" and k != "history":
        print(k, "=", json.dumps(v)[:400])
print("per_bin type", type(d.get("per_bin")), "len", len(d.get("per_bin") or []))
pb = d["per_bin"]
print(json.dumps(pb[:3], indent=1)[:1200])
ratios = []
for b in pb:
    if isinstance(b, dict) and "ratio" in b:
        ratios.append(b["ratio"])
print("n ratios", len(ratios))
if ratios:
    import numpy as np
    r = np.array(ratios)
    print("ratio min/med/max", r.min(), np.median(r), r.max())
