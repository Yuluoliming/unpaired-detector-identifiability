import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json", encoding="utf-8"))
print("TOP:", list(d.keys()))
for k in d.keys():
    v = d[k]
    print(f"-- {k}: {type(v).__name__} n={len(v) if hasattr(v,'__len__') else '-'}")
    if isinstance(v, dict):
        print("   keys:", list(v.keys())[:30])
    elif isinstance(v, list):
        print("   [0]:", v[0] if not isinstance(v[0], dict) else list(v[0].keys()))
