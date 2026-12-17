import json
e2=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E2_charge_misid.json",encoding="utf-8"))
print("E2 keys:", list(e2.keys()))
g=e2.get("grid") or {}
print(json.dumps(g,ensure_ascii=False)[:700] if not isinstance(g,dict) else json.dumps({k:(v if not isinstance(v,(list,dict)) else "...") for k,v in g.items()},ensure_ascii=False)[:700])
print("overall:", json.dumps({k:v for k,v in e2.items() if "overall" in k or "total" in k},ensure_ascii=False)[:800])
m=json.load(open(r"D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json",encoding="utf-8"))
print()
print("manifest keys:", list(m.keys()))
print(json.dumps(m.get("golden_values",{}),ensure_ascii=False)[:1400])
print()
print("splits:", json.dumps(m.get("n_rows") or m.get("rows") or {},ensure_ascii=False)[:400])