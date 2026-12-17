import json
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E2_charge_misid.json"
d = json.load(open(p, encoding="utf-8"))
print("keys", list(d.keys()))
print("n_pairs", d["n_pairs"])
print("definition", json.dumps(d["definition"], ensure_ascii=False)[:600])
t = d["tables"]
print("tables keys", list(t.keys()) if isinstance(t, dict) else type(t))
print(json.dumps(d.get("notes"), ensure_ascii=False)[:800])
