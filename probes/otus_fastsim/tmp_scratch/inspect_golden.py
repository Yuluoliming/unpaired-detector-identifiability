
import json
g=json.load(open("D:/otus_program_data/otus_fastsim/derived/caliber_Bprime/golden_values_Bprime_Aprime.json",encoding="utf-8"))
print("keys", sorted(g))
for cid in ("Aprime","Bprime"):
    rk=g["r_k"][cid] if "r_k" in g else None
    print(cid, json.dumps({k:v for k,v in (rk or {}).items() if k in ("N","med","sigma68","f3","f5")}, ensure_ascii=False))
print("outside", json.dumps({k:v for k,v in g.items() if k not in ("r_k",)}, ensure_ascii=False)[:1200])
