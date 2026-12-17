import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/forward_budget/results.json", encoding="utf-8"))
print("keys:", list(d.keys()))
for k in ("read","headline","verdict","marginal_only_summary","supervised_reference"):
    if k in d:
        print("\n==",k,"==")
        print(json.dumps(d[k], indent=1)[:1800])
