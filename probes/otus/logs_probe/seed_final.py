import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/results.json", encoding="utf-8"))
print("keys:", list(d.keys()))
for k in ("read","verdict","headline","summary","pre_declared","runs"):
    if k in d:
        print("\n==",k,"==")
        print(json.dumps(d[k], indent=1)[:2200])
