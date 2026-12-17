import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json", encoding="utf-8"))
print("keys:", list(d.keys())[:25])
for k in ("headline","read","verdict","summary","budget","pre_declared"):
    if k in d:
        print("\n==", k, "==")
        print(json.dumps(d[k], indent=1)[:1500])
