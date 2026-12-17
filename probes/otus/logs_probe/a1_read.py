import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/structscale/results.json", encoding="utf-8"))
print("keys:", list(d.keys())[:20])
for k in ("verdict","read","pre_declared","headline","summary"):
    if k in d:
        print("\n==",k,"==")
        print(json.dumps(d[k], indent=1)[:2500])
