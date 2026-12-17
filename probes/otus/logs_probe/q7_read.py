import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_calibration/results.json", encoding="utf-8"))
print("keys:", list(d.keys())[:25])
for k in ("read","verdict","headline","pre_declared","summary","arms"):
    if k in d:
        print("\n==",k,"==")
        print(json.dumps(d[k], indent=1)[:2500])
