import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/staged_replication/results.json", encoding="utf-8"))
print("keys:", list(d.keys())[:25])
for k in ("read","families","replication","per_family"):
    if k in d:
        print("\n==",k,"==")
        print(json.dumps(d[k], indent=1)[:1500])
