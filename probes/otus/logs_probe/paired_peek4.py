import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json", encoding="utf-8"))
s = d["samples"]["jpsi"]
b = s["budget"]
for arm in b:
    print("="*20, arm)
    print(json.dumps(b[arm], indent=1)[:1200])
    break
print("\nARM NAMES:", list(s["arms"].keys()))
print("\nBUDGET keys:", {a: (list(b[a].keys()) if isinstance(b[a],dict) else type(b[a])) for a in b})
