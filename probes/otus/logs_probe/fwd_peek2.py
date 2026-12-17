import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/forward_budget/_pilot/results.json", encoding="utf-8"))
print("keys:", list(d.keys())[:25])
for k in list(d.keys()):
    v = d[k]
    if isinstance(v, (str, float, int)) and k not in ("bench",):
        print(k, "=", str(v)[:400])
    elif isinstance(v, dict) and k in ("read","headline","verdict","budget","marginal_only"):
        print("\n==", k, "==")
        print(json.dumps(v, indent=1)[:1500])
