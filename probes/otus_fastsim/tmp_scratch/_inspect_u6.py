import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_nominal.json", encoding="utf-8"))
print("top:", list(d.keys())[:20])
print(json.dumps(d.get("merged", {}), ensure_ascii=False)[:800])
cb = d.get("cases")
print("cases:", list(cb) if isinstance(cb, dict) else type(cb))
