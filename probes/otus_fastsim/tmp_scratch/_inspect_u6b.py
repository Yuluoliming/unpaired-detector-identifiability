import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_nominal.json", encoding="utf-8"))
c = d["cases"]["conia_ups1s_nominal"]
print("case keys:", list(c.keys()))
m = c.get("merged") or c.get("aggregate")
print("merged:", json.dumps(m, ensure_ascii=False)[:1000] if m else None)
for k in ("cells","per_cell"):
    if k in c:
        print(k, "->", list(c[k])[:5] if isinstance(c[k], dict) else len(c[k]))
        print(json.dumps(list(c[k].items())[:2], ensure_ascii=False)[:800])
