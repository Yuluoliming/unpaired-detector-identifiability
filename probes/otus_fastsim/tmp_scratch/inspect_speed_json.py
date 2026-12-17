
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json",encoding="utf-8"))
print("top", sorted(d))
for k in ("status","schema","git","idle","notes"):
    if k in d: print(k, json.dumps(d[k], ensure_ascii=False)[:400])
m=d.get("models")
print("models type", type(m).__name__)
if isinstance(m, dict):
    print("model names", list(m))
    print(json.dumps(m[list(m)[0]], ensure_ascii=False)[:900])
