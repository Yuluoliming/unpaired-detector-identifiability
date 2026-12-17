import json,sys
sys.stdout.reconfigure(encoding="utf-8")
for f,tag in [("U6_closure_z_nofsr.json","cz__nofsr")]:
    d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/"+f,encoding="utf-8"))["cases"][tag]
    print(f, json.dumps(d["merged"])[:300], d.get("flag"), "wall", d.get("wall_s"))
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggregate.json",encoding="utf-8"))
print("agg cases", list(d["cases"].keys()))
for k,v in d["cases"].items():
    ga=v.get("merged_aggregate") or {}
    print(k, json.dumps(ga)[:500])
