import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_single.json",encoding="utf-8"))
for k,v in d["cases"].items():
    print(k, "merged", json.dumps(v["merged"])[:260], "flag", v.get("flag"), "wall", v.get("wall_s"), "nboot", (v.get("bootstrap") or {}).get("n_boot"))
