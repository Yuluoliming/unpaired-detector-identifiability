import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_ebkgboot.json",encoding="utf-8"))
for k,v in d["cases"].items():
    print(k, json.dumps(v["merged_aggregate"])[:700])
