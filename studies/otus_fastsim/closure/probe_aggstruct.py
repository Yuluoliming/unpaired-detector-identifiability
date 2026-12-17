import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggregate.json",encoding="utf-8"))
c=d["cases"]["conia_ups1s_ebkg"]
print("keys", list(c.keys()))
print("cells sample", json.dumps(list(c["cells"].items())[:2],indent=1)[:1200])
