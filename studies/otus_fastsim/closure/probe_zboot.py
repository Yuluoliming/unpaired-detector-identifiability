import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_z_nominal.json",encoding="utf-8"))
b=d["cases"]["cz__nominal"]["bootstrap"]
print(json.dumps(b,indent=1)[:1500])
