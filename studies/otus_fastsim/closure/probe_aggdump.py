import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggregate.json",encoding="utf-8"))["cases"]["conia_ups1s_nominal"]["merged_aggregate"]
print(json.dumps(d,indent=1))
