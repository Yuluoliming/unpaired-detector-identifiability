import json, sys
sys.stdout.reconfigure(encoding="utf-8")
rep=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_old_repro.json",encoding="utf-8"))
c = rep["cells"]
print(type(c), list(c.keys())[:6] if isinstance(c,dict) else len(c))
first = c[list(c)[0]] if isinstance(c,dict) else c[0]
print(json.dumps(first, indent=1)[:800])
