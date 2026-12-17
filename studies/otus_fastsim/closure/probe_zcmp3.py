import json, sys
sys.stdout.reconfigure(encoding="utf-8")
rep=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_old_repro.json",encoding="utf-8"))
new=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json",encoding="utf-8"))
zold = rep["regions"]["z"]
print("zold type", type(zold), list(zold.keys())[:8] if isinstance(zold,dict) else len(zold))
k = list(zold)[0] if isinstance(zold,dict) else None
print(json.dumps(zold[k] if k else zold[0], indent=1)[:900])
print("--- new e0_p3 nominal keys")
print(json.dumps(new["cells"]["e0_p3"]["nominal"], indent=1)[:700])
print("--- ups old sample")
uold = rep["regions"]["ups1s"]
print(json.dumps(list(uold.values())[0] if isinstance(uold,dict) else uold[0], indent=1)[:700])
