
import json, math
pm=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json"))
cr=pm["closure_relation"]
print("closure keys", list(cr.keys()))
print("resid keys", [k for k in pm.keys() if "res" in k.lower() or "pred" in k.lower()][:10])
print(json.dumps(cr,indent=1)[:1200])
