
import json
a=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json"))
f=a["fisher"]
for k in f:
    print(k, sorted(f[k].keys()))
    for m in f[k]:
        print("  ",m, f[k][m].get("marginal_pct"))
