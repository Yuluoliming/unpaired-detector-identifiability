
import json
a=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json"))
f=a["fisher"]
for k in ("num_npz","analytic_theta0"):
    for m in ("flat_0.01","measured"):
        print(k,m,f[k][m]["marginal_pct"])
