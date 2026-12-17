
import json
from pathlib import Path
import numpy as np
ROOT=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json").read_text())
print("per-cell highpt")
for pc in d["per_cell"]:
    if pc["ipt"]==4:
        print(json.dumps(pc,indent=1))
print("worst19 u")
print([round(x,4) for x in d["fisher_projection"]["worst19"]["u_unit_norm"]])
print("v",[round(x,6) for x in d["fisher_projection"]["worst19"]["v_worst_theta0_units"]])
print("marg",[round(x,4) for x in d["fisher_projection"]["worst19"]["marginal_stat_pct_of_theta0"]])
print("eig frac",[round(x,4) for x in d["covariance"]["eigenvalue_fraction"][:5]])
print("top1 grid")
for row in d["covariance"]["top3"][0]["grid_eta_x_pt"]: print([round(x,3) for x in row])
print("corr highpt vs lowpt")
cells=d["cells"]; 
# rebuild corr from cov
C=np.array(d["covariance"]["corr"])
hi=[i for i,c in enumerate(cells) if c["ipt"]==4]
lo=[i for i,c in enumerate(cells) if c["ipt"]!=4]
for h in hi:
    print(cells[h], "mean corr low", round(float(np.mean(C[h,lo])),3), "min",round(float(np.min(C[h,lo])),3),"max",round(float(np.max(C[h,lo])),3))
print("cos",d["common_mode"]["cosine_eigvec1_vs_mean_residual"])
print("pass",d["pass_distribution"]["mean_19"],d["pass_distribution"]["min_19"],d["pass_distribution"]["max_19"],d["pass_distribution"]["mean_3_highpt"])
print("diff",d["fisher_projection"]["max_abs_diff_vs_anchor_rel"])
