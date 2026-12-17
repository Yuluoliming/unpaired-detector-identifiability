
import json
from pathlib import Path
ROOT=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((ROOT/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json").read_text())
print(json.dumps(d["fisher_analytic"]["worst16"],indent=1))
print("worst12",json.dumps(d["fisher_analytic"]["worst12_training_cells"],indent=1))
print("eig",d["covariance"]["eigenvalue_fraction"][:3],d["covariance"]["participation_ratio"],d["common_mode"]["lambda1_fraction"],d["common_mode"]["all_correlations_positive"])
print("pass",d["pass_distribution"]["mean"],d["pass_distribution"]["min"],d["pass_distribution"]["max"])
print("jpsi pass mean",d["pass_distribution"]["mean_fraction"])
