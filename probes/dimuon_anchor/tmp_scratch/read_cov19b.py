
import json
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
d=json.loads((R/"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json").read_text())
c=d["covariance"]
for k in ["n_cells","n_seeds","dof","eigenvalues","eigenvalue_fraction","participation_ratio","rank_95pct","condition_number","trace","mean_variance_per_cell","rms_log_ratio_pct","corr_min_offdiag","corr_max_offdiag","corr_mean_offdiag","corr_fraction_positive","n_pairs"]:
    print("cov",k,"=",c[k])
print("common",json.dumps(d["common_mode"],indent=1))
print("highpt",json.dumps(d["highpt_seed_scatter"],indent=1)[:1800])
print("pass",json.dumps(d["pass_distribution"],indent=1))
print("fisher")
f=d["fisher_projection"]
print(json.dumps({k:f[k] for k in ["error_source","max_abs_diff_vs_anchor_rel","theta0"]},indent=1))
for k in ["worst19","best19","worst16_baseline","best16_baseline","worst19_restricted_to_16"]:
    print(k,json.dumps(f[k],indent=1)[:1200])
