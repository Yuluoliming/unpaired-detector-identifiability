
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json"))
fa=d["fisher_analytic"]
for k in ("worst16","best16","worst20_truncated_to_16","worst12_training_cells"):
    b=fa[k]
    print(k, {x:b[x] for x in b if x in ("stat_err_pct","seed_sys_pct","seed_over_stat","fisher_condition")})
print("marg", fa["fisher_marginal_stat_theta0"])
print("jitter pct", fa["equivalent_param_jitter_pct_of_theta0"])
f2=d["fisher_npz"]
print("npz worst16", {x:f2["worst16"][x] for x in ("stat_err_pct","seed_sys_pct","seed_over_stat")})
print("npz best16", {x:f2["best16"][x] for x in ("stat_err_pct","seed_sys_pct","seed_over_stat")})
print("npz worst20", f2["worst20_truncated_to_16"].get("seed_over_stat"), f2["worst20_truncated_to_16"].get("stat_err_pct"), f2["worst20_truncated_to_16"].get("seed_sys_pct"))
print("npz worst12", f2["worst12_training_cells"].get("seed_over_stat"))
