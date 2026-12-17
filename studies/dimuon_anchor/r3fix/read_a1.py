
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json"))
fa=d["fisher_analytic"]
print(list(fa.keys()))
print(json.dumps({k:fa[k] for k in fa if k not in ("condition_numbers","equivalent_param_jitter","fisher_marginal_stat_theta0","jitter_over_stat")},indent=1)[:2500])
print("cond", json.dumps(fa.get("condition_numbers"),indent=1))
print("marg", json.dumps(fa.get("fisher_marginal_stat_theta0"),indent=1))
print("jit", json.dumps(fa.get("equivalent_param_jitter_theta0_pct"),indent=1) if "equivalent_param_jitter_theta0_pct" in fa else "n/a")
print("jitter_over_stat", json.dumps(fa.get("jitter_over_stat"),indent=1))
print("corr_spectrum", json.dumps(d.get("corr_spectrum"),indent=1)[:800])
print("subspace_null", json.dumps(d.get("subspace_null"),indent=1)[:800])
