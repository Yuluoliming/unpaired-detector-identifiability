import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json"))
for k,v in d['fisher5'].items():
    print(k, 'a0_marg', v.get('a0_marg_pct_rho_fixed'), 'free', v.get('free_rho',{}).get('marginals_pct_v'), 'fixed_rho' in v)
print(json.dumps(d['profile']['theta0'],indent=1)[:500])
