import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json"))
print('fisher6', d['fisher6_fitted']['marginals_pct_v'], d['fisher6_fitted']['a0_marg_pct_rho_free'])
print('fisher5_fitted', d['fisher5_fitted_s_free_rho_fixed'])
print('theta_fitted', d['premise']['theta_fitted'])
