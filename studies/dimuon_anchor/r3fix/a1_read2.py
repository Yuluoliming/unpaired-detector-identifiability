import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.json'))
fa=d['fisher_analytic']; fn=d['fisher_npz']
print('marg_a_pct', [round(100*x,4) for x in fa['fisher_marginal_stat_theta0']])
print('marg_n_pct', [round(100*x,4) for x in fn['fisher_marginal_stat_theta0']])
print('jitter_a_pct', [round(x,3) for x in fa['equivalent_param_jitter_pct_of_theta0']])
print('jitter_n_pct', [round(x,3) for x in fn['equivalent_param_jitter_pct_of_theta0']])
print('worst12_a', {k:fa['worst12_training_cells'][k] for k in ('stat_err_pct','seed_sys_pct','seed_over_stat')})
print('var_in_sub_a', fa['variance_fraction_in_response_subspace'], 'npz', fn['variance_fraction_in_response_subspace'])
print('corr_spec', {k:d['corr_spectrum'][k] for k in ('lambda1_fraction','lambda2_fraction','participation_ratio','offdiag_mean','fraction_positive_offdiag')})
print('cov_lam1', d['covariance']['eigenvalue_fraction'][0], 'PR', d['covariance']['participation_ratio'])
