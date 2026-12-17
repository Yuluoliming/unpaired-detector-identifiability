import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance.v1.json'))
f=d['fisher_projection']
for k in ('jacobian','fisher_condition','fisher_marginal_stat_theta0','equiv_param_jitter_pct_of_theta0','equivalent_param_jitter_theta0','jitter_over_stat','variance_fraction_in_response_subspace'):
    print(k, f.get(k))
print('worst16', {k:f['worst16'][k] for k in ('stat_err_pct','seed_sys_pct','seed_over_stat')})
z=__import__('numpy').load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_jacobian.npz')
print('npz keys', list(z.keys()))
print('npz widths[0:3]', z['widths'][:3])
print('npz J0', z['J'][0])
