import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_reconcile.json'))
m=d['npz_failure_mechanism']
print('sign', m['npz_sign_counts'])
print('absratio', {k:round(v,4) for k,v in m['npz_abs_over_analytic_median'].items()})
print('fd noise', m['fd_noise_8seeds'], m['fd_mean_over_analytic'])
print('disc', json.dumps(d['discrepancy'], indent=1)[:1200])
print('rec', d['recommended']['values_theta0_pct'])
