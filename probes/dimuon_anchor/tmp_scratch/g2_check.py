
import json,numpy as np
a=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
th=np.array(a['meta']['theta0'])
for key in ('J_analytic','J_analytic_truth','J_fitted'):
  J=np.array([c[key] for c in a['cells']])
  w=np.array([c['w_analytic_MeV'] if key!='J_fitted' else c['w_fitted_MeV'] for c in a['cells']])/1000.
  rel=np.array([c['err_meas_pct']/100 for c in a['cells']])
  use=np.array([c['usable'] for c in a['cells']])
  F=np.einsum('ni,nj->ij', J[use]/(rel[use]*w[use])[:,None], J[use]/(rel[use]*w[use])[:,None])
  cov=np.linalg.inv(F)
  marg=np.sqrt(np.diag(cov))/th*100
  print(key, marg)
print('stored conditional',a['fisher']['measured']['conditional_pct'])
print('stored marginal',a['fisher']['measured']['marginal_pct'])
print('theta0',th)
