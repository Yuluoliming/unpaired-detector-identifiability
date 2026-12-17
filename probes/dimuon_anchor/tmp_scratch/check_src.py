import json
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_prior_resolution.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json']:
 d=json.load(open(p,encoding='utf-8'))
 print('##',p)
 if 'runs' in d:
  for i,r in enumerate(d['runs']): print(i,{k:r.get(k) for k in ['n_pass','n_bins','rho','amplitude_pct']})
