import json, numpy as np
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
c=a['cells'][0]
for k in ('ieta','ipt','w_analytic_MeV','w_npz_MeV','G_a0','G_b','G_eta','G_phi','J_analytic','J_npz','J_seed_median','err_meas_pct','sigma_meas_MeV','n_data'):
    print(k, c.get(k))
print()
print('meta:', json.dumps({k:v for k,v in a['meta'].items() if not isinstance(v,(list,dict))}, indent=1)[:1500])
print()
print('fisher keys', list(a['fisher'].keys()))
f=a['fisher'].get('analytic_theta0',{})
print('fisher analytic_theta0', json.dumps(f, indent=1)[:1200])
