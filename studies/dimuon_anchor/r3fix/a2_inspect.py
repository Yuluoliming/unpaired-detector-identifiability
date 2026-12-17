import json, numpy as np
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
m=a['meta']
print('meta theta keys:', {k:v for k,v in m.items() if 'theta' in k.lower() or 'fit' in k.lower()})
inj=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_apT_eta.json'))
print('inj meta keys', list(inj['meta'].keys()))
print('inj meta theta0', inj['meta'].get('theta0'), 'fit', inj['meta'].get('fit'))
print('tables keys', list(inj['tables'].keys()))
for k in ('A_a0','A_b','A_s_eta','A_s_phi','A_mass'):
    arr=np.array(inj['tables'][k]); print(k, arr.shape, 'min %.4g max %.4g'%(np.nanmin(arr), np.nanmax(arr)))
print('cells0', inj['cells'][0])
print('fisher keys', list(inj['fisher'].keys()))
print('fisher marginal', inj['fisher'].get('marginal_sigma_fractional'), inj['fisher'].get('condition_number'))
