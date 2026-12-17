import json, numpy as np
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
c=a['cells'][0]
print('cell0 keys:', list(c.keys()))
print('G', [c['G_a0'],c['G_b'],c['G_eta'],c['G_phi']])
print('J_analytic', c['J_analytic'])
print('J_npz', c['J_npz'])
print('w_a/w_npz', c['w_analytic_MeV'], c['w_npz_MeV'])
print('fd_noise', json.dumps(a.get('fd_noise'))[:800])
print('comparison keys', list(a['comparison'].keys()) if isinstance(a['comparison'],dict) else type(a['comparison']))
print('fisher keys', list(a['fisher'].keys()))
print('num_npz flat_0.01', a['fisher']['num_npz']['flat_0.01']['marginal_pct'] if 'flat_0.01' in a['fisher']['num_npz'] else list(a['fisher']['num_npz'].keys()))
print('analytic_theta0 keys', list(a['fisher']['analytic_theta0'].keys()))
