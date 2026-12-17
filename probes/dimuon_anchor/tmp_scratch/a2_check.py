import json,numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cs=[c for c in d['cells'] if c['usable']]
J=np.array([c['J_analytic'] for c in cs],float)
w=np.array([c['w_analytic_MeV'] for c in cs],float)/1000
err=np.array([c['err_meas_pct'] for c in cs],float)/100
A=J/(err*w)[:,None]
ev=np.linalg.eigvalsh(A.T@A)
print(len(cs),1/np.sqrt(ev[0]),ev)
print('floor',4.089211337465398e-4)
