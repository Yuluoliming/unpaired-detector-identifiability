import json, numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cells=[c for c in d['cells'] if c['usable']]
J=np.array([c['J_analytic'] for c in cells]); w=np.array([c['w_analytic_MeV'] for c in cells])/1000
th=np.array(d['meta']['theta0']); err=np.array([c['err_meas_pct']/100 for c in cells])
A=J/(err*w)[:,None]; F=A.T@A; ev=np.linalg.eigvalsh(F)
print('abs ev',ev,'1/sqrt',1/np.sqrt(ev[0]))
# Jn with w in MeV vs GeV doesn't matter; maybe Jn defined J/w?
Jn=J/w[:,None]*th
A=Jn/err[:,None]; ev2=np.linalg.eigvalsh(A.T@A); print(ev2,1/np.sqrt(ev2[0]))
