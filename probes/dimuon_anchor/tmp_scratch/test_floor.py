import json, numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cells=[c for c in d['cells'] if c['usable']]
J=np.array([c['J_analytic'] for c in cells]); w=np.array([c['w_analytic_MeV'] for c in cells])
th=np.array(d['meta']['theta0']); err=np.array([c['err_meas_pct']/100 for c in cells])
Jn=J*th/w[:,None]
A=Jn/err[:,None]; F=A.T@A
ev=np.linalg.eigvalsh(F)
print('ev',ev,'1/sqrt',1/np.sqrt(ev[0]),'100/sqrt',100/np.sqrt(ev[0]))
print('best4',4.6232987436932904e-4)
