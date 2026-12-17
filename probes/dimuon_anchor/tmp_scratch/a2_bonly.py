import json,itertools,numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cs=[c for c in d['cells'] if c['usable']]
J=np.array([c['J_analytic'] for c in cs],float)
w=np.array([c['w_analytic_MeV'] for c in cs],float)/1000
err=np.array([c['err_meas_pct'] for c in cs],float)/100
A=J/(err*w)[:,None]
# b-only: maximize F_bb, i.e. minimize b conditional sigma = 1/sqrt(F_bb)
best=[]
for idx in itertools.combinations(range(19),4):
 F=A[list(idx)].T@A[list(idx)]
 best.append((1/np.sqrt(F[1,1]),idx))
best.sort(key=lambda t:t[0])
for val,idx in best[:3]:
 print(val,round(val*100,3),'pct',[(cs[i]['ieta'],cs[i]['ipt']) for i in idx])
