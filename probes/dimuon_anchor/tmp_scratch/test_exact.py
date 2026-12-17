import json, numpy as np, time
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cells=[c for c in d['cells'] if c['usable']]
J=np.array([c['J_analytic'] for c in cells],float)
w=np.array([c['w_analytic_MeV'] for c in cells],float)/1000.0
rel=np.array([c['err_meas_pct'] for c in cells],float)/100.0
A=[]
for j,ww,r in zip(J,w,rel):
    v=j/ww/r
    A.append(np.outer(v,v))
A=np.array(A)
F=A.sum(0)
ev=np.linalg.eigvalsh(F)
print('floor',1/np.sqrt(ev.min()), 'eig', ev)
for k in [4,5]:
    from itertools import combinations
    vals=[]
    for combo in combinations(range(19),k):
        Fk=A[list(combo)].sum(0)
        vals.append(1/np.sqrt(np.linalg.eigvalsh(Fk)[0]))
    vals=np.array(vals)
    print(k, len(vals), 'min', vals.min(), 'median', np.median(vals), 'ratios', vals.min()/(1/np.sqrt(ev.min())), np.median(vals)/(1/np.sqrt(ev.min())))
