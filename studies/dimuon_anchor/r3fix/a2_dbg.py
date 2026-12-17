import json, numpy as np
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
th=np.array(a['meta']['theta0']); thf=np.array(a['meta']['theta_fitted'])
cells=a['cells']
J=np.array([c['J_analytic'] for c in cells]); w=np.array([c['w_analytic_MeV'] for c in cells])/1000.0
err=np.array([c['err_meas_pct'] for c in cells])/100.0
E=J*th/w[:,None]
print('E row0', E[0], 'sum', E.sum(1)[:3])
G=np.array([[c['G_a0'],c['G_b'],c['G_eta'],c['G_phi']] for c in cells])
EG=G*th**2; EG=EG/EG.sum(1,keepdims=True)
print('max E vs EG', np.abs(E-EG).max())
print('errs', err.round(5))
print('usable flags', [c['usable'] for c in cells])

def mg(E, rel):
    A=E/rel[:,None]; F=A.T@A; P=np.linalg.pinv(F)
    return 100*np.sqrt(np.maximum(np.diag(P),0)), np.linalg.eigvalsh(F)

m19 = err<1e-2
print('mask count', m19.sum())
print('from J 19 measured', mg(E[m19], err[m19])[0])
print('from EG 19 measured', mg(EG[m19], err[m19])[0])
print('json subset value', a['fisher_subsets']['analytic_theta0|19_usable|measured']['marginal_pct'])
print('json measured', a['fisher']['analytic_theta0']['measured']['marginal_pct'])
print('eig 19', mg(E[m19], err[m19])[1])
print('condF', mg(E[m19], err[m19])[1][-1]/mg(E[m19], err[m19])[1][0])
