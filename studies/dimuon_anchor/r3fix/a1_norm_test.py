import json, numpy as np
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cells=a['cells']; M0=3096.9
th=np.array([0.009,3.3e-4,3.0e-4,1e-4])
J=np.array([c['J_analytic'] for c in cells])
w=np.array([c['w_analytic_MeV'] for c in cells])
G=np.array([[c['G_a0'],c['G_b'],c['G_eta'],c['G_phi']] for c in cells])
err=np.array([c['err_meas_pct'] for c in cells])/100
use=np.array([c['usable'] for c in cells])
print('usable', use.sum(), [(c['ieta'],c['ipt']) for c in cells if not c['usable']])
w2=(G*th*th).sum(1)
cands={}
cands['A_Jth_wMeV']=J*th/w[:,None]
cands['B_Jth_wGeV']=J*th/(w[:,None]/1000)
cands['C_Gth2_w2']=G*th*th/w2[:,None]
cands['D_Jth']=J*th
def stats(Jn, err, use):
    A=Jn[use]; s=err[use]
    F=A.T@np.diag(1/s**2)@A
    ev=np.linalg.eigvalsh(F)
    marg=np.sqrt(np.diag(np.linalg.inv(F)))
    pct=100*marg/th
    return dict(cond=ev[-1]/ev[0], marg_pct=pct, condJ=np.linalg.cond(A))
for k,Jn in cands.items():
    r=stats(Jn,err,use)
    print(k, 'condF %.1f condJ %.1f'%(r['cond'],r['condJ']), 'marg%%', np.round(r['marg_pct'],4))
print('target: cond_Jn 2994.15 cond_F 4653.91 marg 0.168945/1.655640/40.086372/392.537234')
print()
print('G row0', G[0], 'w2', w2[0], 'w', w[0], 'sqrt(M0^2*w2)', M0*np.sqrt(w2[0]))
