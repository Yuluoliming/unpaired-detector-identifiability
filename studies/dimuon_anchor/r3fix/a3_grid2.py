
import json, numpy as np
R='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'
z=np.load(R+'fisher_jacobian.npz'); J=z['J']; w=z['widths']; cells=z['cells'].astype(int)
a=json.load(open(R+'analytic_jacobian.json'))
th=np.array([0.009,3.3e-4,3e-4,1e-4])
summ=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))['regions']['jpsi']
idx={}
for s in summ['slices']:
    ie=[0,.6,1.2,1.8].index(s['abseta'][0]); ip=[3.5,5,8,15,40].index(s['apt'][0]); idx[(ie,ip)]=s
err=np.array([idx[(int(c[0]),int(c[1]))]['fit']['sigma_err']/idx[(int(c[0]),int(c[1]))]['fit']['sigma'] if idx[(int(c[0]),int(c[1]))]['usable'] else 1e9 for c in cells])
def cond(A): 
    s=np.linalg.svd(A,compute_uv=False); return float(s[0]/s[-1])
for sel_nm,sel in (('20',np.ones(20,bool)),('19',err<1e8)):
    e=err[sel]
    print(sel_nm,'loglog flat1%',cond((J*th/w[:,None])[sel]))
    print(sel_nm,'loglog measured',cond((J*th/w[:,None])[sel]/e[:,None]))
    print(sel_nm,'loglog measured19 only',cond((J*th/w[:,None])[sel]/e[:,None]) if sel_nm=='19' else '')
    print(sel_nm,'colscaled measured',cond((J*th)[sel]/e[:,None]))
    print(sel_nm,'colscaled measured(w)',cond(((J*th/w[:,None])[sel]/e[:,None])*w[sel][:,None]))
print('npz measured 20 with 0.445', cond((J*th/w[:,None])/np.where(err<1e8,err,0.445)[:,None]))
print('npz colscaled meas 20 0.445', cond((J*th)/np.where(err<1e8,err,0.445)[:,None]))
print('npz colscaled meas 20 flat1% for bad', cond((J*th)/np.where(err<1e8,err,0.01)[:,None]))
print('npz colscaled meas 19', cond((J*th)[err<1e8]/err[err<1e8][:,None]))
print('analytic colscaled meas 19', cond((np.array([c['J_analytic'] for c in a['cells']])*th)[err<1e8]/err[err<1e8][:,None]))

