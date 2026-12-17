
import json, numpy as np
R='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'
z=np.load(R+'fisher_jacobian.npz'); J=z['J']; w=z['widths']; cells=z['cells'].astype(int)
th=np.array([0.009,3.3e-4,3e-4,1e-4])
summ=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))['regions']['jpsi']
idx={}
for s in summ['slices']:
    ie=[0,.6,1.2,1.8].index(s['abseta'][0]); ip=[3.5,5,8,15,40].index(s['apt'][0]); idx[(ie,ip)]=s
rel=np.array([idx[(int(c[0]),int(c[1]))]['fit']['sigma_err']/idx[(int(c[0]),int(c[1]))]['fit']['sigma'] if idx[(int(c[0]),int(c[1]))]['usable'] else 1e9 for c in cells])
sabs=np.array([idx[(int(c[0]),int(c[1]))]['fit']['sigma_err'] if idx[(int(c[0]),int(c[1]))]['usable'] else 1e9 for c in cells])  # MeV
def cond(A):
    s=np.linalg.svd(A,compute_uv=False); return float(s[0]/s[-1])
sel=np.ones(20,bool); s19=rel<1e8
rel19=rel[s19]; sabs19=sabs[s19]
Jn=(J*th/w[:,None])
variants={
 'Jtheta/rel':(J*th)/rel[:,None],
 'Jtheta/absMeV':(J*th)/sabs[:,None],
 'Jtheta/absMeV_19':((J*th)[s19])/sabs19[:,None],
 'Jn/rel_flat1pct_bad':Jn/np.where(rel<1e8,rel,0.01)[:,None],
 'Jn/rel_0.0043_bad':Jn/np.where(rel<1e8,rel,0.0043)[:,None],
 'Jtheta/(rel*w*1000)':(J*th)/((rel*w*1000)[:,None]),
 'Jtheta/sabs_model':(J*th)/((rel*w*1000)[:,None]),
 'Jtheta_19':(J*th)[s19],
 'Jtheta/rel_19':((J*th)[s19])/rel19[:,None],
 'Jtheta_19_absMeV':((J*th)[s19])/sabs19[:,None],
 'Jn*1000/rel':(Jn*1000)/rel[:,None],
 'Jn*w/rel':(Jn*w[:,None])/rel[:,None],
}
for k,A in variants.items(): print('%-26s'%k, '%.2f'%cond(A))

