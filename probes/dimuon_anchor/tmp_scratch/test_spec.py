import json, numpy as np
def spectrum(J,w,rel,th):
    E=J*th/w[:,None]
    F=np.einsum('ni,nj->ij',E/rel[:,None],E/rel[:,None])
    ev,V=np.linalg.eigh(F)
    sig=1/np.sqrt(ev)
    return ev,V,sig
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
th=np.array(d['meta']['theta0'],float) if 'theta0' in d.get('meta',{}) else np.array([0.009,3.3e-4,3e-4,1e-4])
print('theta from meta?',d.get('meta',{}).keys())
cells=[c for c in d['cells'] if c['usable']]
J=np.array([c['J_analytic'] for c in cells],float)
w=np.array([c['w_analytic_MeV'] for c in cells],float)/1000
rel=np.array([c['err_meas_pct'] for c in cells],float)/100
ev,V,sig=spectrum(J,w,rel,th)
names=['a0','b','s_eta','s_phi']
print('ev',ev)
print('sig theta0',sig)
print('ratio',sig[-1]/sig[0], 'sqrt cond',np.sqrt(ev.max()/ev.min()))
for idx,label in [(0,'weakest'),(-1,'strongest')]:
    comp=V[:,idx]**2
    print(label,'signed',dict(zip(names,V[:,idx])))
    print(label,'pct',{n:float(100*x) for n,x in zip(names,comp)}, 'sum',comp.sum())
# numeric overlay
n=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/numeric_jacobian_fixed.json'))
nc=[c for c in n['cells'] if c.get('usable')]
J2=np.array([c['J_mean'] for c in nc],float)
w2=np.array([c['w0_MeV_mean'] for c in nc],float)/1000
rel2=np.array([c['err_meas_pct'] for c in nc],float)/100
ev2,V2,sig2=spectrum(J2,w2,rel2,th)
print('numeric ev',ev2,'sig',sig2,'ratio',sig2[-1]/sig2[0])
for idx,label in [(0,'weakest'),(-1,'strongest')]:
    comp=V2[:,idx]**2
    print('num',label,{n:float(100*x) for n,x in zip(names,comp)})
