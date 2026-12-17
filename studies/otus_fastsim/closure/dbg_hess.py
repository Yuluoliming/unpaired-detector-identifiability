import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af

def scaled_errors(func,p,step=1e-3):
    p=np.asarray(p,float); n=p.size
    s=np.maximum(np.abs(p),1e-8)
    def g(q): return float(func(q*s))
    q=p/s; f0=g(q)
    h=np.full(n,step)
    H=np.zeros((n,n))
    for i in range(n):
        ei=np.zeros(n); ei[i]=h[i]
        H[i,i]=(g(q+ei)-2*f0+g(q-ei))/(h[i]*h[i])
        for j in range(i+1,n):
            ej=np.zeros(n); ej[j]=h[j]
            H[i,j]=H[j,i]=(g(q+ei+ej)-g(q+ei-ej)-g(q-ei+ej)+g(q-ei-ej))/(4*h[i]*h[j])
    try:
        cov=np.linalg.inv(H); d=np.diag(cov)
        print('   scaled H cond', np.linalg.cond(H), 'diag', d)
        if np.any(d<0) or not np.all(np.isfinite(d)): raise np.linalg.LinAlgError
        return np.sqrt(d)*s
    except np.linalg.LinAlgError:
        return np.full(n,np.nan)

lo,hi,w = af.WINDOWS['psi2s']
x = af.bin_centers(lo,hi,w)
cb = af.CrystalBall(1.5,5.0,af.MASSES['psi2s'])
mu,sig,amp = af.MASSES['psi2s'],0.008,4.5e3
x0=x.mean(); d=x-x0
for b0,b1,b2 in ((100.,100.,500.),(20.,0.,0.)):
    model = amp*cb(x,mu,sig)+b0+b1*d+b2*d*d
    rng = np.random.default_rng(20261108)
    c = rng.poisson(model).astype(float)
    kw = dict(alpha=1.5,n=5.0,fit_range=(3.55,3.82),sigma_bounds=(0.002,0.05))
    for label,fn in (('poisson',lambda: af.fit_poisson_data(c,'psi2s',**kw)),('pearson',lambda: af.fit_weighted_sim(c,c,'psi2s',**kw))):
        r=fn()
        print(label,'default err',r.errors)
        print(label,'refit p and scaled err'); 
    # recompute via scaled hessian using public objective impossible; approximate by refitting with tiny steps? skip