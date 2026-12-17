import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
lo,hi,w = af.WINDOWS['jpsi']
x = af.bin_centers(lo,hi,w); x0=x.mean()
cb = af.CrystalBall(1.5,5.0,af.MASSES['jpsi'])
mu,sig,A,b0,L = 3.0912,0.030,300.,50.,1.0
bkg = af.ExponentialBackground(x0)
model = A*cb(x,mu,sig)+bkg(x,b0,L)
rng=np.random.default_rng(20261108)
c = rng.poisson(model).astype(float)
print('total',int(c.sum()))
kw=dict(alpha=1.5,n=5.0,background='exponential',sigma_bounds=(0.002,0.05))
p=af.fit_poisson_data(c,'jpsi',**kw)
q=af.fit_weighted_sim(c,c,'jpsi',**kw)
for n,r in (('poi',p),('pea',q)):
    print(n,'conv',r.converged,'params',r.params,'errs',r.errors,'chi2ndf',r.chi2_ndf,'scale',r.extra.get('weight_scale'))