import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
lo,hi,w = af.WINDOWS['jpsi']
x = af.bin_centers(lo,hi,w); x0=x.mean()
cb = af.CrystalBall(1.5,5.0,af.MASSES['jpsi'])
bkg = af.ExponentialBackground(x0)
mu,sig,A,b0,L = 3.0912,0.030,300.,50.,1.0
kw=dict(alpha=1.5,n=5.0,background='exponential',sigma_bounds=(0.002,0.05))
for scale in (1,10,100):
    model = scale*(A*cb(x,mu,sig)+bkg(x,b0,L))
    rng=np.random.default_rng(20261108)
    c = rng.poisson(model).astype(float)
    p=af.fit_poisson_data(c,'jpsi',**kw); q=af.fit_weighted_sim(c,c,'jpsi',**kw)
    dm = q.params[1]-p.params[1]; ds = q.params[2]-p.params[2]
    em = np.hypot(p.errors[1],q.errors[1]); es = np.hypot(p.errors[2],q.errors[2])
    print('scale',scale,'total',int(c.sum()),'dmu/sig %.3f dsigma/sig %.3f' % (dm/em, ds/es), 'sigs %.2e %.2e' % (p.params[2],q.params[2]))
print()
for seed in (20261108,20261109,20261107):
    model = A*cb(x,mu,sig)+bkg(x,b0,L)
    rng=np.random.default_rng(seed)
    c = rng.poisson(model).astype(float)
    p=af.fit_poisson_data(c,'jpsi',**kw); q=af.fit_weighted_sim(c,c,'jpsi',**kw)
    dm = q.params[1]-p.params[1]; ds = q.params[2]-p.params[2]
    em = np.hypot(p.errors[1],q.errors[1]); es = np.hypot(p.errors[2],q.errors[2])
    print('seed',seed,'dmu/sig %.3f dsigma/sig %.3f' % (dm/em, ds/es))