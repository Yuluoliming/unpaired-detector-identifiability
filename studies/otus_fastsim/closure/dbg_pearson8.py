import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
def toy(region, A, b0, L, mu, sig, seed=20261108, fit_range=None, alpha=1.5, n=5.0):
    lo,hi,w = af.WINDOWS[region]
    x = af.bin_centers(lo,hi,w); x0=x.mean()
    cb = af.CrystalBall(alpha,n,af.MASSES[region])
    m = A*cb(x,mu,sig) + af.ExponentialBackground(x0)(x,b0,L)
    rng=np.random.default_rng(seed)
    c = rng.poisson(m).astype(float)
    kw=dict(alpha=alpha,n=n,background='exponential',sigma_bounds=(0.002,0.05))
    if fit_range: kw['fit_range']=fit_range
    p=af.fit_poisson_data(c,region,**kw); q=af.fit_weighted_sim(c,c,region,**kw)
    dm=q.params[1]-p.params[1]; ds=q.params[2]-p.params[2]
    em=np.hypot(p.errors[1],q.errors[1]); es=np.hypot(p.errors[2],q.errors[2])
    print('%s A=%g b0=%g fr=%s total=%d dmu/sig=%.3f dsig/sig=%.3f sigs %.4f/%.4f errs %.1e/%.1e' % (region,A,b0,fit_range,int(c.sum()),dm/em,ds/es,p.params[2],q.params[2],em,es))
for A,b0 in ((600.,5.),(300.,50.),(150.,100.)):
    toy('jpsi',A,b0,1.0,3.0912,0.030)
print()
for A,b0 in ((600.,5.),(300.,50.)):
    toy('psi2s',A,b0,1.0,3.6861,0.008)
print()
for A,b0 in ((600.,5.),(300.,50.)):
    toy('jpsi',A,b0,1.0,3.0912,0.030,fit_range=(2.95,3.25))