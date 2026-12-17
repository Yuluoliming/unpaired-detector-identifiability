import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
def toy(region, A, b0, L, mu, sig, seed, sigma0):
    lo,hi,w = af.WINDOWS[region]
    x = af.bin_centers(lo,hi,w); x0=x.mean()
    cb = af.CrystalBall(1.5,5.0,af.MASSES[region])
    m = A*cb(x,mu,sig) + af.ExponentialBackground(x0)(x,b0,L)
    rng=np.random.default_rng(seed)
    c = rng.poisson(m).astype(float)
    kw=dict(alpha=1.5,n=5.0,background='exponential',sigma_bounds=(0.002,0.05),sigma0=sigma0)
    p=af.fit_poisson_data(c,region,**kw); q=af.fit_weighted_sim(c,c,region,**kw)
    dm=q.params[1]-p.params[1]; ds=q.params[2]-p.params[2]
    em=np.hypot(p.errors[1],q.errors[1]); es=np.hypot(p.errors[2],q.errors[2])
    return int(c.sum()), dm/em, ds/es, p.params[2], q.params[2], p.converged, q.converged
for seed in (20261108,20261109,20261110,20261111,20261112):
    print('jpsi seed',seed, toy('jpsi',300.,50.,1.0,3.0912,0.030,seed,0.03))
print()
for seed in (20261108,20261109,20261110,20261111,20261112):
    print('psi2s seed',seed, toy('psi2s',1500.,40.,0.8,3.6861,0.008,seed,0.008))