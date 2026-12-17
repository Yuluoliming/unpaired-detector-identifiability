import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
def toy(seed, fr, A=300., b0=50., L=1.0, mu=3.0912, sig=0.030):
    lo,hi,w = af.WINDOWS['jpsi']
    x = af.bin_centers(lo,hi,w); x0=x.mean()
    cb = af.CrystalBall(1.5,5.0,af.MASSES['jpsi'])
    m = A*cb(x,mu,sig) + af.ExponentialBackground(x0)(x,b0,L)
    rng=np.random.default_rng(seed)
    c = rng.poisson(m).astype(float)
    kw=dict(alpha=1.5,n=5.0,background='exponential',sigma_bounds=(0.002,0.05),sigma0=0.03,fit_range=fr)
    p=af.fit_poisson_data(c,'jpsi',**kw); q=af.fit_weighted_sim(c,c,'jpsi',**kw)
    em=np.hypot(p.errors[1],q.errors[1]); es=np.hypot(p.errors[2],q.errors[2])
    return int(c.sum()), (q.params[1]-p.params[1])/em, (q.params[2]-p.params[2])/es, p.errors[2], q.errors[2]
for fr in ((2.95,3.25),(3.00,3.20),(3.05,3.15)):
    vals=[toy(s,fr) for s in (20261108,20261109,20261110,20261111,20261112)]
    print('fr',fr)
    for v in vals: print('   total %d dmu/sig %.3f dsig/sig %.3f err %.1e/%.1e' % v)