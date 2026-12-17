import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
def toy(seed, A=700., b0=10., L=100., mu=91.19, sig=1.2, fr=None, sigma0=1.0):
    lo,hi,w = af.WINDOWS['z']
    x = af.bin_centers(lo,hi,w); x0=x.mean()
    v = af.VoigtFixedWidth(0.5*af.NATURAL_WIDTH['z'])
    m = A*v(x,mu,sig) + af.ExponentialBackground(x0)(x,b0,L)
    rng=np.random.default_rng(seed)
    c = rng.poisson(m).astype(float)
    kw=dict(background='exponential',sigma_bounds=(0.05,15.0),sigma0=sigma0,fit_range=fr)
    p=af.fit_poisson_data(c,'z',**kw); q=af.fit_weighted_sim(c,c,'z',**kw)
    em=np.hypot(p.errors[1],q.errors[1]); es=np.hypot(p.errors[2],q.errors[2])
    return int(c.sum()), (q.params[1]-p.params[1])/em, (q.params[2]-p.params[2])/es, p.params[2], q.params[2], p.errors[2]
for k in (1.0,2.0):
  for s in (20261108,20261109,20261110):
    print('k',k,'seed',s,'total %d dmu/sig %.3f dsig/sig %.3f sig %.4f/%.4f err %.1e' % toy(s,A=700.*k,b0=10.*k))