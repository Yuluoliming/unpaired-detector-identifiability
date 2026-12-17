import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
def toy(seed, A, b0, L=100., mu=91.19, sig=1.2, stat='pearson'):
    lo,hi,w = af.WINDOWS['z']
    x = af.bin_centers(lo,hi,w); x0=x.mean()
    v = af.VoigtFixedWidth(0.5*af.NATURAL_WIDTH['z'])
    m = A*v(x,mu,sig) + af.ExponentialBackground(x0)(x,b0,L)
    rng=np.random.default_rng(seed); c=rng.poisson(m).astype(float)
    q=af.fit_weighted_sim(c,c,'z',background='exponential',sigma0=1.0,statistic=stat)
    return q.params[2], q.errors[2]
for A in (3.22, 32.2, 322.):
  print('A',A)
  for s in (20261108,20261109,20261110):
    a=toy(s,A,10.*A/700.); b=toy(s,A,10.*A/700.,stat='neyman')
    print('  seed',s,'pearson sig %.4f (err %.4f) neyman sig %.4f (err %.4f)' % (a[0],a[1],b[0],b[1]))