import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
lo,hi,w = af.WINDOWS['psi2s']
x = af.bin_centers(lo,hi,w)
cb = af.CrystalBall(1.5,5.0,af.MASSES['psi2s'])
mu,sig,amp = af.MASSES['psi2s'],0.008,4.5e3
x0 = x.mean(); d = x-x0
for b0,b1,b2 in ((100.,100.,500.),(200.,50.,200.),(20.,0.,0.)):
    model = amp*cb(x,mu,sig)+b0+b1*d+b2*d*d
    rng = np.random.default_rng(20261108)
    c = rng.poisson(model).astype(float)
    kw = dict(alpha=1.5,n=5.0,fit_range=(3.55,3.82),sigma_bounds=(0.002,0.05))
    p = af.fit_poisson_data(c,'psi2s',**kw)
    q = af.fit_weighted_sim(c,c,'psi2s',**kw)
    print('bkg',b0,b1,b2,'total',c.sum())
    print('  poisson err',p.errors,'conv',p.converged,'par',p.params[1:3])
    print('  pearson err',q.errors,'conv',q.converged,'par',q.params[1:3])