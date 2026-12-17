import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
lo,hi,w = af.WINDOWS['psi2s']
x = af.bin_centers(lo,hi,w)
cb = af.CrystalBall(1.5,5.0,af.MASSES['psi2s'])
mu,sig,amp = af.MASSES['psi2s'],0.008,4.5e3
model = amp*cb(x,mu,sig)+20.0
rng = np.random.default_rng(20261108)
c = rng.poisson(model).astype(float)
print('total counts', c.sum())
kw = dict(alpha=1.5,n=5.0,fit_range=(3.55,3.82),sigma_bounds=(0.002,0.05))
p = af.fit_poisson_data(c,'psi2s',**kw)
q = af.fit_weighted_sim(c,c,'psi2s',**kw)
for name,r in (('poisson',p),('pearson',q)):
    print(name,'conv',r.converged,'params',r.params,'errors',r.errors,'chi2ndf',r.chi2_ndf,'obj',r.objective,'at_bound',r.at_bound,'scale',r.extra.get('weight_scale'))