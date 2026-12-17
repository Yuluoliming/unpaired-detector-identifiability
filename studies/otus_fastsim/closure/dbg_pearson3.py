import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
lo,hi,w = af.WINDOWS['psi2s']
x = af.bin_centers(lo,hi,w)
cb = af.CrystalBall(1.5,5.0,af.MASSES['psi2s'])
mu,sig = af.MASSES['psi2s'],0.008
x0=x.mean(); d=x-x0
for amp,b0,b2,fr in ((1.0e3,500.,3000.,None),(1.5e3,500.,3000.,None),(1.0e3,200.,1000.,None),(4.5e3,20.,0.,(3.55,3.82))):
    model = amp*cb(x,mu,sig)+b0+b2*d*d
    rng = np.random.default_rng(20261108)
    c = rng.poisson(model).astype(float)
    kw = dict(alpha=1.5,n=5.0,sigma_bounds=(0.002,0.05))
    if fr: kw['fit_range']=fr
    p = af.fit_poisson_data(c,'psi2s',**kw)
    q = af.fit_weighted_sim(c,c,'psi2s',**kw)
    print('amp',amp,'b0',b0,'b2',b2,'fr',fr,'total',int(c.sum()))
    print('   poi conv',p.converged,'mu/sig',p.params[1:3],'err',p.errors[1:3])
    print('   pea conv',q.converged,'mu/sig',q.params[1:3],'err',q.errors[1:3],'r',q.extra['weight_scale'])