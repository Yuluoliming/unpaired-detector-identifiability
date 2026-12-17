import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
lo,hi,w = af.WINDOWS['psi2s']
x = af.bin_centers(lo,hi,w)
cb = af.CrystalBall(1.5,5.0,af.MASSES['psi2s'])
mu,sig = af.MASSES['psi2s'],0.008
x0=x.mean(); d=x-x0
for amp,b0,b2 in ((1.0e3,500.,0.),(1.0e3,500.,3000.),(1.0e4,500.,3000.)):
    model = amp*cb(x,mu,sig)+b0+b2*d*d
    rng = np.random.default_rng(20261108)
    c = rng.poisson(model).astype(float)
    kw = dict(alpha=1.5,n=5.0,sigma_bounds=(0.002,0.05))
    p = af.fit_poisson_data(c,'psi2s',**kw)
    truth = af.fit_poisson_data(model,'psi2s',**kw)
    print('amp',amp,'b2',b2,'total',int(c.sum()))
    print('   sample fit mu/sig',p.params[1:3],'err',p.errors[1:3],'chi2ndf',p.chi2_ndf)
    print('   expected-data fit mu/sig',truth.params[1:3],'err',truth.errors[1:3],'chi2ndf',truth.chi2_ndf,'obj',truth.objective)