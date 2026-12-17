import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
lo,hi,w = af.WINDOWS['psi2s']
x = af.bin_centers(lo,hi,w); x0=x.mean(); d=x-x0
cb = af.CrystalBall(1.5,5.0,af.MASSES['psi2s'])
mu,sig,amp=af.MASSES['psi2s'],0.008,1.0e3
model = amp*cb(x,mu,sig)+500.+3000.*d*d
kw = dict(alpha=1.5,n=5.0,sigma_bounds=(0.002,0.05))
r = af.fit_poisson_data(model,'psi2s',**kw)
print('fit params',r.params,'obj',r.objective,'conv',r.converged,r.extra['message'])
truth_p = np.array([amp,mu,sig,500.,0.,3000.])
print('truth objective via poisson_deviance', af.poisson_deviance(model, af.QuadraticBackground(x0)(x,500.,0.,3000.)+amp*cb(x,mu,sig)))
print('resid max', np.max(np.abs(model - (af.QuadraticBackground(x0)(x,r.params[3],r.params[4],r.params[5])+r.params[0]*cb(x,r.params[1],r.params[2])))))