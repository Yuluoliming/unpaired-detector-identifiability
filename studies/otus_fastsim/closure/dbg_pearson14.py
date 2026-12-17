import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from otus_fastsim.anchors import fit as af
def build(A,b0,L,mu,sig,fr):
    lo,hi,w = af.WINDOWS['jpsi']; x=af.bin_centers(lo,hi,w); x0=x.mean()
    cb=af.CrystalBall(1.5,5.0,af.MASSES['jpsi'])
    m=A*cb(x,mu,sig)+af.ExponentialBackground(x0)(x,b0,L)
    return x,x0,m
def model_factory(x,x0):
    cb=af.CrystalBall(1.5,5.0,af.MASSES['jpsi']); eb=af.ExponentialBackground(x0)
    def f(p): return p[0]*cb(x,p[1],p[2])+eb(x,p[3],p[4])
    return f
def run(A,b0,seed,fr,sigma0=0.03):
    x,x0,m=build(A,b0,1.0,3.0912,0.030,fr)
    rng=np.random.default_rng(seed); c=rng.poisson(m).astype(float)
    kw=dict(alpha=1.5,n=5.0,background='exponential',sigma_bounds=(0.002,0.05),sigma0=sigma0,fit_range=fr)
    p=af.fit_poisson_data(c,'jpsi',**kw); q=af.fit_weighted_sim(c,c,'jpsi',**kw)
    lo,hi,w=af.WINDOWS['jpsi']; xx=af.bin_centers(lo,hi,w); mask=(xx>=fr[0])&(xx<fr[1])
    mf=model_factory(xx[mask],xx.mean()); yy=c[mask]; vv=c[mask]
    dev=lambda th: af.poisson_deviance(yy,np.maximum(mf(th),1e-12))
    pear=lambda th: af.pearson_chi2(yy,mf(th),1.0,sumw2=vv)
    print('seed',seed,'total',int(c.sum()))
    print('  params P',np.round(p.params,5),'Q',np.round(q.params,5))
    print('  dev@P %.6f dev@Q %.6f | pearson@P %.4f pearson@Q %.4f' % (dev(p.params),dev(q.params),pear(p.params),pear(q.params)))
    print('  dmu/err %.3f dsig/err %.3f' % ((q.params[1]-p.params[1])/np.hypot(p.errors[1],q.errors[1]),(q.params[2]-p.params[2])/np.hypot(p.errors[2],q.errors[2])))
run(300.,50.,20261108,(2.95,3.25))
run(665.,10.,20261109,(2.95,3.25))