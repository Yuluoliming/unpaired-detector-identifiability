import sys; sys.path.insert(0,'src')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from scipy import optimize
from otus_fastsim.anchors import fit as af
def build(A,b0,L,mu,sig,fr):
    lo,hi,w = af.WINDOWS['jpsi']; x=af.bin_centers(lo,hi,w); x0=x.mean()
    cb=af.CrystalBall(1.5,5.0,af.MASSES['jpsi'])
    m=A*cb(x,mu,sig)+af.ExponentialBackground(x0)(x,b0,L)
    return x,x0,m
def fit_scaled(y,x,x0,scale,obj,fr_lo=None):
    cb=af.CrystalBall(1.5,5.0,af.MASSES['jpsi']); eb=af.ExponentialBackground(x0)
    def model(u):
        p=np.asarray(u)*scale
        return p[0]*cb(x,p[1],p[2])+eb(x,p[3],p[4])
    f=lambda u: obj(y,model(u))
    u0=np.array([y.sum()/ (scale[0])*1.0, 0.,0.,0.,0.])
    u0=np.array([1.0,0.0,0.0,0.0,0.0]); u0[1]=x[np.argmax(y)]/scale[1]; u0[2]=0.02/scale[2]; u0[3]=0.5; u0[4]=1.0
    bnds=[(0,None),(0,4),(0,4),(0,4),(0.05,20)]
    r=optimize.minimize(f,u0,method='L-BFGS-B',bounds=bnds,options={'maxiter':20000,'ftol':1e-15,'gtol':1e-12,'maxfun':200000})
    return r.x*scale, r.fun, r
def run(A,b0,seed,fr):
    x,x0,m=build(A,b0,1.0,3.0912,0.030,fr)
    rng=np.random.default_rng(seed); c=rng.poisson(m).astype(float)
    lo,hi,w=af.WINDOWS['jpsi']; xx=af.bin_centers(lo,hi,w); mask=(xx>=fr[0])&(xx<fr[1])
    yy=c[mask]; vv=c[mask]; xm=xx[mask]
    scale=np.array([max(yy.sum(),1.0), xm[np.argmax(yy)], 0.03, max(yy.sum()*0.05,1.0), 1.0])
    dev=lambda y,m_: af.poisson_deviance(y,np.maximum(m_,1e-12))
    pear=lambda y,m_: af.pearson_chi2(y,m_,1.0,sumw2=y)
    pP,fP,_=fit_scaled(yy,xm,x0,scale,dev); pE,fE,_=fit_scaled(yy,xm,x0,scale,pear)
    print('seed',seed,'dev %.6f pearson %.4f' % (fP,fE))
    print('  P',np.round(pP,5),' E',np.round(pE,5))
    print('  dmu %.2e dsigma %.2e  (sigP %.5f sigE %.5f)' % (pE[1]-pP[1], pE[2]-pP[2], pP[2], pE[2]))
run(300.,50.,20261108,(2.95,3.25))
run(300.,50.,20261109,(2.95,3.25))
run(665.,10.,20261109,(2.95,3.25))