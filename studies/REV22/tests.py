import sys; sys.dont_write_bytecode=True
from common import *
rng=np.random.default_rng(12345)
print("edges: PT n=",len(PT),"first",PT[:3],"last",PT[-2:]," PRE n",len(PRE)," DP",DP," EH",EH)
# T1
x=np.linspace(-3,2,2001)
s0,n0,c=0.3,4.2,0.7
L=Lcurve(x,s0,n0,c)
eps=1e-7
print("T1a continuity at XL:", Lcurve(np.array([XL-eps]),s0,n0,c)-Lcurve(np.array([XL+eps]),s0,n0,c), "(expect ~0)")
dl=(Lcurve(np.array([XL+1e-6]),s0,n0,c)-Lcurve(np.array([XL]),s0,n0,c))/1e-6
dr=(Lcurve(np.array([XL]),s0,n0,c)-Lcurve(np.array([XL-1e-6]),s0,n0,c))/1e-6
print("T1b slope right/left at XL:",dl,dr,"expected",-(n0+c*XL))
xk=np.array([-1.5,-0.5,XL,0.0,0.7]);
xmk=np.maximum(xk,XL)
row=np.stack([np.ones(5),-xk,-(0.5*xmk**2+XL*np.minimum(xk-XL,0))],1)
fd=np.zeros((5,3)); p=np.array([s0,n0,c])
for k in range(3):
    pp=p.copy();pp[k]+=1e-6;pm=p.copy();pm[k]-=1e-6
    fd[:,k]=(Lcurve(xk,*pp)-Lcurve(xk,*pm))/2e-6
print("T1c max |row - finite diff|:",np.abs(row-fd).max(),"(expect <1e-6)")
# T2 fit: synthetic groups
ny=7;nlo=21;nhi=20;npt=20
ng=40000
ilo=rng.integers(7,21,ng); ihi=rng.integers(8,20,ng); iy=rng.integers(0,7,ng); xg=rng.uniform(-0.8,1.6,ng)
ipt=binof(30*np.exp(xg)*np.exp(rng.normal(0,0.05,ng)),PT,clip=False); B=rng.uniform(0.5,5,ng)*np.exp(-0.0*xg)
tpar=np.array([[0.2+0.05*j,4.5-0.2*j,0.8+0.1*j] for j in range(ny)])
te1=np.ones(nlo); te1[7:15]=np.linspace(0.3,1.0,8)**1.5
te2=np.ones(nhi); te2[8:15]=np.linspace(0.4,1.0,7)
def W_of(par,e1,e2):
    return B*np.exp(Lcurve(xg,par[iy,0],par[iy,1],par[iy,2]))*e1[ilo]*e2[ihi]
Wt=W_of(tpar,te1,te2)
Wt*=1e6/Wt.sum()*1.0
scale=1e6/W_of(tpar,te1,te2).sum()
def hist(W,noise):
    dlo=np.bincount(ilo,weights=W,minlength=nlo); dhi=np.bincount(ihi,weights=W,minlength=nhi)
    m=ipt>=0
    dpt=np.bincount(iy[m]*npt+ipt[m],weights=W[m],minlength=ny*npt)
    if noise:
        dlo=rng.poisson(dlo).astype(float); dhi=rng.poisson(dhi).astype(float); dpt=rng.poisson(dpt).astype(float)
    return dlo,dhi,dpt.reshape(ny,npt)
for noise in (False,True):
    dlo,dhi,dpt=hist(Wt,noise)
    vpt=np.maximum(dpt,1)
    par,e1,e2,passes,ch=fit_spectrum(ilo,ihi,ipt,iy,B,xg,dlo,dhi,dpt,vpt,maxpass=3000)
    print(f"T2 noise={noise}: passes={passes} change={ch:.2e}")
    # compare predictions per pt bin and shape
    Wf=W_of(par,e1,e2)
    m=ipt>=0
    mp=np.bincount(iy[m]*npt+ipt[m],weights=Wf[m],minlength=ny*npt).reshape(ny,npt)
    tp=np.bincount(iy[m]*npt+ipt[m],weights=Wt[m],minlength=ny*npt).reshape(ny,npt)
    val=dpt>300
    print("   max rel dev of predicted (y,pt) hist vs truth, on valid bins:", np.abs(mp[val]/tp[val]-1).max())
    print("   max abs dev n0:",np.abs(par[:,1]-tpar[:,1]).max()," c:",np.abs(par[:,2]-tpar[:,2]).max(),"(noisy: expect ~0.05-0.2 scatter)")
    f1=free1=(E_LO[1:]<=14)&(dlo>0)
    r1=(e1/te1)[f1]; print("   e1/te1 ratio spread (should be const, degenerate scale):", r1.min(), r1.max())
    f2=(E_HI[1:]<=20)&(dhi>0)
    r2=(e2/te2)[f2]; print("   e2/te2 ratio spread:", r2.min(), r2.max())
# T3 rake
n=300000
b1=rng.integers(0,21*20*9,n)%800; b2=rng.integers(0,104,n)
w0=rng.uniform(0.5,2,n)
f1=rng.uniform(0.5,2,21*20*9); f2=rng.uniform(0.6,1.6,104)
dat1=np.bincount(b1,weights=w0*f1[b1]*f2[b2],minlength=3780)
dat2=np.bincount(b2,weights=w0*f1[b1]*f2[b2],minlength=104)
T1,T2,rounds,move=rake(b1,b2,w0,dat1,dat2)
m1=np.bincount(b1,weights=w0*T1[b1]*T2[b2],minlength=3780)
m2=np.bincount(b2,weights=w0*T1[b1]*T2[b2],minlength=104)
fl=dat1>0
print(f"T3 rake: rounds={rounds} move={move:.1e} max rel |m1-g1|={np.abs(m1[fl]/dat1[fl]-1).max():.2e} max rel |m2-g2|={np.abs(m2/dat2-1).max():.2e}")
# T4 target masses
n=500; ms=np.sort(rng.uniform(2.5,2.95,n)); perm=rng.permutation(n); ms_f=ms[perm]
t=target_masses(ms_f, ms_f+0.4)
print("T4a target = mass + const: max dev", np.abs(t-(ms_f+0.4)).max(),"(expect ~1e-12)")
m=np.round(rng.uniform(2.5,2.95,n),2); p=rng.uniform(2.5,3,n)
t1=target_masses(m,p)
# order dependence: equal masses keep file order -> pair with same mass but different file position get q in file order
idx=np.where(m==m[0])[0]
print("T4b repeated masses count",len(idx),"targets increasing along file order:",bool(np.all(np.diff(t1[idx])>=0)))
m2_=m.copy(); 
print("T4c permuting only pairs of distinct masses leaves the set of targets same:", np.allclose(np.sort(target_masses(m[::-1],p)),np.sort(t1)))
