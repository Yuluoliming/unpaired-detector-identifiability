import sys, time; sys.dont_write_bytecode=True
from common import *
t0=time.time()
f=np.load(OUT+r"\s3_fit.npz"); par=f["par"]
m=np.load(KIT+r"\j\model_rows.npz")
g=lambda k: m[k].astype(np.float64)
mass=g("mass"); pre=g("pt_pre"); ay=g("absy_pre"); lo=g("mu_lo"); hi=g("mu_hi")
win=(mass>=2.95)&(mass<3.25); above=(lo>=8)&(hi>=13)
b=(pre/30)**4; x=np.log(pre/30)
iyc=binof(ay,Y)
wstep=b*np.exp(Lcurve(x,par[iyc,0],par[iyc,1],par[iyc,2]))
sel=win&above
yc=np.array([np.sum(wstep[sel&(iyc==j)]*ay[sel&(iyc==j)])/np.sum(wstep[sel&(iyc==j)]) for j in range(7)])
print("yc",yc, "rows per Y bin",[int((sel&(iyc==j)).sum()) for j in range(7)])
j0=np.clip(np.searchsorted(yc,ay,side="right")-1,0,5)
fr=np.clip((ay-yc[j0])/(yc[j0+1]-yc[j0]),0,2)
L0=Lcurve(x,par[j0,0],par[j0,1],par[j0,2]); L1=Lcurve(x,par[j0+1,0],par[j0+1,1],par[j0+1,2])
w0=np.where(above, b*np.exp(L0*(1-fr)+L1*fr), 0.0)
print("w0 sum",w0.sum(),"finite",np.isfinite(w0).all(),"nonzero",int((w0>0).sum()),"max",w0.max())
b1=((binof(lo,E_LO)*20+binof(hi,E_HI))*9+binof(g("absy"),YT)).astype(np.int16)
b2=(binof(g("dphi"),DP)*8+binof(g("abs_eta_hi"),EH)).astype(np.uint8)
np.save(OUT+r"\s4_w0.npy",w0); np.save(OUT+r"\s4_b1.npy",b1); np.save(OUT+r"\s4_b2.npy",b2); np.save(OUT+r"\s4_win.npy",win)
np.savez(OUT+r"\s4_yc.npz",yc=yc,w0_sum=w0.sum())
print("time",time.time()-t0)
