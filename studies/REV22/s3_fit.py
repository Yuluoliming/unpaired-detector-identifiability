import sys, time; sys.dont_write_bytecode=True
from common import *
t0=time.time()
g=np.load(OUT+r"\s2_groups.npz")
par,e1,e2,passes,ch=fit_spectrum(g["ilo"],g["ihi"],g["ipt"],g["iy"],g["B"],g["xg"],g["d_lo"],g["d_hi"],g["d_pt"],g["v_pt"],verbose=True)
print("passes",passes,"last change",ch); print("par",par); print("e1",e1); print("e2",e2)
print("finite",np.isfinite(par).all(),np.isfinite(e1).all(),np.isfinite(e2).all())
np.savez(OUT+r"\s3_fit.npz",par=par,e1=e1,e2=e2,passes=passes,change=ch)
print("time",time.time()-t0)
