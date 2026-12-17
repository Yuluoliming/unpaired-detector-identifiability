import json,numpy as np,sys
sys.path.insert(0,'code')
from ml.analytic_jacobian import load_cells,err_measured,G_from_moments,scan_data,M0,THETA0,TH_FIT,S_FIT
cells=load_cells(); err=err_measured(cells); sel=err<1e8
acc,_=scan_data(); tot=acc.sum(0); me2=tot[:,1]/tot[:,0]; me4=tot[:,2]/tot[:,0]
Gf=G_from_moments(tot,TH_FIT,S_FIT)[sel]; ERR=err[sel]; vf=TH_FIT**2
ds=0.25*vf[0]*(2*me2[sel]+2*S_FIT*me4[sel])
X6=np.column_stack([Gf,ds,np.ones(sel.sum())]); y=Gf@vf
A=X6/(2*y*ERR)[:,None]; F=A.T@A
ev,vec=np.linalg.eigh(F); v=vec[:,0]; print('ev',ev); print('null',v, 'a0 comp',v[0])
# P00 with pinv default and rcond variants
for rc in [None,1e-18,1e-16,1e-15,1e-14,1e-13,1e-12]:
 P=np.linalg.pinv(F,rcond=rc) if rc is not None else np.linalg.pinv(F)
 print(rc, 0.5*np.sqrt(max(P[0,0],0))/vf[0]*100, 'P00',P[0,0])
# 5 param fixed rho
X5=X6[:,:5]; A5=X5/(2*y*ERR)[:,None]; F5=A5.T@A5; ev5,vec5=np.linalg.eigh(F5); print('F5 ev',ev5,'null5',vec5[:,0])
