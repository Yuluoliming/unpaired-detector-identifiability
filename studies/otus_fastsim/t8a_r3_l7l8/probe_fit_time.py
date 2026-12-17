import sys, time, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim.anchors import fit as af
from otus_fastsim.anchors.cells import cells_for, cell_index
NB=1900; onia=np.array([cell_index(i,j) for i,j in cells_for("onia")])
z=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz")
gb=z["jpsi__global_bin"].astype(np.int64); w=z["jpsi__weight"].astype(np.float64)
cell=gb//NB
keep=np.isin(cell,onia)
def hist(mask):
    c=np.bincount(gb[mask]%NB,weights=w[mask],minlength=NB)
    v=np.bincount(gb[mask]%NB,weights=w[mask]**2,minlength=NB)
    return c,v
c,v=hist(keep)
alpha=1.4812369302394877; n=29.853843142828072
t0=time.time(); r=af.fit_weighted_sim(c,v,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=0.02); t1=time.time()
print("full fit wall",round(t1-t0,3),"s -> sig",r.params[2],"obj",r.objective)
# cell 6 only
m6=(cell==6)
c6,v6=hist(m6)
t0=time.time(); r6=af.fit_weighted_sim(c6,v6,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=0.02); t1=time.time()
print("cell fit wall",round(t1-t0,3),"s -> sig",r6.params[2],"obj",r6.objective)
# multi_start time
t0=time.time(); rm=af.multi_start(af.fit_weighted_sim,c,v,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0s=(0.02,0.05,0.10,0.20)); t1=time.time()
print("multi wall",round(t1-t0,3),"s -> sig",rm.params[2],"obj",rm.objective)
# start scan
for s0 in (0.015,0.02,0.022,0.024,0.026,0.028,0.03,0.032,0.034,0.036,0.04,0.045):
    t0=time.time(); rr=af.fit_weighted_sim(c,v,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=s0); dt=time.time()-t0
    print("s0",s0,"sig %.6f"%rr.params[2],"obj %.1f"%rr.objective,"t %.2f"%dt)
