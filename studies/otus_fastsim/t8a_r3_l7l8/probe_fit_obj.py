import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim.anchors import fit as af
from otus_fastsim.anchors.cells import cells_for, cell_index
NB=1900
def load_hist(fn):
    z=np.load(fn); gb=z["global_bin"].astype(np.int64); w=z["weight"].astype(np.float64)
    cell=gb//NB; keep=np.isin(cell,np.array([cell_index(i,j) for i,j in cells_for("onia")]))
    c=np.bincount(gb[keep]%NB,weights=w[keep],minlength=NB)
    v=np.bincount(gb[keep]%NB,weights=w[keep]**2,minlength=NB)
    return c,v
cs,vs_=load_hist(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_e_jpsi_v7_nominal_nominal.npz")
cm,vm=load_hist(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_chain_e_jpsi_A.npz")
print("hist maxdiff",np.abs(cs-cm).max(),"argmax",int(np.argmax(cs)),int(np.argmax(cm)),"max",cs.max(),cm.max())
alpha=1.4812369302394877; n=29.853843142828072
lo,hi,width=af.WINDOWS["jpsi"]; x=af.bin_centers(lo,hi,width); use=af._window_mask(x,lo,hi); xs=x[use]
shape=af._make_shape("cb","jpsi",alpha,n,float(np.mean(xs))); bkg,nb=af._make_bkg("quadratic",float(np.mean(xs)))
def mk(y,v):
    ys=y[use]; vs=v[use]
    def model(p): return p[0]*shape(xs,p[1],p[2])+bkg(xs,*p[3:])
    obj,scale,kind=af._weighted_objective(ys,vs,model,"pearson")
    return obj,scale
obs=mk(cs,vs_); obm=mk(cm,vm)
print("scale stored",obs[1],"mine",obm[1])
def fit(y,v,s0):
    r=af.fit_weighted_sim(y,v,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=s0)
    return r
rs=fit(cs,vs_,0.02); rm=fit(cm,vm,0.02)
print("stored fit",rs.params,"obj",rs.objective,"conv",rs.converged)
print("mine   fit",rm.params,"obj",rm.objective,"conv",rm.converged)
print("cross obj stored-params on stored/mine:",obs[0](rs.params),obm[0](rs.params))
print("cross obj mine-params on stored/mine:",obs[0](rm.params),obm[0](rm.params))
# try p0 = rs.params by constructing sigma0 close? not exposed; use multi_start
for s0 in (0.0287,0.0292,0.0306,0.02,0.03):
    r=fit(cm,vm,s0); print("mine s0",s0,"->",np.round(r.params,5),"obj",round(r.objective,2))
for s0 in (0.0287,0.0292,0.0306,0.02,0.03):
    r=fit(cs,vs_,s0); print("stored s0",s0,"->",np.round(r.params,5),"obj",round(r.objective,2))
