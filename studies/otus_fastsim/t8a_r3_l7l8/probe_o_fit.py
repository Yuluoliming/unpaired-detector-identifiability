import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim.anchors import fit as af
from otus_fastsim.anchors.cells import cells_for, cell_index
NB=1900; onia=np.array([cell_index(i,j) for i,j in cells_for("onia")])
def hist(gb,w):
    cell=gb//NB; keep=np.isin(cell,onia)
    c=np.bincount(gb[keep]%NB,weights=w[keep],minlength=NB)
    v=np.bincount(gb[keep]%NB,weights=w[keep]**2,minlength=NB)
    return c,v
z=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz")
cs,vs_=hist(z["jpsi__global_bin"].astype(np.int64),z["jpsi__weight"].astype(np.float64))
z2=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_chain_o_jpsi_A.npz")
cm,vm=hist(z2["global_bin"].astype(np.int64),z2["weight"].astype(np.float64))
print("O hist maxdiff",np.abs(cs-cm).max(),"sums",cs.sum(),cm.sum())
alpha=1.4812369302394877; n=29.853843142828072
lo,hi,width=af.WINDOWS["jpsi"]; x=af.bin_centers(lo,hi,width); use=af._window_mask(x,lo,hi); xs=x[use]
shape=af._make_shape("cb","jpsi",alpha,n,float(np.mean(xs))); bkg,nb=af._make_bkg("quadratic",float(np.mean(xs)))
def mk(y,v):
    ys=y[use]; vs=v[use]
    def model(p): return p[0]*shape(xs,p[1],p[2])+bkg(xs,*p[3:])
    obj,scale,kind=af._weighted_objective(ys,vs,model,"pearson")
    return obj,scale
obs=mk(cs,vs_); obm=mk(cm,vm)
print("scale",obs[1],obm[1])
ps=af.fit_weighted_sim(cs,vs_,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=0.02)
pm=af.fit_weighted_sim(cm,vm,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=0.02)
print("stored s0=.02",np.round(ps.params,6),"obj",round(ps.objective,2))
print("mine   s0=.02",np.round(pm.params,6),"obj",round(pm.objective,2))
print("obj at ps: stored",round(obs[0](ps.params),2),"mine",round(obm[0](ps.params),2))
print("obj at pm: stored",round(obs[0](pm.params),2),"mine",round(obm[0](pm.params),2))
for s0 in (0.02,0.025,0.03,0.035,0.04,0.05):
    a=af.fit_weighted_sim(cs,vs_,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=s0)
    b=af.fit_weighted_sim(cm,vm,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=s0)
    print("s0",s0,"stored sig",round(float(a.params[2]),6),"obj",round(a.objective,1),"| mine sig",round(float(b.params[2]),6),"obj",round(b.objective,1))
