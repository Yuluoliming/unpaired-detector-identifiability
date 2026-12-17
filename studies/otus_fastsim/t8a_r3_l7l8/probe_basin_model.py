import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim.anchors import fit as af
from otus_fastsim.anchors.cells import cells_for, cell_index
NB=1900; onia=np.array([cell_index(i,j) for i,j in cells_for("onia")])
z=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz")
gb=z["jpsi__global_bin"].astype(np.int64); w=z["jpsi__weight"].astype(np.float64)
keep=np.isin(gb//NB,onia)
c=np.bincount(gb[keep]%NB,weights=w[keep],minlength=NB); v=np.bincount(gb[keep]%NB,weights=w[keep]**2,minlength=NB)
alpha=1.4812369302394877; n=29.853843142828072
lo,hi,width=af.WINDOWS["jpsi"]; x=af.bin_centers(lo,hi,width); use=af._window_mask(x,lo,hi); xs=x[use]
shape=af._make_shape("cb","jpsi",alpha,n,float(np.mean(xs))); bkg,nb=af._make_bkg("quadratic",float(np.mean(xs)))
pop=v[use]>0
print("populated bins",int(pop.sum()),"of",use.sum(),"mass range",xs[pop].min(),xs[pop].max())
for name,s0 in (("obj6328",0.022),("obj8092",0.034),("obj10783",0.02)):
    r=af.fit_weighted_sim(c,v,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0=s0)
    p=r.params; m=p[0]*shape(xs,p[1],p[2])+bkg(xs,*p[3:])
    print(name,"sig %.6f"%p[2],"mu %.6f"%p[1],"A %.3f"%p[0],"b",np.round(p[3:],3),"obj %.1f"%r.objective,"conv",r.converged)
    print("   model min on populated %.4f"%m[pop].min(),"neg pop bins",int((m[pop]<=0).sum()),"chi2/ndf %.2f"%(r.chi2/r.ndf))
    # residual pattern: mean (y-m)/sqrt(var) in deciles
    var=0.4079150*np.maximum(m,1e-6*np.abs(m).max())
    res=(c[use][pop]-m[pop])/np.sqrt(var[pop])
    print("   resid mean %.3f sd %.2f max|res| %.1f"%(res.mean(),res.std(),np.abs(res).max()))
