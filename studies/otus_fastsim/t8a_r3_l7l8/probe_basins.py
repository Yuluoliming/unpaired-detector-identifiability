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
def model(p): return p[0]*shape(xs,p[1],p[2])+bkg(xs,*p[3:])
obj,scale,kind=af._weighted_objective(c[use],v[use],model,"pearson")
ps=np.array([8.48930269e+02,3.09698300e+00,2.87200000e-02,6.21148100e+00,9.22735900e+00,-4.41102300e+00])
pm=np.array([7.39787444e+02,3.09700800e+00,3.05910000e-02,5.71991200e+00,-3.70938700e+00,-3.17588570e+01])
for name,p in (("V7-basin",ps),("global-basin",pm)):
    m=model(p); print(name,"obj",obj(p),"model min",m.min(),"neg bins",int((m<=0).sum()),"mu",p[1],"sig",p[2],"A",p[0],"b0..b2",p[3:])
    r=(c[use]-m)**2/(scale*np.maximum(m,1e-6*np.abs(m).max())); print("  chi2 sum",r.sum(),"top5 bins",np.argsort(r)[-5:],"contrib",np.sort(r)[-5:])
print("n bins used",use.sum(),"ndf",use.sum()-6)
# multi_start as ladder does
for starts in [(0.02,0.05,0.10,0.20),(0.02,0.03,0.04,0.05)]:
    r=af.multi_start(af.fit_weighted_sim,c,v,"jpsi",alpha=alpha,n=n,background="quadratic",sigma0s=starts)
    print("multi",starts,"->",np.round(r.params,6),"obj",round(r.objective,2))
