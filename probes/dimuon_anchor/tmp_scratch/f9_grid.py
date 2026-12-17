import numpy as np
from scipy import optimize, special
z=np.load(r"D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz")
edges=z["m_edges_z"].astype(float); h=np.asarray(z["h_z"],dtype=float)
inc=h.sum(axis=(1,2)); centers=0.5*(edges[:-1]+edges[1:])

def fit(lo,hi,weighted,gamma_fixed=None):
    m=(centers>=lo)&(centers<=hi); x=centers[m]; y=inc[m]
    x0=float(np.mean(x)); base=float(np.median(np.sort(y)[:max(3,len(y)//6)])); peak=float(max(y.max()-base,1.0))
    if gamma_fixed is None:
        def model(xx,A,mu,sig,gam,b0,b1,b2):
            d=xx-x0; return A*special.voigt_profile(xx-mu,np.abs(sig),gam)+b0+b1*d+b2*d*d
        p0=[peak,float(x[np.argmax(y)]),1.0,1.2,base,0.0,0.0]
        bnd=([0.0,lo,0.05,0.05,0.0,-np.inf,-np.inf],[np.inf,hi,15.0,25.0,np.inf,np.inf,np.inf])
        npar=7
    else:
        def model(xx,A,mu,sig,b0,b1,b2):
            d=xx-x0; return A*special.voigt_profile(xx-mu,np.abs(sig),gamma_fixed)+b0+b1*d+b2*d*d
        p0=[peak,float(x[np.argmax(y)]),1.0,base,0.0,0.0]
        bnd=([0.0,lo,0.05,0.0,-np.inf,-np.inf],[np.inf,hi,15.0,np.inf,np.inf,np.inf])
        npar=6
    kw=dict(p0=p0,bounds=bnd,maxfev=400000)
    if weighted: kw.update(sigma=np.sqrt(np.maximum(y,1.0)),absolute_sigma=True)
    popt,pcov=optimize.curve_fit(model,x,y,**kw)
    chi2=float(np.sum(((model(x,*popt)-y)/np.sqrt(np.maximum(y,1.0)))**2))
    if gamma_fixed is None:
        A,mu,sig,gam,b0,b1,b2=popt
    else:
        A,mu,sig,b0,b1,b2=popt; gam=gamma_fixed
    return dict(sigma_MeV=float(abs(sig))*1000,gamma=float(gam),mu=float(mu),chi2_ndf=chi2/max(len(x)-npar,1),n=float(y.sum()))

for lo,hi in [(76.0,106.0),(75.0,108.0)]:
    for w in (False,True):
        for gf in (None,2.4952):
            r=fit(lo,hi,w,gf)
            print(f"win {lo}-{hi} weighted={w} gamma_fixed={gf}: sigma={r['sigma_MeV']:.2f} gamma={r['gamma']:.4f} chi2/ndf={r['chi2_ndf']:.3f} n={r['n']:.0f}")
