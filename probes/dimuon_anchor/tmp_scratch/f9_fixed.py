import numpy as np
from scipy import optimize, special
z=np.load(r"D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz")
edges=z["m_edges_z"].astype(float); h=np.asarray(z["h_z"],dtype=float)
inc=h.sum(axis=(1,2)); centers=0.5*(edges[:-1]+edges[1:])
def fit(lo,hi,weighted,gam_hwhm):
    m=(centers>=lo)&(centers<=hi); x=centers[m]; y=inc[m]
    x0=float(np.mean(x)); base=float(np.median(np.sort(y)[:max(3,len(y)//6)])); peak=float(max(y.max()-base,1.0))
    def model(xx,A,mu,sig,b0,b1,b2):
        d=xx-x0; return A*special.voigt_profile(xx-mu,np.abs(sig),gam_hwhm)+b0+b1*d+b2*d*d
    p0=[peak,float(x[np.argmax(y)]),1.0,base,0.0,0.0]
    bnd=([0.0,lo,0.05,0.0,-np.inf,-np.inf],[np.inf,hi,15.0,np.inf,np.inf,np.inf])
    kw=dict(p0=p0,bounds=bnd,maxfev=400000)
    if weighted: kw.update(sigma=np.sqrt(np.maximum(y,1.0)),absolute_sigma=True)
    popt,pcov=optimize.curve_fit(model,x,y,**kw)
    sig=popt[2]; mu=popt[1]
    chi2=float(np.sum(((model(x,*popt)-y)/np.sqrt(np.maximum(y,1.0)))**2))
    return float(abs(sig))*1000,float(mu),chi2/max(len(x)-6,1)
for lo,hi in [(76.0,106.0),(75.0,108.0)]:
    for w in (False,True):
        s,mu,c=fit(lo,hi,w,2.4952/2)
        print(f"win {lo}-{hi} weighted={w} fixed FWHM=2.4952: sigma={s:.2f} mu={mu:.5f} chi2/ndf={c:.3f}")
