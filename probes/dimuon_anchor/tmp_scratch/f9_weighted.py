import sys, numpy as np
sys.path.insert(0, r"code")
import anchor_z_fixed as az
z=np.load(r"D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz")
edges=z["m_edges_z"].astype(float); h=np.asarray(z["h_z"],dtype=float)
inc=h.sum(axis=(1,2)); centers=0.5*(edges[:-1]+edges[1:])
for lo,hi in [(76.0,106.0),(75.0,108.0)]:
    az.FIT_LO,az.FIT_HI=lo,hi
    for gf in (None,2.4952):
        f=az.fit_voigt(centers,inc,gf)
        print("window",lo,hi,"gamma_fixed",gf,"n",f["n_counts"],"mu",round(f["mu"],6),"sigma_MeV",f["sigma"]*1000,"gamma_fwhm",f["gamma"],"chi2/ndf",f["chi2_ndf"])
