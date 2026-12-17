import sys, json, numpy as np
sys.path.insert(0, r"code")
import measure_anchor as ma
z=np.load(r"D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz")
edges=z["m_edges_z"].astype(float); h=np.asarray(z["h_z"],dtype=float)
inc=h.sum(axis=(1,2)); centers=0.5*(edges[:-1]+edges[1:])
for lo,hi,tag in [(76.0,106.0,"old window 76-106"),(75.0,108.0,"new window 75-108")]:
    spec=dict(ma.REGIONS["z"]); spec["fit"]=(lo,hi)
    r=ma.fit_slice(inc,centers,spec,kind="voigt",tag=tag,pdg=91.1876)
    f=r["fit"]
    print(tag)
    print("  n_window",r["n_window"],"mu",f["mu"],"sigma_MeV",f["sigma"]*1000,"gamma",f["gamma"],"chi2? no")
    print("  sigma_err",f["sigma_err"],"yield",f["yield_events"],"tail",f["tail_frac_3sig"])
