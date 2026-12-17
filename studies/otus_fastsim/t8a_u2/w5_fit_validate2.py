
import os, sys, time
import numpy as np
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]
from otus_fastsim.anchors import fit as af
from otus_fastsim.anchors import cells as cg

def load_chain(path, region="z"):
    d = np.load(path)
    if region + "__global_bin" in d.files:
        return d[region + "__global_bin"], d[region + "__weight"]
    return d["global_bin"], d["weight"]
NB=2000
def hist(gb,w,cells):
    cell = np.asarray(gb)//NB; b = np.asarray(gb)%NB
    m = np.isin(cell, cells)
    ww = np.asarray(w)[m]
    return (np.bincount(b[m], weights=ww, minlength=NB),
            np.bincount(b[m], weights=ww*ww, minlength=NB), int(m.sum()))
def fit(h,h2):
    return af.multi_start(af.fit_weighted_sim, h, h2, "z", background="exponential",
                          statistic="pearson", sigma0s=(0.5,1.0,2.0,3.0))
gb_o, w_o = load_chain("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz")
gb_e, w_e = load_chain("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_nominal_nominal_nominal.npz")
for name, cells in [("7cells_W2", [4,8,9,13,14,18,19]), ("6cells_V3", [4,8,9,13,14,19])]:
    ho,h2o,no = hist(gb_o,w_o,cells); he,h2e,ne = hist(gb_e,w_e,cells)
    ro = fit(ho,h2o); re = fit(he,h2e)
    print(name, "n_o", no, "n_e", ne, "O mu %.6f sigma %.6f chi2/ndf %.3f" % (ro.params[1], ro.params[2], ro.chi2/ro.ndf),
          "E mu %.6f sigma %.6f chi2/ndf %.3f" % (re.params[1], re.params[2], re.chi2/re.ndf),
          "rel_mu%% %.6f rel_sigma%% %.6f" % (100*(re.params[1]/ro.params[1]-1), 100*(re.params[2]/ro.params[2]-1)))
