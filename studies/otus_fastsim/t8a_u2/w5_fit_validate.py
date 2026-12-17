
import os, sys, time, json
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
    cell = np.asarray(gb)//NB
    b = np.asarray(gb)%NB
    m = np.isin(cell, cells)
    h = np.bincount(b[m], weights=np.asarray(w)[m], minlength=NB)
    h2 = np.bincount(b[m], weights=(np.asarray(w)[m])**2, minlength=NB)
    return h, h2, int(m.sum())

def fit(h,h2):
    return af.multi_start(af.fit_weighted_sim, h, h2, "z", background="exponential",
                          statistic="pearson", sigma0s=(0.5,1.0,2.0,3.0))

t0=time.time()
cells8 = [cg.cell_index(i,j) for i,j in cg.cells_for("z")]
print("cells8", cells8)
gb_o, w_o = load_chain("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz")
gb_e, w_e = load_chain("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_nominal_nominal_nominal.npz")
print("entries", gb_o.size, gb_e.size, "sumw", w_o.sum(), w_e.sum())
ho,h2o,no = hist(gb_o,w_o,cells8)
he,h2e,ne = hist(gb_e,w_e,cells8)
print("in-fit entries", no, ne)
ro = fit(ho,h2o); re = fit(he,h2e)
print("O", ro.params, ro.errors, "chi2/ndf", ro.chi2/ro.ndf, ro.converged, ro.at_bound)
print("E", re.params, re.errors, "chi2/ndf", re.chi2/re.ndf, re.converged, re.at_bound)
print("rel mu%% %.6f sigma%% %.6f" % (100*(re.params[1]/ro.params[1]-1), 100*(re.params[2]/ro.params[2]-1)))
print("wall", time.time()-t0)
