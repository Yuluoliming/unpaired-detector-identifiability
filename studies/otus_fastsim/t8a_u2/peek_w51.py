import numpy as np, os, sys
sys.path.insert(0, "C:/Users/AhrixMarin/Desktop/otus_program/src")
from otus_fastsim.anchors import fit as af
sets = {"set8": [3,4,8,9,13,14,18,19], "set7": [4,8,9,13,14,18,19], "set6": [4,8,9,13,14,19]}
def hists(path, region="z"):
    d = np.load(path)
    if region + "__global_bin" in d.files:
        gb, w = d[region + "__global_bin"], d[region + "__weight"]
    else:
        gb, w = d["global_bin"], d["weight"]
    gb = np.asarray(gb, dtype=np.int64); w = np.asarray(w, dtype=np.float64)
    h = np.bincount(gb, weights=w, minlength=40000).reshape(20, 2000)
    h2 = np.bincount(gb, weights=w*w, minlength=40000).reshape(20, 2000)
    return h, h2
def fit(h, h2, cells):
    r = af.multi_start(af.fit_weighted_sim, h[cells].sum(0), h2[cells].sum(0), "z",
                       background="exponential", statistic="pearson", sigma0s=(0.5,1,2,3))
    return np.array(r.params), float(r.chi2/r.ndf)
H = {"O": hists("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz"),
     "E": hists("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_nominal_nominal_nominal.npz"),
     "Ep": hists("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_genmass_e.npz")}
for name, cells in sets.items():
    out = {}
    for k, (h, h2) in H.items():
        pe, c = fit(h, h2, cells)
        out[k] = pe
        print(name, k, "mu=%.5f sigma=%.5f chi2/ndf=%.2f" % (pe[1], pe[2], c))
    rel_ep_o = 100*(out["Ep"][2]/out["O"][2]-1); rel_e_ep = 100*(out["E"][2]/out["Ep"][2]-1); rel_e_o = 100*(out["E"][2]/out["O"][2]-1)
    print(name, "rel_sigma E'-O=%+.4f%%  E-E'=%+.4f%%  E-O=%+.4f%%  sum=%+.4f%%" % (rel_ep_o, rel_e_ep, rel_e_o, rel_ep_o+rel_e_ep))
    mu_ep_o = 100*(out["Ep"][1]/out["O"][1]-1); mu_e_ep = 100*(out["E"][1]/out["Ep"][1]-1)
    print(name, "rel_mu    E'-O=%+.5f%%  E-E'=%+.5f%%  sum=%+.5f%%" % (mu_ep_o, mu_e_ep, mu_ep_o+mu_e_ep))
