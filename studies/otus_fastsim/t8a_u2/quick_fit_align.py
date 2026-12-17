import numpy as np, os, sys
sys.path.insert(0, "C:/Users/AhrixMarin/Desktop/otus_program/src")
from otus_fastsim.anchors import fit as af
sets = {"set8": [3,4,8,9,13,14,18,19], "set7": [4,8,9,13,14,18,19], "set6": [4,8,9,13,14,19]}
def fit(path, cells):
    z = np.load(os.path.join("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/w5_hist", path))
    h = z["h"][cells].sum(0); h2 = z["h2"][cells].sum(0)
    r = af.multi_start(af.fit_weighted_sim, h, h2, "z", background="exponential",
                       statistic="pearson", sigma0s=(0.5,1,2,3))
    return np.array(r.params), np.array(r.errors), float(r.chi2/r.ndf)
for name, cells in sets.items():
    pe, ee, ce = fit("erepro_e.npz", cells)
    pa, ea, ca = fit("erepro_align.npz", cells)
    print(name, "E  mu=%.6f sigma=%.6f chi2/ndf=%.3f" % (pe[1], pe[2], ce))
    print(name, "al mu=%.6f sigma=%.6f chi2/ndf=%.3f" % (pa[1], pa[2], ca))
    print(name, "rel_mu=%+.6f%%  rel_sigma=%+.6f%%  dsigma_MeV=%+.6f" % (
        100*(pa[1]/pe[1]-1), 100*(pa[2]/pe[2]-1), 1000*(pa[2]-pe[2])))
