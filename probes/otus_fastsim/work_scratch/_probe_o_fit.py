# -*- coding: utf-8 -*-
"""Quick U6 O-chain Z fit (merged Z cells) to shake out the closed-loop fit path."""
import numpy as np
from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors.fit import WINDOWS, fit_weighted_sim

z = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz")
gb = z["z__global_bin"]; w = z["z__weight"].astype(np.float64)
lo, hi, bw = WINDOWS["z"]
nb = int(round((hi - lo) / bw))
idx = [cellgrid.cell_index(i, j) for i, j in cellgrid.cells_for("z")]
print("n entries", gb.size, "nbins", nb, "cell idx", idx)
h = np.bincount(gb, weights=w, minlength=20 * nb).reshape(20, nb)
s2 = np.bincount(gb, weights=w * w, minlength=20 * nb).reshape(20, nb)
merged = h[idx].sum(axis=0); merged2 = s2[idx].sum(axis=0)
res = fit_weighted_sim(merged, merged2, "z", background="exponential")
print("merged z: mu=%.3f MeV sigma=%.3f MeV chi2/ndf=%.3f conv=%s" % (
    res.params[1] * 1e3, res.params[2] * 1e3, res.chi2_ndf, res.converged))
print("params", {k: round(float(v), 5) for k, v in zip(res.names, res.params)})
for cell in idx:
    r = fit_weighted_sim(h[cell], s2[cell], "z", background="exponential")
    print("cell %2d mu=%.2f sig=%.2f chi2/ndf=%.2f conv=%s" % (
        cell, r.params[1] * 1e3, r.params[2] * 1e3, r.chi2_ndf, r.converged))
