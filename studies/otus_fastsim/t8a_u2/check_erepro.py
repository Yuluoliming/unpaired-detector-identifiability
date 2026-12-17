import numpy as np, os
d = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_nominal_nominal_nominal.npz")
gb = d["global_bin"].astype(np.int64); w = d["weight"].astype(np.float64)
h_stored = np.bincount(gb, weights=w, minlength=40000).reshape(20, 2000)
h2_stored = np.bincount(gb, weights=w*w, minlength=40000).reshape(20, 2000)
for mode in ("e", "align"):
    z = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/w5_hist/erepro_%s.npz" % mode)
    h = z["h"]; h2 = z["h2"]
    print(mode, "n_entries", int(z["n_entries"]), "sum_w", float(z["sum_w"]))
    print("  hist max_abs_diff", float(np.max(np.abs(h - h_stored))),
          "sumdiff", float(np.sum(h) - np.sum(h_stored)),
          "h2 max_abs_diff", float(np.max(np.abs(h2 - h2_stored))))
# which cells differ for e mode
z = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/w5_hist/erepro_e.npz")
h = z["h"]
cell_sum_stored = h_stored.sum(axis=1); cell_sum_e = h.sum(axis=1)
print("cell sums e-vs-stored max", float(np.max(np.abs(cell_sum_e - cell_sum_stored))))
