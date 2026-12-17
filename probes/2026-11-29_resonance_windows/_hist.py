# -*- coding: utf-8 -*-
import glob, os
import numpy as np
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
D = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
GRID = [(3.40, 3.95, 0.01), (8.60, 10.60, 0.05)]


def hist(folder, lo, hi, w):
    e = np.arange(lo, hi + 1e-9, w)
    h = np.zeros(e.size - 1)
    for p in sorted(glob.glob(os.path.join(D, folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            nm = np.asarray(d["nMuon"])
        k = (nm == 2) & (m >= lo) & (m < hi)
        h += np.histogram(m[k], bins=e)[0]
    return e, h


for lo, hi, w in GRID:
    eo, ho = hist("dimuon_pairs_v1", lo, hi, w)
    es, hs = hist("dimuon_pairs_ss_v1", lo, hi, w)
    c = 0.5 * (eo[1:] + eo[:-1])
    print("== range %.2f-%.2f, %.3f GeV bins" % (lo, hi, w))
    for i in range(c.size):
        if ho[i] > 0 or hs[i] > 0:
            print("%7.3f  OS %8d  SS %8d  ratio %.5f" % (c[i], ho[i], hs[i], (hs[i] / ho[i]) if ho[i] else -1))
