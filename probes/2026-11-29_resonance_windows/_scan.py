# -*- coding: utf-8 -*-
import glob, os
import numpy as np
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
for folder in ("dimuon_pairs_v1", "dimuon_pairs_ss_v1"):
    files = sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", folder, "part-*.npz")))
    mmin, mmax, n = 1e9, -1e9, 0
    h = np.zeros(9)
    edges = np.array([2.6, 3.2, 3.55, 3.9, 5.0, 8.5, 9.0, 10.5, 60.0, 120.0])
    for p in files:
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            nm = np.asarray(d["nMuon"])
        k = nm == 2
        m = m[k]
        n += m.size
        mmin, mmax = min(mmin, m.min()), max(mmax, m.max())
        h += np.histogram(m, bins=edges)[0]
    print(folder, "pairs(nMuon==2)", n, "min %.3f max %.3f" % (mmin, mmax))
    print("   bins", " ".join("%s:%d" % ("%.2f-%.2f" % (edges[i], edges[i+1]), h[i]) for i in range(edges.size-1)))
