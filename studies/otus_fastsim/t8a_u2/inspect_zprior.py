
import numpy as np, sys
p = r"C:\Users\AhrixMarin\Desktop\otus_program\legacy\otus_fastsim\dimuon_anchor\work\zpriors\dimuon_zprior.npz"
d = np.load(p, allow_pickle=True)
print("keys:", list(d.keys()))
for k in d.keys():
    a = d[k]
    try:
        print(" ", k, a.dtype, a.shape, "min", float(np.min(a)), "max", float(np.max(a)))
    except Exception as e:
        print(" ", k, a.dtype, a.shape, str(a)[:200])
