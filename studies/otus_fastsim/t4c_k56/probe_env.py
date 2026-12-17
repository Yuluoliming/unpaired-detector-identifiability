
import sys, os, json, time
import numpy as np
print("python", sys.version)
print("numpy", np.__version__)
try:
    import scipy; print("scipy", scipy.__version__)
except Exception as e:
    print("scipy fail", e)
try:
    import otus_fastsim
    print("otus_fastsim", otus_fastsim.__file__)
    from otus_fastsim.api import sample
    print("sample ok")
except Exception as e:
    print("otus_fastsim fail", type(e).__name__, e)
zp = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
d = np.load(zp, allow_pickle=False)
ks = sorted(d.files)
print("zprior nkeys", len(ks))
print("first 20", ks[:20])
for k in ks:
    if k.endswith("__m") or k == "m":
        print("  key", k, d[k].shape, d[k].dtype)
print("jpsi keys", [k for k in ks if k.startswith("jpsi__")])
fsr = r"D:\otus_program_data\otus_fastsim\priors\fsr_v1\jpsi_fsr_v1.npz"
d2 = np.load(fsr, allow_pickle=False)
print("fsr keys", sorted(d2.files)[:20], "n", len(d2[sorted(d2.files)[0]]))
