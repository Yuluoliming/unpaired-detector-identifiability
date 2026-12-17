
import numpy as np, glob, json
for p in ["D:/otus_program_data/otus_fastsim/priors/biased_v1/jpsi_fsr_biased_v1.npz","D:/otus_program_data/otus_fastsim/priors/biased_v1/jpsi_nofsr_biased_v1.npz"]:
    d = np.load(p)
    print(p)
    for k in d.files:
        a = d[k]
        print("  ", k, a.dtype, a.shape, (a[:3] if a.ndim==1 and a.size>=3 else ""))
