import sys, os
sys.path.insert(0, r"C:/Users/AhrixMarin/Desktop/otus_program/src")
import numpy as np
from otus_fastsim.truth.fsr_kernel import load
p = r"D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"
for st in ("jpsi","psi2s","ups1s","z"):
    k = load(p, state=st, variant="nominal")
    print(st, "bins", [ (b, int(k.n_eff(b) if hasattr(k,'n_eff') else 0)) for b in range(3) ] if hasattr(k,'n_eff') else "?")
