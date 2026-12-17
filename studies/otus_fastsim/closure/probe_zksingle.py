import sys, numpy as np
sys.path.insert(0,"C:/Users/AhrixMarin/Desktop/otus_program/src")
sys.stdout.reconfigure(encoding="utf-8")
from otus_fastsim.truth.fsr_kernel import load
p="D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz"
kn=load(p,state="z",variant="nominal"); ks=load(p,state="z",variant="single")
print("bins nominal", kn.bins, "single", ks.bins)
same=True
for f in ("x1","dth1","dphi1","x2","dth2","dphi2","w"):
    a=np.asarray(getattr(kn,f)) if hasattr(kn,f) else None
print([m for m in dir(kn) if not m.startswith("_")][:20])
