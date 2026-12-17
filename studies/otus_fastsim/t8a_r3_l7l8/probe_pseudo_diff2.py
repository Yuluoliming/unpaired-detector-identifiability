import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
d=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\conia_pseudo_jpsi.npz")
m=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_pseudo_A_jpsi.npz")
print("stored files:", sorted(d.files))
print("mine files:", sorted(m.files))
for k in d.files:
    if k in ("region",): continue
    a=d[k]; b=m[k] if k in m.files else None
    if b is None: print(k,"MISSING"); continue
    if a.shape!=b.shape: print(k,"shape",a.shape,b.shape); continue
    a=a.astype(np.float64); b=b.astype(np.float64)
    dd=np.abs(a-b)
    print(k,"maxdiff",dd.max(),"nz",int(np.count_nonzero(dd)))
