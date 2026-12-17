import numpy as np, glob, os
for path in [r"D:\otus_program_data\otus_fastsim\truth\embed_v1\z\e0_p4__nominal.npz", r"D:\otus_program_data\otus_fastsim\truth\embed_v1\ups1s\e0_p2__nominal.npz", r"D:\otus_program_data\otus_fastsim\anchors\data_hist_v2.npz"]:
    pass
p1=r"D:\otus_program_data\otus_fastsim\truth\embed_v1\z\e0_p4__nominal.npz"
d=np.load(p1)
print("Z truth keys", list(d)); 
for k in d:
    a=d[k]; print(" ",k,a.shape,a.dtype, (float(a.min()),float(a.max())) if a.dtype.kind=="f" else "")
p2=r"D:\otus_program_data\otus_fastsim\truth\embed_v1\ups1s\e0_p2__nominal.npz"
d2=np.load(p2); print("UPS truth keys", list(d2))
for k in d2:
    a=d2[k]; print(" ",k,a.shape,a.dtype,(float(a.min()),float(a.max())) if a.dtype.kind=="f" else "")
p3=r"D:\otus_program_data\otus_fastsim\anchors\data_hist_v2.npz"; d3=np.load(p3); print("data keys",list(d3))
for k in d3:
    a=d3[k]; print(" ",k,a.shape,a.dtype)
