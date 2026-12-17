
import numpy as np, os
def vec(d,k): return np.stack([d[k+"_e"],d[k+"_px"],d[k+"_py"],d[k+"_pz"]],axis=1)
def mass(v1,v2):
    s=v1+v2; return np.sqrt(np.maximum(s[:,0]**2-np.sum(s[:,1:4]**2,axis=1),0.0))
zv = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\z_fsr_v2.npz", allow_pickle=False)
zvmp = mass(vec(zv,"b1"),vec(zv,"b2"))
t1 = np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\z_mass_table_v1.npz")["onia_m"]
print("v1 table vs fsr_v2 onia_m exact:", np.array_equal(t1, np.asarray(zv["onia_m"],float)))
print("v1 table vs mass(b1+b2) maxabs:", np.abs(t1-zvmp).max())
k = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v1.npz", allow_pickle=False)
pre = k["23__z_mass_pre_sample"]; post = k["23__z_mass_post_sample"]
print("v1 pre_sample size", pre.size, "vs onia_m exact:", np.array_equal(pre, np.asarray(zv["onia_m"],float)))
print("v1 post_sample size", post.size, "first5", post[:5])
ed = k["23__z_mass_pre_hist_edges"]
h = np.histogram(np.asarray(zv["onia_m"],float), bins=ed)[0]
print("hist matches:", np.array_equal(h, k["23__z_mass_pre_hist"].astype(int)), "edges len", ed.size)
