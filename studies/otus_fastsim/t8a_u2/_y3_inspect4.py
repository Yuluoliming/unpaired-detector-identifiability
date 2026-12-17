
import numpy as np, os
def vec(d,k): return np.stack([d[k+"_e"],d[k+"_px"],d[k+"_py"],d[k+"_pz"]],axis=1)
def mass(v1,v2):
    s=v1+v2; return np.sqrt(np.maximum(s[:,0]**2-np.sum(s[:,1:4]**2,axis=1),0.0))
zv = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\z_fsr_v2.npz", allow_pickle=False)
mp = mass(vec(zv,"b1"),vec(zv,"b2")); mq = mass(vec(zv,"a1"),vec(zv,"a2"))
k = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v1.npz", allow_pickle=False)
pre = k["23__z_mass_pre_sample"]; post = k["23__z_mass_post_sample"]
print("pre == m_pre:", np.array_equal(pre, mp), "pre == sort(m_pre):", np.array_equal(pre, np.sort(mp)))
print("post == m_post:", np.array_equal(post, mq), "post == sort(m_post):", np.array_equal(post, np.sort(mq)))
print("pre dtype", pre.dtype, "post dtype", post.dtype)
print("pre monotone frac:", float(np.mean(np.diff(pre)>=0)))
