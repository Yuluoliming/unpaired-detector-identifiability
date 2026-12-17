
import numpy as np, json, os
z = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\z_qedoff_5k.npz", allow_pickle=False)
w = z["weight"]
print("qedoff weights min/max/mean/std:", w.min(), w.max(), w.mean(), w.std())
print("unique weights count:", np.unique(w).size)
mp = z["onia_m"]
print("onia_m min/max/median:", mp.min(), mp.max(), float(np.median(mp)))
print("onia_m == mass(b1+b2)? need compute")
def vec(d,k): return np.stack([d[k+"_e"],d[k+"_px"],d[k+"_py"],d[k+"_pz"]],axis=1)
def mass(v1,v2):
    s=v1+v2; return np.sqrt(np.maximum(s[:,0]**2-np.sum(s[:,1:4]**2,axis=1),0.0))
mb = mass(vec(z,"b1"),vec(z,"b2")); ma = mass(vec(z,"a1"),vec(z,"a2"))
print("mass(b1+b2) vs onia_m maxabs:", np.abs(mb-mp).max())
print("post-pre mass: median diff", float(np.median(ma-mb)), "maxabs", np.abs(ma-mb).max())
# b vs a four-vector equality fraction
for c in ("e","px","py","pz"):
    same = np.mean(z["b1_"+c] == z["a1_"+c])
    print("b1 vs a1", c, "exact equal frac", same)
t1 = np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\z_mass_table_v1.npz")["onia_m"]
print("z_mass_table_v1: size", t1.size, "sorted?", bool(np.all(np.diff(t1)>=0)), "min/max", t1.min(), t1.max())
zv = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\z_fsr_v2.npz", allow_pickle=False)
zvmp = mass(vec(zv,"b1"),vec(zv,"b2"))
print("v1 table == sorted(fsr_v2 pre mass)?", np.array_equal(t1, np.sort(zvmp)))
k = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\fsr_kernel_v1.npz", allow_pickle=False)
print("v1 23 weight: min/max", k["23__onia_bin0_weight"].min(), k["23__onia_bin0_weight"].max(), "n", k["23__onia_bin0_weight"].size)
print("v1 23 x1 range", k["23__onia_bin0_x1"].min(), k["23__onia_bin0_x1"].max())
print("v1 pre_sample size", k["23__z_mass_pre_sample"].size, "sorted?", bool(np.all(np.diff(k["23__z_mass_pre_sample"])>=0)))
mj = json.loads(str(z["manifest_json"]))
print("qedoff manifest keys:", list(mj.keys()))
print(json.dumps({kk:mj[kk] for kk in list(mj.keys())[:8]}, indent=1)[:1200])
