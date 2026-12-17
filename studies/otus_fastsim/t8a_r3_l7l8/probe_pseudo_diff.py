import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
d=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\conia_pseudo_jpsi.npz")
m=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_pseudo_A_jpsi.npz")
for k in ("weight","pt1","reco_pt1","reco_q1"):
    a=d[k].astype(np.float64); b=m[k].astype(np.float64)
    if a.shape!=b.shape:
        print(k,"shape",a.shape,b.shape); continue
    dd=np.abs(a-b)
    print(k,"n",a.size,"maxdiff",dd.max(),"nz",np.count_nonzero(dd),"sum",a.sum(),b.sum())
# E chain compare
de=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_e_jpsi_v7_nominal_nominal.npz")
me=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_chain_e_jpsi_A.npz")
ga=de["global_bin"].astype(np.int64); wa=de["weight"].astype(np.float64)
gb_=me["global_bin"].astype(np.int64); wb=me["weight"].astype(np.float64)
print("E stored",ga.size,"mine",gb_.size)
print("gb prefix equal",np.array_equal(ga[:min(ga.size,gb_.size)],gb_[:min(ga.size,gb_.size)]) if ga.size==gb_.size else "size differs")
