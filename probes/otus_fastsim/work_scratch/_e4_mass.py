
import json, numpy as np, h5py
base = r"C:\Users\AhrixMarin\Desktop"
p1 = base + r"\otus\data\upsilon_prior_continuumReweighted.hdf5"
p2 = base + r"\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5"
with h5py.File(p1,"r") as f:
    a1 = dict(f.attrs); z1=f["FDL/zData"][:]; c1=f["FDL/component_id"][:]
with h5py.File(p2,"r") as f:
    a2 = dict(f.attrs)
for k in sorted(a1):
    if k in ("columns",): continue
    print(f"[{k}] reweighted={str(a1.get(k))[:260]}")
    if k in a2 and str(a2[k]) != str(a1[k]):
        print(f"    raw={str(a2.get(k))[:260]}")
# mass histogram of 1S component in both
def mass(cid,z,lab):
    d=z[cid==0]; pm=d[:,0:4]+d[:,4:8]
    m=np.sqrt(np.maximum(pm[:,3]**2-np.sum(pm[:,:3]**2,axis=1),0))
    edges=np.array([8.5,9.0,9.2,9.3,9.35,9.4,9.44,9.46,9.48,9.55,9.7,10.0,11.5])
    h,_=np.histogram(m,edges); print(lab, "n=",m.size,"frac<h:", dict(zip([f"{a}-{b}" for a,b in zip(edges[:-1],edges[1:])], np.round(h/m.size,4).tolist())))
    return m
m1=mass(c1,z1,"rw  ")
with h5py.File(p2,"r") as f:
    z2=f["FDL/zData"][:]; c2=f["FDL/component_id"][:]
m2=mass(c2,z2,"raw ")
print("rw vs raw 1S identical:", m1.size==m2.size and np.allclose(np.sort(m1),np.sort(m2)))
