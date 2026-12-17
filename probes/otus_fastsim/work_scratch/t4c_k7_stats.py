import h5py, numpy as np, json, hashlib
p = r"D:\otus_program_data\otus\data\cms_jpsi_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_3p0369_3p1569_1M_reweighted.hdf5"
with h5py.File(p, "r") as f:
    z = f["FDL/zData"][:]
    cid = f["FDL/component_id"][:]
print("shape", z.shape, "dtype", z.dtype)
u = np.unique(z, axis=0)
print("unique rows", len(u), "of", len(z))
for c in np.unique(cid):
    m = cid == c
    uc = np.unique(z[m], axis=0)
    print("component", int(c), "n", int(m.sum()), "unique", len(uc), "repeat factor", round(float(m.sum())/len(uc),3))
