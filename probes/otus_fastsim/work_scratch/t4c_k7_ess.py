import h5py, numpy as np
pa = r"D:\otus_program_data\otus\data\upsilon_prior_continuumReweighted.hdf5"
pb = r"D:\otus_program_data\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5"
za = h5py.File(pa,"r")["FDL/zData"][:]; ca = h5py.File(pa,"r")["FDL/component_id"][:]
zb = h5py.File(pb,"r")["FDL/zData"][:]; cb = h5py.File(pb,"r")["FDL/component_id"][:]
# map each A row to its B row via bytes key
idx = {}
for i in range(len(zb)):
    idx[zb[i].tobytes()] = i
mapA = np.fromiter((idx[za[i].tobytes()] for i in range(len(za))), dtype=np.int64, count=len(za))
uniq, counts = np.unique(mapA, return_counts=True)
print("B rows used:", len(uniq), "of", len(zb))
print("multiplicity: max", counts.max(), "mean over used", counts.mean())
print("ESS =", round(float(len(za))**2/float(np.sum(counts.astype(np.float64)**2)), 1))
# multiplicity histogram buckets
import collections
h = collections.Counter(counts.tolist())
print("multiplicity hist (top):", sorted(h.items())[:8], "...", sorted(h.items())[-5:])
# per-component: A ids drawn from which B ids
for c in [0,1,2,3]:
    m = ca==c
    ids = np.unique(cb[mapA[m]])
    print("A comp", c, "n", int(m.sum()), "drawn B ids", ids.tolist())
