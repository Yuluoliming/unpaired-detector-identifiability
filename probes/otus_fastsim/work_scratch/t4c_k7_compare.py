"""K7: verify A = resampled B (same float32 rows), per component."""
import numpy as np, h5py, json

A = r"D:\otus_program_data\otus\data\upsilon_prior_continuumReweighted.hdf5"
B = r"D:\otus_program_data\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5"

def load(p):
    with h5py.File(p, "r") as f:
        return np.asarray(f["FDL/zData"]), np.asarray(f["FDL/component_id"])

za, ca = load(A)
zb, cb = load(B)
print("shapes", za.shape, za.dtype, zb.shape, zb.dtype)
vA = np.ascontiguousarray(za).view(np.dtype((np.void, 32))).ravel()
vB = np.ascontiguousarray(zb).view(np.dtype((np.void, 32))).ravel()
order = np.argsort(vB, kind="stable")
sB = vB[order]
pos = np.searchsorted(sB, vA)
pos = np.minimum(pos, len(sB)-1)
pos = np.clip(pos, 0, len(sB) - 1)
found = sB[pos] == vA
print(json.dumps({
  "n_A": int(len(vA)),
  "n_A_rows_found_in_B": int(found.sum()),
  "frac": float(found.mean()),
  "n_unique_A": int(len(np.unique(vA))),
  "n_unique_B": int(len(np.unique(vB))),
}, indent=2))
# per-component membership
for cid in [0, 1, 2, 3]:
    m = ca == cid
    print("A comp", cid, "n", int(m.sum()), "found", int(found[m].sum()), "expected B comp?",
          {"0": 0, "1": 1, "2": 2, "3": 3}[str(cid)])
# does A's event multiset ⊆ B for signal comps, and check B component ids of matched rows
bids = cb[order][pos]
for cid in [0, 1, 2, 3]:
    m = ca == cid
    vals, cnts = np.unique(bids[m & found], return_counts=True)
    print("A comp", cid, "-> B comp ids", dict(zip(vals.tolist(), cnts.tolist())))
