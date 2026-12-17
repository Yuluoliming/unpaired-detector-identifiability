r"""Extract OTUS Upsilon(1S) reference kinematics from the read-only HDF5.

Run with py -3.10 (h5py is not installed in the repo venv).
Selection: FDL/component_id == 0 (upsilon1s).
FDL/zData columns (float32, GeV): mu_minus_px, py, pz, E, mu_plus_px, py, pz, E.
Output: work/t4b_g4_work/otus_ups1s_kin.npz  (m, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2)
"""

import os

import h5py
import numpy as np

H5 = r"D:\otus_program_data\otus\data\upsilon_prior_continuumReweighted.hdf5"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "work", "t4b_g4_work", "otus_ups1s_kin.npz")

M_MU = 0.1056583755


def kine(px, py, pz):
    pt = np.hypot(px, py)
    eta = np.arcsinh(pz / pt)
    phi = np.arctan2(py, px)
    return pt, eta, phi


with h5py.File(H5, "r") as f:
    print("top keys:", list(f.keys()))
    fdl = f["FDL"]
    print("FDL keys:", list(fdl.keys()))
    cid = np.asarray(fdl["component_id"][...])
    print("component_id:", cid.shape, cid.dtype)
    uniq, cnt = np.unique(cid, return_counts=True)
    print("component_id values/counts:", list(zip(uniq.tolist(), cnt.tolist())))
    z = fdl["zData"]
    print("zData:", z.shape, z.dtype)
    d = np.asarray(z[...], dtype=np.float64)
    print("zData finite:", bool(np.all(np.isfinite(d))), "E min:", float(d[:, [3, 7]].min()))

sel = np.flatnonzero(cid == 0)
print("selected rows:", sel.size)
d = d[sel]

pm = d[:, 0:3]
em = d[:, 3]
pp = d[:, 4:7]
ep = d[:, 7]

pt1, eta1, phi1 = kine(pm[:, 0], pm[:, 1], pm[:, 2])
pt2, eta2, phi2 = kine(pp[:, 0], pp[:, 1], pp[:, 2])

px = pm[:, 0] + pp[:, 0]
py = pm[:, 1] + pp[:, 1]
pz = pm[:, 2] + pp[:, 2]
e = em + ep
m = np.sqrt(np.clip(e * e - (px * px + py * py + pz * pz), 0.0, None))

# mass rebuilt from the (pt, eta, phi, m_mu) representation must reproduce the 4-vector mass
px2 = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
py2 = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
pz2 = pt1 * np.sinh(eta1) + pt2 * np.sinh(eta2)
e2 = (np.sqrt((pt1 * np.cosh(eta1)) ** 2 + M_MU ** 2)
      + np.sqrt((pt2 * np.cosh(eta2)) ** 2 + M_MU ** 2))
m2 = np.sqrt(np.clip(e2 * e2 - (px2 * px2 + py2 * py2 + pz2 * pz2), 0.0, None))
print("max |m_repr - m_4vec|:", float(np.max(np.abs(m2 - m))))
print("pt min (mu-):", float(pt1.min()), " pt min (mu+):", float(pt2.min()))
print("eta1 range:", float(eta1.min()), float(eta1.max()))
print("m percentiles [0,1,50,99,100]:", np.percentile(m, [0, 1, 50, 99, 100]))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez(OUT,
         m=m, pt1=pt1, eta1=eta1, phi1=phi1, q1=np.full(sel.size, -1.0),
         pt2=pt2, eta2=eta2, phi2=phi2, q2=np.full(sel.size, 1.0),
         m_4vec=m, m_from_repr=m2,
         component_id=np.int32(0))
print("wrote", OUT, os.path.getsize(OUT), "bytes")
print("OTUS_EXTRACT_OK")
