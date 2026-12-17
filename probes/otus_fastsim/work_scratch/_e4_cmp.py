
import json, numpy as np, h5py
from scipy import stats

base = r"C:\Users\AhrixMarin\Desktop"
npz = np.load(base + r"\dimuon_anchor\work\zpriors\dimuon_zprior.npz")
u = {c: npz["ups1s__" + c] for c in ("m","pt","y","pt1","eta1","phi1","q1","pt2","eta2","phi2","q2")}
n_a = u["m"].size
print("dimuon ups1s n =", n_a, "m median", np.median(u["m"]), "pt median", np.median(u["pt"]))

def load_h5(p):
    with h5py.File(p, "r") as f:
        cid = f["FDL/component_id"][:]
        z = f["FDL/zData"][:]
        at = dict(f.attrs)
    return cid, z, at

p1 = base + r"\otus\data\upsilon_prior_continuumReweighted.hdf5"
p2 = base + r"\otus\data\cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5"
c1, z1, a1 = load_h5(p1)
c2, z2, a2 = load_h5(p2)
print("shapes", c1.shape, z1.shape, c2.shape, z2.shape)
print("identical data:", np.array_equal(c1,c2), np.array_equal(z1,z2))
print("component id counts 1:", np.bincount(c1), " 2:", np.bincount(c2))

def kin(cid, z, tag):
    sel = cid == 0
    d = z[sel]
    mm = d[:,0:4]; pp = d[:,4:8]
    # columns: mu_minus px,py,pz,E, mu_plus px,py,pz,E
    pmu = mm + pp
    m = np.sqrt(np.maximum(pmu[:,3]**2 - (pmu[:,0]**2+pmu[:,1]**2+pmu[:,2]**2), 0))
    pt = np.hypot(pmu[:,0], pmu[:,1])
    y = 0.5*np.log((pmu[:,3]+pmu[:,2])/(pmu[:,3]-pmu[:,2]))
    ptm = np.hypot(mm[:,0], mm[:,1]); ptp = np.hypot(pp[:,0], pp[:,1])
    etam = np.arctanh(mm[:,2]/mm[:,3]); etap = np.arctanh(pp[:,2]/pp[:,3])
    return dict(n=int(sel.sum()), m=m, pt=pt, y=y, ptmu=np.concatenate([ptm,ptp]), eta=np.concatenate([etam,etap]), ptm=ptm, ptp=ptp, etam=etam, etap=etap)

b = kin(c1, z1, "otus")
print("otus 1S n =", b["n"], "m median", np.median(b["m"]), "pt median", np.median(b["pt"]))

def qs(x):
    return {f"p{k}": float(np.percentile(x, k)) for k in (1,5,10,25,50,75,90,95,99)}

out = {"anchor_ups1s": {"n": int(n_a), "m": qs(u["m"]), "pt": qs(u["pt"]), "absy": qs(np.abs(u["y"])),
                        "ptmu": qs(np.concatenate([u["pt1"],u["pt2"]])), "abseta": qs(np.abs(np.concatenate([u["eta1"],u["eta2"]])))},
       "otus_ups1s": {"n": b["n"], "m": qs(b["m"]), "pt": qs(b["pt"]), "absy": qs(np.abs(b["y"])),
                      "ptmu": qs(b["ptmu"]), "abseta": qs(np.abs(b["eta"]))}}
tests = {}
for name, x, y in [("pair_pt", u["pt"], b["pt"]), ("pair_absy", np.abs(u["y"]), np.abs(b["y"])),
                   ("muon_pt", np.concatenate([u["pt1"],u["pt2"]]), b["ptmu"]),
                   ("muon_abs_eta", np.abs(np.concatenate([u["eta1"],u["eta2"]])), np.abs(b["eta"])),
                   ("mass", u["m"], b["m"])]:
    s = stats.ks_2samp(x, y)
    tests[name] = {"ks": float(s.statistic), "pvalue": float(s.pvalue), "n1": int(x.size), "n2": int(y.size)}
out["ks"] = tests
print(json.dumps(out, indent=1)[:4000])
json.dump(out, open(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch\e4_ups1s_compare_tmp.json","w"), indent=1)
