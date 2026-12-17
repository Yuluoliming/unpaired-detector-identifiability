
import sys, json, time, hashlib
from pathlib import Path
import numpy as np
ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
sys.path.insert(0, str(ROOT / "code"))
import importlib.util
spec = importlib.util.spec_from_file_location("vh", ROOT / "code" / "ml" / "validate_hist.py")
vh = importlib.util.module_from_spec(spec); spec.loader.exec_module(vh)
from ml.fastsim import FastSimulator

summ = json.loads((ROOT/"results"/"anchoring"/"summary.json").read_text(encoding="utf-8"))
anchor = {}
for r, sp in summ["regions"].items():
    for s in sp["slices"]:
        if not s.get("usable"): continue
        ie = int(np.clip(np.searchsorted(vh.ETA_EDGES, 0.5*(s["abseta"][0]+s["abseta"][1]), side="right")-1,0,3))
        ip = int(np.clip(np.searchsorted(vh.PT_EDGES, 0.5*(s["apt"][0]+s["apt"][1]), side="right")-1,0,4))
        anchor[(r,ie,ip)] = s["fit"]["sigma"]

hz = np.load(ROOT/"work"/"hists"/"anchor_mass_hists.npz")
h = hz["h_jpsi"]; edges = hz["m_edges_jpsi"]; centers = 0.5*(edges[:-1]+edges[1:])
m0 = vh.RESONANCES["jpsi"].mass
t0=time.time()
sim = FastSimulator(str(ROOT/"results"/"ml"/"neural_response_seed40_100.pt"), device="cpu", seed=vh.SIM_SEED)
print("model load", round(time.time()-t0,1), flush=True)
t0=time.time()
kin = vh.load_kinematics(float(edges[0]), float(edges[-1]), 16_000_000, "all")
print("kin load", round(time.time()-t0,1), "n", len(kin["pt1"]), flush=True)
abseta = 0.5*(np.abs(kin["eta1"])+np.abs(kin["eta2"]))
apt = 0.5*(kin["pt1"]+kin["pt2"])
rng = np.random.default_rng(vh.RNG_SEED)
for ie in range(4):
    ip=4
    hd = h[:,ie,ip].astype(np.float64); n_data=int(hd.sum())
    idx = np.flatnonzero((abseta>=vh.ETA_EDGES[ie])&(abseta<vh.ETA_EDGES[ie+1])&(apt>=vh.PT_EDGES[ip])&(apt<vh.PT_EDGES[ip+1]))
    fd = vh.fit_peak(hd, centers, 2.60,3.55,m0)
    a = anchor.get(("jpsi",ie,ip))
    print("cell",ie,ip,"n_data",n_data,"n_kin",idx.size,"fit",None if fd is None else fd["sigma"],"anchor",a, flush=True)
    if fd is None or a is None: continue
    r = vh.simulate_slice(sim, kin, idx, m0, 120000, rng, 0.0)
    hs = np.histogram(r["m"], bins=edges)[0].astype(np.float64)
    nb=hd.size; kk=max(3,int(0.15*nb)); bkg=float(np.median(np.r_[hd[:kk],hd[-kk:]]))
    signal=fd["A"]*fd["sigma"]*np.sqrt(2*np.pi)/fd["binw"]
    hs=hs*(signal/max(hs.sum(),1.0))+bkg
    fs=vh.fit_peak(hs,centers,2.60,3.55,m0)
    print("   sim sigma",None if fs is None else fs["sigma"],"ratio",None if fs is None else fs["sigma"]/fd["sigma"], flush=True)
print("total", round(time.time()-t0,1))
