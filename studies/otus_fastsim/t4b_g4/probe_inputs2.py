import os, sys, glob
import numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim import api, schema

ZP = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
UPS = r"D:\otus_program_data\otus_fastsim\priors\ups1s_v1.npz"
COLS = ["m","pt","y","pt1","eta1","phi1","q1","pt2","eta2","phi2","q2"]

def load(path, state):
    out = {}
    with np.load(path, allow_pickle=False) as d:
        files = set(d.files)
        for c in COLS:
            key = state + "__" + c if state + "__" + c in files else c
            out[c] = np.asarray(d[key], dtype=np.float64)
    return out

def probe(name, p):
    print("==", name, "n=", len(p["m"]))
    for c in ("pt1","pt2","pt","eta1","eta2"):
        v = p[c]
        print(f"  {c}: min={v.min():.6g} max={v.max():.6g} n<=0={(v<=0).sum()} nonfinite={(~np.isfinite(v)).sum()}")
    q1 = np.unique(p["q1"]); q2 = np.unique(p["q2"])
    print("  q1 uniq:", q1[:5], "q2 uniq:", q2[:5], "m>0:", (p["m"]>0).sum(), "m min:", p["m"].min())

for st in ("jpsi","psi2s","ups1s"):
    probe(st, load(ZP, st))
probe("ups1s_v1", load(UPS, "ups1s"))

# api acceptance test on a tiny slice
p = load(ZP, "jpsi")
n = 5
try:
    r = api.sample(p["q1"][:n], p["pt1"][:n], p["eta1"][:n], p["phi1"][:n], seed=1)
    print("api ok, flags", r["flags"].ravel(), "pt_reco", r["pt_reco"].ravel())
except Exception as e:
    print("api raised:", type(e).__name__, e)

print("fsr files:", sorted(os.path.basename(x) for x in glob.glob(r"D:\otus_program_data\otus_fastsim\priors\fsr_v1\*.npz")))
print("driver_done:", os.path.exists(r"D:\otus_program_data\otus_fastsim\priors\fsr_v1\DRIVER_DONE"))
