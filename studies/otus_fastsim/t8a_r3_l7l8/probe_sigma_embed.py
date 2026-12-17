import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim.closure.embedchain import embed_pairs

def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

region = "jpsi"
v2 = load(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json")
cells_v2 = v2["data_tables"][region]["cells"]
sig_a = {}
for label, c in cells_v2.items():
    if not c.get("usable"):
        continue
    p = c["nominal"]["params"]
    sig_a[label] = float(p["sigma"] if isinstance(p, dict) else p[2])
u4 = load(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json")
print("U4 cells keys:", list(u4.get("cells", {})))
cj = u4["cells"].get(region)
sig_b = {}
if cj:
    for label, c in cj.items():
        nom = c["nominal"]; p = nom["params"]
        print(label, "keys", list(p)[:8])
        break
print("n sig_a", len(sig_a), "sample", list(sig_a.items())[:3])

# build sigma_by_cell dict from labels
import otus_fastsim.anchors.cells as cellgrid
d = np.load(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/conia_pseudo_jpsi.npz")
print("pseudo keys", list(d.files)[:8])
reco = dict(pt1=d["reco_pt1"], eta1=d["reco_eta1"], phi1=d["reco_phi1"], q1=d["reco_q1"],
            pt2=d["reco_pt2"], eta2=d["reco_eta2"], phi2=d["reco_phi2"], q2=d["reco_q2"])
def run(sig_by_label, tag):
    sbc = {}
    for label, s in sig_by_label.items():
        ieta = int(label.split("_")[0][1:]); ipt = int(label.split("_")[1][1:])
        sbc[cellgrid.cell_index(ieta, ipt)] = s
    out = embed_pairs(**reco, region=region, sigma_by_cell=sbc,
                      rng=np.random.default_rng(20261107), fsr=None,
                      variant="nominal", mass=3.0969)
    print(tag, "n_sel", out.diag["n_selected"], "n_peak", out.diag["n_peak"],
          "n_sideband", out.diag["n_sideband"], "sumw", out.diag["sum_weight"],
          "outgrid", out.diag["n_out_of_grid"])
    print(tag, "cells", {k: (v["n_peak"], v["n_sideband"]) for k, v in sorted(out.diag["cells"].items(), key=lambda kv: int(kv[0]))})
    return out
a = run(sig_a, "V2")
# U4 candidate only if it has same label structure
if cj:
    for label, c in cj.items():
        nom = c.get("nominal") or {}
        p = nom.get("params") or {}
        # try sigma_1S / sigma / p2
        s = None
        for key in ("sigma", "sigma_1S"):
            if key in p:
                s = float(p[key]); break
        if s is None and isinstance(p, (list, tuple)) and len(p) > 2:
            s = float(p[2])
        if s is not None:
            sig_b[label] = s
    if sig_b:
        run(sig_b, "U4")
print("REFERENCE: n_sel 14014 n_peak 13825 n_sideband 189 sumw 13636 outgrid 6391")
