
import sys, json, warnings
from pathlib import Path
import numpy as np, torch
ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_stages\tut_stage")
sys.path.insert(0, str(ROOT / "src"))
from dimuon_anchor import RESONANCES, kin_from_muons, rebuild_at_mass_4vec, measure_anchor
from dimuon_anchor.api import load_response
from dimuon_anchor.fastsim import pair_observables
from dimuon_anchor.neural_response import soft_core_sigma

z = np.load(ROOT / "data/fixture/part-0000.npz")
pairs = {k: z[k].astype(float) for k in ("pt1","eta1","phi1","q1","pt2","eta2","phi2","q2")}
m = z["m"]; in_jpsi = (m >= 2.55) & (m < 3.5)
model = load_response(device="cpu")
pdg = float(RESONANCES["jpsi"].mass)
rng = np.random.default_rng(20261105)

sel = np.where(in_jpsi)[0]
mu1, mu2 = rebuild_at_mass_4vec(pairs["pt1"][sel], pairs["eta1"][sel], pairs["phi1"][sel],
                                 pairs["pt2"][sel], pairs["eta2"][sel], pairs["phi2"][sel], pdg)
k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    s1 = model.sample(k1["pt"], k1["eta"], k1["phi"], np.sign(pairs["q1"][sel]), rng=rng)
    s2 = model.sample(k2["pt"], k2["eta"], k2["phi"], np.sign(pairs["q2"][sel]), rng=rng)
keep = s1["in_domain"] & s2["in_domain"]
obs = pair_observables(s1["reco_pt"][keep], s1["reco_eta"][keep], s1["reco_phi"][keep],
                       s2["reco_pt"][keep], s2["reco_eta"][keep], s2["reco_phi"][keep])
mreco = obs["m"]
pt1r, eta1r = s1["reco_pt"][keep], s1["reco_eta"][keep]
pt2r, eta2r = s2["reco_pt"][keep], s2["reco_eta"][keep]
abseta = 0.5*(np.abs(eta1r)+np.abs(eta2r)); apt = 0.5*(pt1r+pt2r)
ie = np.clip(np.searchsorted(measure_anchor.ETA_EDGES, abseta, side="right")-1, 0, 3)
ip = np.clip(np.searchsorted(measure_anchor.PT_EDGES, apt, side="right")-1, 0, 4)

import pandas as pd
anchors = pd.read_csv(ROOT / "data/anchors_jpsi_v1.csv")
anchors = anchors.set_index(["ieta","ipt"])
edges = np.arange(2.55, 3.60 + 1e-9, 0.005); centers = 0.5*(edges[:-1]+edges[1:])
region = measure_anchor.REGIONS["jpsi"]
rows = []
for ci, cj in [(0,2),(1,2),(2,2),(0,3),(1,3),(3,2),(2,3),(3,3)]:
    mask = (ie == ci) & (ip == cj)
    if mask.sum() < 1500: 
        print("too few", ci, cj, mask.sum()); continue
    soft = float(soft_core_sigma(torch.as_tensor(mreco[mask], dtype=torch.float64), pdg)[0])
    h, _ = np.histogram(mreco[mask], bins=edges)
    fit = measure_anchor.fit_slice(h, centers, region, pdg=pdg)["fit"]
    ad = float(anchors.loc[(ci,cj), "sigma_MeV"])
    rows.append(dict(cell=(ci,cj), n_sim=int(mask.sum()), sigma_data=ad,
                     soft=soft*1e3, gauss=fit["sigma"]*1e3 if fit else float("nan"),
                     r_soft=soft*1e3/ad, r_gauss=(fit["sigma"]*1e3/ad) if fit else float("nan")))
df = pd.DataFrame(rows)
print(df.round(3).to_string(index=False))
print("median r_soft", round(df.r_soft.median(), 4), "median r_gauss", round(df.r_gauss.median(), 4))
