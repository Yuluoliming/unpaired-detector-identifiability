
import sys, warnings, json
from pathlib import Path
import numpy as np, torch
ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_stages\tut_stage")
sys.path.insert(0, str(ROOT / "src"))
from dimuon_anchor import RESONANCES, kin_from_muons, rebuild_at_mass_4vec, measure_anchor
from dimuon_anchor.fastsim import pair_observables
from dimuon_anchor.api import load_response
from dimuon_anchor.neural_response import soft_core_sigma

manifest = json.loads((ROOT/"data/fixture/manifest.json").read_text())
z = np.load(ROOT/"data/fixture/part-0000.npz")
P = {k: z[k].astype(float) for k in ("pt1","eta1","phi1","q1","pt2","eta2","phi2","q2")}
m = z["m"]; sel = (m>=2.55)&(m<3.5)
abseta = 0.5*(np.abs(P["eta1"])+np.abs(P["eta2"])); apt = 0.5*(P["pt1"]+P["pt2"])
ie = np.clip(np.searchsorted(measure_anchor.ETA_EDGES,abseta,side="right")-1,0,3)
ip = np.clip(np.searchsorted(measure_anchor.PT_EDGES,apt,side="right")-1,0,4)
print("q1 uniques", np.unique(P["q1"]), "q2 uniques", np.unique(P["q2"]))
pdg = RESONANCES["jpsi"].mass
resp = load_response(device="cpu")

def sim_soft(mask, charges, seed):
    mu1,mu2 = rebuild_at_mass_4vec(P["pt1"][mask],P["eta1"][mask],P["phi1"][mask],P["pt2"][mask],P["eta2"][mask],P["phi2"][mask],pdg)
    k1,k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if charges == "actual":
            s1 = resp.sample(k1["pt"],k1["eta"],k1["phi"],np.sign(P["q1"][mask]),rng=rng)
            s2 = resp.sample(k2["pt"],k2["eta"],k2["phi"],np.sign(P["q2"][mask]),rng=rng)
        else:
            s1 = resp.sample(k1["pt"],k1["eta"],k1["phi"],np.ones(mask.sum()),rng=rng)
            s2 = resp.sample(k2["pt"],k2["eta"],k2["phi"],-np.ones(mask.sum()),rng=rng)
    keep = s1["in_domain"] & s2["in_domain"]
    ms = pair_observables(s1["reco_pt"][keep],s1["reco_eta"][keep],s1["reco_phi"][keep],s2["reco_pt"][keep],s2["reco_eta"][keep],s2["reco_phi"][keep])["m"]
    return float(soft_core_sigma(torch.as_tensor(ms,dtype=torch.float64), float(pdg))[0])*1e3, keep.mean()

for (i,j) in [(3,3),(3,2),(0,2)]:
    mask = sel&(ie==i)&(ip==j)
    print("cell", (i,j), "n", int(mask.sum()))
    for ch in ("actual","pm"):
        vals = [sim_soft(mask,ch,seed)[0] for seed in (20261105, 1, 2, 3, 4)]
        print("  charges", ch, "soft MeV:", np.round(vals,2), "mean %.2f"%(np.mean(vals)), "std %.2f"%(np.std(vals)))
