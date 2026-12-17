
import sys, json, warnings
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src\dimuon_anchor_release")
sys.path.insert(0, str(ROOT / "src"))
from dimuon_anchor import RESONANCES, kin_from_muons, rebuild_at_mass_4vec
from dimuon_anchor import measure_anchor
from dimuon_anchor.fastsim import pair_observables
from dimuon_anchor.api import load_response
from dimuon_anchor.neural_response import soft_core_sigma

z = np.load(ROOT / "data/fixture/part-0000.npz")
m = z["m"]; pt1=z["pt1"].astype(float); eta1=z["eta1"].astype(float); phi1=z["phi1"].astype(float)
pt2=z["pt2"].astype(float); eta2=z["eta2"].astype(float); phi2=z["phi2"].astype(float)
sel=(m>=2.55)&(m<3.5)
abseta=0.5*(np.abs(eta1)+np.abs(eta2)); apt=0.5*(pt1+pt2)
ie=np.clip(np.searchsorted(measure_anchor.ETA_EDGES,abseta,side="right")-1,0,3)
ip=np.clip(np.searchsorted(measure_anchor.PT_EDGES,apt,side="right")-1,0,4)
spec={"fit":measure_anchor.REGIONS["jpsi"]["fit"],"sb":measure_anchor.REGIONS["jpsi"]["sb"]}
edges=np.arange(2.55,3.60+1e-9,0.005); centers=0.5*(edges[:-1]+edges[1:])
pdg=RESONANCES["jpsi"].mass
resp=load_response(device="cpu"); rng=np.random.default_rng(7)
mask=sel&(ie==0)&(ip==2)
md=m[mask]
hd,_=np.histogram(md,bins=edges)
fd=measure_anchor.fit_slice(hd,centers,spec,pdg=pdg)
sw_d=measure_anchor.sideband_width(centers,hd,spec["sb"])
mu1,mu2=rebuild_at_mass_4vec(pt1[mask],eta1[mask],phi1[mask],pt2[mask],eta2[mask],phi2[mask],pdg)
k1,k2=kin_from_muons(mu1),kin_from_muons(mu2)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    s1=resp.sample(k1["pt"],k1["eta"],k1["phi"],+1,rng=rng)
    s2=resp.sample(k2["pt"],k2["eta"],k2["phi"],-1,rng=rng)
dom=s1["in_domain"]&s2["in_domain"]
ms=pair_observables(s1["reco_pt"][dom],s1["reco_eta"][dom],s1["reco_phi"][dom],s2["reco_pt"][dom],s2["reco_eta"][dom],s2["reco_phi"][dom])["m"]
hs,_=np.histogram(ms,bins=edges)
fs=measure_anchor.fit_slice(hs,centers,spec,pdg=pdg)
sw_s=measure_anchor.sideband_width(centers,hs,spec["sb"])
def scs(x):
    return float(soft_core_sigma(torch.as_tensor(x,dtype=torch.float64), float(pdg))[0])
print("DATA  fit sigma %.4f  mu %.4f  sideband hw %.4f  soft_core %.4f  n=%d" % (fd["fit"]["sigma"],fd["fit"]["mu"],sw_d["half_width"],scs(md),len(md)))
print("SIM   fit sigma %.4f  mu %.4f  sideband hw %.4f  soft_core %.4f  n=%d" % (fs["fit"]["sigma"],fs["fit"]["mu"],sw_s["half_width"],scs(ms),len(ms)))
print("true_train_target (0,2) sigma_meas 0.0234358")
print("data mu vs sim mu", fd["fit"]["mu"], fs["fit"]["mu"])
print("quantiles data", np.percentile(md,[10,25,50,75,90]))
print("quantiles sim ", np.percentile(ms,[10,25,50,75,90]))
# now evaluate soft core on data with different windows
for hw in (0.02,0.03,0.05):
    print("soft_core hw", hw, "data", float(soft_core_sigma(torch.as_tensor(md,dtype=torch.float64),float(pdg),half_width=hw*float(pdg))[0]),
          "sim", float(soft_core_sigma(torch.as_tensor(ms,dtype=torch.float64),float(pdg),half_width=hw*float(pdg))[0]))

