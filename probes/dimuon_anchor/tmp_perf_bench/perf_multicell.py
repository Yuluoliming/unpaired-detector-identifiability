
import sys, json, warnings
from pathlib import Path
import numpy as np, torch, pandas as pd

ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src\dimuon_anchor_release")
sys.path.insert(0, str(ROOT / "src"))
from dimuon_anchor import RESONANCES, kin_from_muons, rebuild_at_mass_4vec
from dimuon_anchor import measure_anchor
from dimuon_anchor.fastsim import pair_observables
from dimuon_anchor.api import load_response
from dimuon_anchor.neural_response import soft_core_sigma

z = np.load(ROOT / "data/fixture/part-0000.npz")
m = z["m"]; P = {k: z[k].astype(float) for k in ("pt1","eta1","phi1","pt2","eta2","phi2")}
sel=(m>=2.55)&(m<3.5)
abseta=0.5*(np.abs(P["eta1"])+np.abs(P["eta2"])); apt=0.5*(P["pt1"]+P["pt2"])
ie=np.clip(np.searchsorted(measure_anchor.ETA_EDGES,abseta,side="right")-1,0,3)
ip=np.clip(np.searchsorted(measure_anchor.PT_EDGES,apt,side="right")-1,0,4)
counts={(i,j): int(np.count_nonzero(sel&(ie==i)&(ip==j))) for i in range(4) for j in range(5)}
top=sorted(counts.items(), key=lambda kv:-kv[1])[:8]
anchors=pd.read_csv(ROOT/"data/anchors_jpsi_v1.csv").set_index(["ieta","ipt"])
spec={"fit":measure_anchor.REGIONS["jpsi"]["fit"],"sb":measure_anchor.REGIONS["jpsi"]["sb"]}
pdg=RESONANCES["jpsi"].mass
resp=load_response(device="cpu"); rng=np.random.default_rng(11)
rows=[]
for (i,j),ncell in top:
    mask=sel&(ie==i)&(ip==j)
    md=m[mask]
    edges=np.arange(2.55,3.60+1e-9,0.005); centers=0.5*(edges[:-1]+edges[1:])
    hd,_=np.histogram(md,bins=edges)
    fd=measure_anchor.fit_slice(hd,centers,spec,pdg=pdg)
    mu1,mu2=rebuild_at_mass_4vec(P["pt1"][mask],P["eta1"][mask],P["phi1"][mask],P["pt2"][mask],P["eta2"][mask],P["phi2"][mask],pdg)
    k1,k2=kin_from_muons(mu1),kin_from_muons(mu2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s1=resp.sample(k1["pt"],k1["eta"],k1["phi"],+1,rng=rng)
        s2=resp.sample(k2["pt"],k2["eta"],k2["phi"],-1,rng=rng)
    dom=s1["in_domain"]&s2["in_domain"]
    ms=pair_observables(s1["reco_pt"][dom],s1["reco_eta"][dom],s1["reco_phi"][dom],s2["reco_pt"][dom],s2["reco_eta"][dom],s2["reco_phi"][dom])["m"]
    hs,_=np.histogram(ms,bins=edges)
    fs=measure_anchor.fit_slice(hs,centers,spec,pdg=pdg)
    sc=float(soft_core_sigma(torch.as_tensor(ms,dtype=torch.float64), float(pdg))[0])
    csvsig = float(anchors.loc[(i,j),"sigma_MeV"]) if (i,j) in anchors.index else float("nan")
    rows.append(dict(ieta=i,ipt=j,n=ncell,dom_frac=dom.mean(),
        sig_fit=fd["fit"]["sigma"]*1e3, csv=csvsig,
        sig_sim_fit=fs["fit"]["sigma"]*1e3, sim_soft=sc*1e3,
        r_fit=fs["fit"]["sigma"]/fd["fit"]["sigma"], r_soft=sc/fd["fit"]["sigma"]))
df=pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("sim fit vs soft ratio", (df.sig_sim_fit/df.sim_soft).round(3).tolist())

