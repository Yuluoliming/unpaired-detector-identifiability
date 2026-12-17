
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_stages\tut_stage")
sys.path.insert(0, str(ROOT / "src"))
from dimuon_anchor import measure_anchor, RESONANCES
z = np.load(ROOT/"data/fixture/part-0000.npz")
P = {k: z[k].astype(float) for k in ("pt1","eta1","phi1","q1","pt2","eta2","phi2","q2")}
m = z["m"]; sel = (m>=2.55)&(m<3.5)
abseta = 0.5*(np.abs(P["eta1"])+np.abs(P["eta2"])); apt = 0.5*(P["pt1"]+P["pt2"])
ie = np.clip(np.searchsorted(measure_anchor.ETA_EDGES,abseta,side="right")-1,0,3)
ip = np.clip(np.searchsorted(measure_anchor.PT_EDGES,apt,side="right")-1,0,4)
region = measure_anchor.REGIONS["jpsi"]
edges = np.arange(2.55, 3.60+1e-9, 0.005); centers = 0.5*(edges[:-1]+edges[1:])
pdg = RESONANCES["jpsi"].mass
for (i,j) in [(3,3),(3,2),(2,3),(0,2)]:
    mask = sel&(ie==i)&(ip==j)
    frac = float((P["q1"][mask] > 0).mean())
    print("cell", (i,j), "n", int(mask.sum()), "q1=+1 frac %.3f" % frac)
    for lab, sub in (("q1=+,q2=-", (P["q1"]>0)), ("q1=-,q2=+", (P["q1"]<0))):
        msk = mask & sub
        if msk.sum() < 1500: 
            print("   ", lab, "n", int(msk.sum()), "too few"); continue
        h,_ = np.histogram(m[msk], bins=edges)
        f = measure_anchor.fit_slice(h, centers, region, pdg=pdg)["fit"]
        print("   ", lab, "n", int(msk.sum()), "sigma %.2f MeV" % (f["sigma"]*1e3))
    # also binned by muon order: leading pt
    lead_pt1 = P["pt1"][mask] >= P["pt2"][mask]
    print("   pt1>=pt2 frac %.3f" % float(lead_pt1.mean()),
          "| q1=+1 among pt1>=pt2 %.3f" % float((P["q1"][mask][lead_pt1] > 0).mean()))
