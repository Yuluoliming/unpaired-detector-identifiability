import numpy as np, json, os, time
p = r"D:/otus_program_data/dimuon_anchor/release_artifacts/data/fixture/part-0000.npz"
print("fixture mtime", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p))))
d = np.load(p)
print("keys", d.files)
m = d["m"]; pt1=d["pt1"]; pt2=d["pt2"]; eta1=d["eta1"]; eta2=d["eta2"]
print("n_pairs", len(m), "m range", m.min(), m.max())
for lo,hi,name in [(2.55,3.5,"jpsi"),(3.5,4.1,"psi2s"),(9.0,9.92,"ups1s")]:
    sel = (m>=lo)&(m<hi)
    print(name, "n=", sel.sum())
# per-cell counts for jpsi
import numpy as np
eta_edges=np.array([0.0,0.6,1.2,1.8,2.4]); pt_edges=np.array([3.5,5.0,8.0,15.0,40.0,200.0])
abseta=0.5*(np.abs(eta1)+np.abs(eta2)); apt=0.5*(pt1+pt2)
ie=np.clip(np.searchsorted(eta_edges, abseta, side="right")-1,0,3)
ip=np.clip(np.searchsorted(pt_edges, apt, side="right")-1,0,4)
sel=(m>=2.55)&(m<3.5)
import collections
cnt=collections.Counter(zip(ie[sel],ip[sel]))
print("jpsi cell counts (eta,pt):", sorted(cnt.items(), key=lambda kv:-kv[1])[:12])
print("n cells nonempty", len(cnt))
# mass window yields per cell in fit range 2.6-3.55
sel2=(m>=2.60)&(m<3.55)
cnt2=collections.Counter(zip(ie[sel2],ip[sel2]))
print("jpsi fit-window counts top:", sorted(cnt2.items(), key=lambda kv:-kv[1])[:8])
print("---- summary.json ----")
s=r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json"
print("exists", os.path.exists(s), os.path.getsize(s) if os.path.exists(s) else -1)
print("---- work ----")
w=r"work"
print("datasets", os.path.isdir(os.path.join(w,"datasets","dimuon_pairs_v1")))
print("hists", os.path.exists(os.path.join(w,"hists","anchor_mass_hists.npz")))
