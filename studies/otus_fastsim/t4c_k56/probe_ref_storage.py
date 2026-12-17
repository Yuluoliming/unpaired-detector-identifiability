
import numpy as np, os
p = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
z = np.load(p)
for st in ("jpsi","psi2s","ups1s"):
    n = z[st+"__pt1"].size
    pt1=z[st+"__pt1"]; eta1=z[st+"__eta1"]; pt2=z[st+"__pt2"]; eta2=z[st+"__eta2"]
    keep=(pt1>2.5)&(np.abs(eta1)<2.5)&(pt2>2.5)&(np.abs(eta2)<2.5)
    print(st, "n", n, "storage", int(keep.sum()), "frac", round(float(keep.mean()),4))
    abseta=0.5*(np.abs(eta1)+np.abs(eta2)); apt=0.5*(pt1+pt2)
    ETA=np.array([0,0.6,1.2,1.8,2.4]); PT=np.array([3.5,5,8,15,40,200])
    ie=np.clip(np.searchsorted(ETA,abseta[keep],side="right")-1,0,3)
    ip=np.clip(np.searchsorted(PT,apt[keep],side="right")-1,0,4)
    for i in range(4):
        print("  e%d"%i, [int(((ie==i)&(ip==j)).sum()) for j in range(5)])
