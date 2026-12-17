
import json, sys, numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\src")
from otus_fastsim.anchors import fit as af
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\W3_upsilon_full.json"
d = json.load(open(p, encoding="utf-8"))
c = d["cells"]["e0_p2"]
print({v: (c[v]["method"], round(c[v]["objective"],3), round(c[v]["chi2_ndf"],3)) for v in ("pred_plain","pred_massratio")})
base = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r2_w3_hist"
h = {k: np.load(base + r"\ups1s_%s_%s.npz" % (k[0], k[1])) for k in
     [("1S","plain"),("2S","plain"),("3S","plain"),("1S","massratio"),("2S","massratio"),("3S","massratio")]}
cid = 2
for comp in ("1S","2S","3S"):
    a = h[(comp,"plain")]["hist"][cid]; b = h[(comp,"massratio")]["hist"][cid]
    print(comp, "sum", round(a.sum(),1), round(b.sum(),1), "max|d|", np.abs(a-b).max(), "rel L1", np.abs(a-b).sum()/a.sum())
    edges = h[(comp,"plain")]["edges"]; x = 0.5*(edges[:-1]+edges[1:])
    for name, arr in (("plain",a),("mr",b)):
        if arr.sum() <= 0: continue
        w = arr/arr.sum()
        m = (x*w).sum(); s = np.sqrt(((x-m)**2*w).sum())
        print("   ", name, "mean %.5f sd %.5f" % (m, s), "peak", x[int(np.argmax(arr))])
