import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bg_layer as B, bg_fitlayer as F
a = np.load(F.OUTN)
keys = ("xc","dc","fc","sc","xw","dw","fw","sw","s0")
for res, cell in (("Z",4),("J",3)):
    r = {k: a["%s_%d_%s" % (res, cell, k)] for k in keys}
    s = F.fit(r, N_m0=r["dw"].sum()*0.9)
    u, A, y = s["u"], None, None
    print(res, cell, "u =", np.array2string(u, precision=3), " ndf", s["ndf"], "chi2", round(s["chi2"],1))
    A, y, nc = F.design(r, r["dw"].sum()*0.9)
    print("   A prior row", A[nc+1], " y prior", y[nc+1])
    print("   ctrl pred (first 4)", np.round((A@u)[:4],1), "data", np.round(y[:4],1))
    print("   window pred %.0f data %.0f | prior value %.3f" % ((A@u)[nc], y[nc], (A@u)[nc+1]))
    print("   fc.sum", round(r["fc"].sum(),4), "fw.sum", round(r["fw"].sum(),4), "sw.sum", r["sw"].sum())
