
import sys, os
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import numpy as np
import t4c_k6_common as K
p = K.load_prior(K.ZPRIOR, "jpsi")
pt = p["pt"]; pt1=p["pt1"]; pt2=p["pt2"]; e1=p["eta1"]; e2=p["eta2"]
for c in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6):
    w = np.exp(c*(pt-3.0))
    w /= w.sum()
    rng = np.random.default_rng(7)
    idx = rng.choice(pt.size, size=120000, replace=True, p=w)
    a = (pt1[idx]>3.5)&(pt2[idx]>3.5)&(np.abs(e1[idx])<2.4)&(np.abs(e2[idx])<2.4)
    s = (pt1[idx]>2.5)&(pt2[idx]>2.5)&(np.abs(e1[idx])<2.5)&(np.abs(e2[idx])<2.5)
    print(c, "anchor_gen=%.3f storage=%.3f pt_med=%.2f" % (a.mean(), s.mean(), np.median(pt[idx])))
