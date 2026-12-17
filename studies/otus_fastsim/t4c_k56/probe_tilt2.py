
import sys, numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t4c_k6_common as K
p = K.load_prior(K.ZPRIOR, "jpsi")
pt=p["pt"]; pt1=p["pt1"]; pt2=p["pt2"]; e1=p["eta1"]; e2=p["eta2"]
for c in (0.30,0.31,0.32,0.33,0.34,0.35,0.36):
    w=np.exp(c*(pt-3.0)); w/=w.sum()
    idx=np.random.default_rng(7).choice(pt.size, size=500000, replace=True, p=w)
    s=(pt1[idx]>2.5)&(pt2[idx]>2.5)&(np.abs(e1[idx])<2.5)&(np.abs(e2[idx])<2.5)
    a=(pt1[idx]>3.5)&(pt2[idx]>3.5)&(np.abs(e1[idx])<2.4)&(np.abs(e2[idx])<2.4)
    print(c, "stored=%d anchor_in_stored=%.3f" % (s.sum(), a.sum()/max(s.sum(),1)))
