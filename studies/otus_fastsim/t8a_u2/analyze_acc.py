
import numpy as np, json, os
bins = [(0,8),(8,15),(15,1e9)]
print("=== fsr_v1: acceptance factor (both mu pT>2.5, |eta|<2.5) ===")
for s in ["jpsi","psi2s","ups1s"]:
    d = np.load(os.path.join(r"D:\otus_program_data\otus_fastsim\priors","fsr_v1",s+"_fsr_v1.npz"))
    pt=np.asarray(d["pt"],float); pt1=np.asarray(d["pt1"],float); pt2=np.asarray(d["pt2"],float)
    e1=np.abs(np.asarray(d["eta1"],float)); e2=np.abs(np.asarray(d["eta2"],float))
    acc=(pt1>2.5)&(e1<2.5)&(pt2>2.5)&(e2<2.5)
    print("--",s,"n=",len(pt))
    for lo,hi in bins:
        m=(pt>=lo)&(pt<hi)
        print("   [%g,%g): n=%d accfrac=%.4f"%(lo,hi,m.sum(), acc[m].mean() if m.sum() else 0))
print()
print("=== biased_v1 fsr: manifest / batches ===")
for s in ["jpsi","psi2s","ups1s"]:
    p=os.path.join(r"D:\otus_program_data\otus_fastsim\priors","biased_v1",s+"_fsr_biased_v1.npz")
    d=np.load(p,allow_pickle=True)
    ks=[k for k in d.keys() if k.startswith("__") or "manifest" in k.lower()]
    print("--",s,"keys:",list(d.keys())[:3],"... special:",ks)
    for k in ks:
        try:
            v=d[k]
            if hasattr(v,"item"): v=v.item()
            print("   ",k,":",str(v)[:800])
        except Exception as e: print("   ",k,"err",e)
