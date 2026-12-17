
import numpy as np, json, os
bins = [(0,8),(8,15),(15,1e9)]
def report(path, name):
    d = np.load(path, allow_pickle=True)
    keys = [k for k in d.keys() if not k.startswith("__")]
    print("==", name, os.path.basename(path))
    print("   keys:", keys)
    if "pt" not in keys:
        print("   no pt"); return
    pt = np.asarray(d["pt"], dtype=float)
    tot = len(pt)
    w = np.asarray(d["weight"], dtype=float) if "weight" in keys else np.ones(tot)
    print("   n=%d  sumw=%.3g" % (tot, w.sum()))
    for lo,hi in bins:
        m = (pt>=lo)&(pt<hi)
        sw = w[m].sum(); sw2 = (w[m]**2).sum()
        neff = sw*sw/sw2 if sw2>0 else 0.0
        print("   [%3g,%3g): n=%7d  frac=%8.5f  neff=%10.1f  meanw=%.3g" % (lo,hi,int(m.sum()),m.sum()/tot,neff, (sw/m.sum()) if m.sum() else 0))
for f,n in [("D:/otus_program_data/otus_fastsim/priors/fsr_v1/jpsi_fsr_v1.npz","fsr_v1 jpsi"),
            ("D:/otus_program_data/otus_fastsim/priors/fsr_v1/psi2s_fsr_v1.npz","fsr_v1 psi2s"),
            ("D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1.npz","fsr_v1 ups1s")]:
    p = f
    if os.path.exists(p): report(p,n)
for s in ["jpsi","psi2s","ups1s"]:
    p = os.path.join("D:/otus_program_data/otus_fastsim/priors/biased_v1", s+"_fsr_biased_v1.npz")
    if os.path.exists(p): report(p,"biased_v1 "+s)
