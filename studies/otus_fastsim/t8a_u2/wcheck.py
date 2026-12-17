import numpy as np, os
d = np.load(r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\jpsi_bias_fsr_v2.npz", allow_pickle=False)
w = d["weight"]; pt = d["onia_pt"]
m = (pt >= 15) & (pt < 1e9)
wb = w[m]
print("n", m.sum(), "sumw", wb.sum(), "neff", wb.sum()**2/(wb**2).sum())
qs = [0, 1, 5, 25, 50, 75, 95, 99, 99.9, 100]
print("w pct", [float(round(np.percentile(wb,q),4)) for q in qs])
print("pt pct", [float(round(np.percentile(pt[m],q),2)) for q in qs])
print("max w events pt", np.sort(pt[m])[-5:])
print("frac w>1", float((wb>1).mean()), "frac w<0.01", float((wb<0.01).mean()))
i = np.argsort(wb)[-5:]
print("top w", wb[i], "at pt", pt[m][i])
# contribution to sumw2
s2 = wb**2; print("top5 sumw2 frac", float(np.sort(s2)[-5:].sum()/s2.sum()))
d.close()