
import numpy as np, json
p = "D:/otus_program_data/otus_fastsim/priors/biased_v1/ups1s_fsr_biased_v1_interim.npz"
d = np.load(p)
keys = list(d.keys())
print("n_keys", len(keys))
w = d["weight"]
print("rows", w.shape[0], "w min/med/max", w.min(), np.median(w), w.max())
print("sumw", w.sum(), "sumw2", (w**2).sum(), "neff_all", w.sum()**2/(w**2).sum())
m = d["m"]; pt = d["pt"]; eta1 = d["eta1"]; eta2 = d["eta2"]; pt1=d["pt1"]; pt2=d["pt2"]
print("m range", m.min(), m.max(), "pt range", pt.min(), pt.max())
print("abs eta max", max(abs(eta1).max(), abs(eta2).max()), "pt mu min", min(pt1.min(), pt2.min()))
win = (m>9.10)&(m<9.86)
print("in window", win.sum(), "sumw", w[win].sum(), "neff", w[win].sum()**2/(w[win]**2).sum())
acc = (abs(eta1)<2.4)&(abs(eta2)<2.4)&(pt1>3.5)&(pt2>3.5)
print("anchor acc", acc.sum(), "acc&win", (acc&win).sum())
print("q1*q2 unique", np.unique(d["q1"]*d["q2"]))
print("weight>0 all", bool((w>0).all()))
