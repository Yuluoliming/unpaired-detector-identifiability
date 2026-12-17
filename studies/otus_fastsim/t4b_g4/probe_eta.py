import os, sys, numpy as np
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t4b_g4_common as C
p = C.load_npz_prior(r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz", "jpsi")
n = p["n"]
print("n", n)
for k in ("pt1","pt2","eta1","eta2","y","pt","m"):
    v = p[k]
    print(k, "pct[0,1,5,25,50,75,95,99,100]=", np.percentile(v, [0,1,5,25,50,75,95,99,100]))
ab = 0.5*(np.abs(p["eta1"])+np.abs(p["eta2"]))
apt = 0.5*(p["pt1"]+p["pt2"])
print("abseta pct", np.percentile(ab, [0,1,10,25,50,75,90,99,100]))
print("apt pct", np.percentile(apt, [0,1,10,25,50,75,90,99,100]))
print("frac abseta<0.6", float((ab<0.6).mean()), "count", int((ab<0.6).sum()))
print("frac abseta<1.2", float((ab<1.2).mean()), "count", int((ab<1.2).sum()))
print("frac apt 5-8", float(((apt>=5)&(apt<8)).mean()))
print("frac ab<0.6 & apt 5-8", int(((ab<0.6)&(apt>=5)&(apt<8)).sum()))
print("frac |eta1|<2.4", float((np.abs(p["eta1"])<2.4).mean()), "|eta2|<2.4", float((np.abs(p["eta2"])<2.4).mean()))
print("pair both |eta|<2.4", int(((np.abs(p["eta1"])<2.4)&(np.abs(p["eta2"])<2.4)).sum()))
print("corr eta1 eta2", float(np.corrcoef(p["eta1"], p["eta2"])[0,1]))
print("mean eta1-eta2", float(np.mean(p["eta1"]-p["eta2"])), "std", float(np.std(p["eta1"]-p["eta2"])))
h, edges = np.histogram(p["eta1"], bins=np.arange(-8,8.5,1.0))
print("eta1 hist [-8..8]:"); print(np.array2string(h, max_line_width=200))
print("y hist:")
h2, _ = np.histogram(p["y"], bins=np.arange(-8,8.5,1.0))
print(np.array2string(h2, max_line_width=200))
# sample a few extreme rows
idx = np.argsort(-np.abs(p["eta1"]))[:5]
for i in idx:
    print("extreme row", i, "pt1=%.4f eta1=%.3f phi1=%.3f pt2=%.4f eta2=%.3f m=%.5f y=%.3f" % (p["pt1"][i], p["eta1"][i], p["phi1"][i], p["pt2"][i], p["eta2"][i], p["m"][i], p["y"][i]))
