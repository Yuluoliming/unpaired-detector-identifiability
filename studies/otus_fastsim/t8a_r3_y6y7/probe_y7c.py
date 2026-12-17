import numpy as np, os
d = np.load(os.path.join(r"D:\otus_program_data\otus_fastsim\truth", "embed_v1", "z", "e0_p4__nominal.npz"))
mu = 0.1056583755
e1 = np.sqrt(d["pt1"]**2*np.cosh(d["eta1"])**2 + mu**2)
e2 = np.sqrt(d["pt2"]**2*np.cosh(d["eta2"])**2 + mu**2)
px = d["pt1"]*np.cos(d["phi1"]) + d["pt2"]*np.cos(d["phi2"])
py = d["pt1"]*np.sin(d["phi1"]) + d["pt2"]*np.sin(d["phi2"])
pz = d["pt1"]*np.sinh(d["eta1"]) + d["pt2"]*np.sinh(d["eta2"])
m = np.sqrt(np.maximum((e1+e2)**2 - px**2 - py**2 - pz**2, 0))
m0 = d["m0"].astype(np.float64)
diff = m - m0
print("n", m.size)
print("max|m-m0| %.6g  mean %.6g  std %.6g" % (np.abs(diff).max(), diff.mean(), diff.std()))
print("corr", np.corrcoef(m, m0)[0,1])
print("m quantiles", np.percentile(m, [1,5,16,50,84,95,99]))
print("m0 quantiles", np.percentile(m0, [1,5,16,50,84,95,99]))
# hists
h,_ = np.histogram(m, bins=100, range=(70,110))
print("m hist peak bin", 70 + (h.argmax()+0.5)*0.4)
