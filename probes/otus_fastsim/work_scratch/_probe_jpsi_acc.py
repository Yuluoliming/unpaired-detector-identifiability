import numpy as np
z = np.load("D:/otus_program_data/otus_fastsim/priors/fsr_v2/jpsi_fsr_v2.npz")
print({k: (z[k].dtype, z[k].shape) for k in list(z.files)[:8]})
a1 = z["a1_pt"]; a2 = z["a2_pt"]; e1 = z["a1_eta"]; e2 = z["a2_eta"]
m = z["onia_m"]; pt = z["onia_pt"]
acc = (a1 > 3.5) & (a2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
print("N", a1.size, "acc", acc.sum())
inwin = (m >= 2.6) & (m < 3.55)
print("acc&win", (acc & inwin).sum())
print("onia_pt quantiles", np.percentile(pt, [50, 90, 99]))
print("a1_pt quantiles", np.percentile(a1, [10, 50, 90]))
print("m range", m.min(), m.max())
import numpy as np
print("hist a1 pt", np.histogram(a1, bins=[0,1,2,3,3.5,5,10,50])[0])
