
import numpy as np
a = np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\t8a_r2_w3_hist_smoke\ups1s_2S_plain.npz")["hist"]
b = np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\t8a_r2_w3_hist_smoke\ups1s_2S_massratio.npz")["hist"]
print("sum plain", a.sum(), "sum massratio", b.sum(), "max abs diff", np.abs(a - b).max(), "rel", np.abs(a-b).sum()/a.sum())
