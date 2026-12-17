import numpy as np, json
d = np.load(r"D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1.npz")
m = d["m"]
n = m.size
print("n", n)
for lo, hi in ((0, 8.5), (8.5, 9.3), (8.5, 9.0), (9.0, 9.3), (0, 9.3), (9.3, 9.4)):
    print(f"[{lo},{hi})", int(((m >= lo) & (m < hi)).sum()), f"{100*np.mean((m>=lo)&(m<hi)):.4f}%")
