
import numpy as np, json, os
p = r"D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-0000.npz"
with np.load(p) as z:
    print("keys:", list(z.keys()))
    for k in z.keys():
        a = z[k]
        print(f"{k:12s} shape={a.shape} dtype={a.dtype}")
    print("--- first 3 rows ---")
    n = min(3, z["pt1"].shape[0])
    for i in range(n):
        print({k: float(z[k][i]) for k in z.keys()})
    print("--- ranges ---")
    for k in z.keys():
        a = z[k]
        print(f"{k:12s} min={np.nanmin(a):.6g} max={np.nanmax(a):.6g} nan={int(np.isnan(a).sum())}")
    # mass windows
    m = z["m"]
    for name, lo, hi in [("jpsi",2.70,3.50),("psi2s",3.35,4.05),("ups1s",9.05,9.90)]:
        print(name, int(((m>=lo)&(m<hi)).sum()))
