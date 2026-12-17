
import numpy as np, json
d = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_jacobian.npz", allow_pickle=False)
J, w, cells = d["J"], d["widths"], d["cells"].astype(int)
print("J shape", J.shape, "cells", len(cells), "widths range", round(float(w.min()),4), round(float(w.max()),4))
for j,nm in enumerate(("a0","b","eta","phi")):
    neg = int((J[:,j] < 0).sum())
    print(f"  {nm}: negative entries {neg}/20  min {J[:,j].min():.3e} max {J[:,j].max():.3e}")
print("cell list:", [tuple(int(x) for x in c) for c in cells])
m = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z_raw.json")) if __import__("os").path.exists("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z_raw.json") else None
print("matched_pt exists:", m is not None)
