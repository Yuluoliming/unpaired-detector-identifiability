import sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

KIT = r"D:\otus_program_data\weights_background_review_kit\j"
t0 = time.time()
m = np.load(KIT + r"\model_rows.npz")
print("model keys:", m.files)
for k in m.files:
    a = m[k]
    print(k, a.dtype, a.shape, float(a[:3].sum()) if a.size else None)
n = m["mass"].shape[0]
print("n_model_rows", n)

print("mass range", float(m["mass"].min()), float(m["mass"].max()))
inwin = (m["mass"] >= 2.95) & (m["mass"] < 3.25)
print("in window", int(inwin.sum()))
del inwin

d = np.load(KIT + r"\data_rows.npz")
print("data keys:", d.files)
for k in d.files:
    print(k, d[k].dtype, d[k].shape)
nd = d["region"].shape[0]
print("n_data", nd)
print("region counts", np.unique(d["region"], return_counts=True))
print("cell values", np.unique(d["cell"]))
cc = json.load(open(KIT + r"\c_per_cell.json"))
print("c_per_cell keys", list(cc.keys()))
print("cells", cc["cells"])
print("c", cc["c"])
print("elapsed", time.time() - t0)
