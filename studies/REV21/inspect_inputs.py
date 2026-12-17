import sys, json, zipfile
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

KIT = r"D:\otus_program_data\weights_background_review_kit"

print("=== model_rows.npz members ===")
with zipfile.ZipFile(KIT + r"\j\model_rows.npz") as z:
    for n in z.namelist():
        info = z.getinfo(n)
        print(n, info.file_size)

m = np.load(KIT + r"\j\model_rows.npz")
print("keys:", list(m.keys()))
N = m["mass"].shape[0]
print("N rows:", N)
for k in ["mass", "pt_pre", "absy_pre", "mu_lo", "mu_hi", "pt", "absy", "dphi", "abs_eta_hi"]:
    a = m[k]
    print(k, a.dtype, a.shape, "min %.6g max %.6g" % (a.min(), a.max()),
          "nonfinite", int((~np.isfinite(a)).sum()))

mass = m["mass"]; pt_pre = m["pt_pre"]; mu_lo = m["mu_lo"]; mu_hi = m["mu_hi"]
inwin = (mass >= 2.95) & (mass < 3.25)
above = (mu_lo >= 8) & (mu_hi >= 13)
print("in window:", int(inwin.sum()))
print("above steps:", int(above.sum()))
print("in window & above steps:", int((inwin & above).sum()))
print("pt_pre>0:", int((pt_pre > 0).sum()), " pt_pre<=0:", int((pt_pre <= 0).sum()))

print("=== data_rows.npz ===")
d = np.load(KIT + r"\j5\data_rows.npz")
print("keys:", list(d.keys()))
for k in d.keys():
    print(k, d[k].dtype, d[k].shape)
print("unique cells:", np.unique(d["cell"]))
print("unique regions:", np.unique(d["region"]), [int((d["region"] == r).sum()) for r in (-1, 0, 1)])
ab = (d["mu_lo"] >= 8) & (d["mu_hi"] >= 13)
print("data above steps:", int(ab.sum()))
for c in np.unique(d["cell"]):
    sel = d["cell"] == c
    print("cell", int(c), "n", int(sel.sum()),
          "AB region -1/0/+1:", [int(((d["region"] == r) & sel & ab).sum()) for r in (-1, 0, 1)],
          "ALL region -1/0/+1:", [int(((d["region"] == r) & sel).sum()) for r in (-1, 0, 1)],
          "mass range", float(d["mass"][sel].min()), float(d["mass"][sel].max()))
print("mass range all", float(d["mass"].min()), float(d["mass"].max()))
for r in (-1, 0, 1):
    s = d["region"] == r
    print("region", r, "mass range", (float(d["mass"][s].min()), float(d["mass"][s].max())) if s.any() else None)
print("mu_lo min", float(d["mu_lo"].min()), "mu_hi min", float(d["mu_hi"].min()))
print("dphi range", float(d["dphi"].min()), float(d["dphi"].max()))

print("=== same_sign_window.npz ===")
s = np.load(KIT + r"\j5\same_sign_window.npz")
print("keys:", list(s.keys()))
print("cell", s["cell"].dtype, s["cell"].shape, "unique", np.unique(s["cell"]))
print("mass", s["mass"].dtype, s["mass"].shape)
for c in np.unique(s["cell"]):
    print("  cell", int(c), "N", int((s["cell"] == c).sum()))

print("=== background_per_cell.json ===")
with open(KIT + r"\j5\background_per_cell.json") as f:
    j = json.load(f)
print(json.dumps(j, indent=1)[:2000])
print("type of B:", type(j.get("B")))
