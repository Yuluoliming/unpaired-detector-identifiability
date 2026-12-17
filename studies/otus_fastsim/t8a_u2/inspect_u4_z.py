import json, numpy as np
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json"
d = json.load(open(p, encoding="utf-8"))
print("top keys", list(d.keys())[:10])
c = d.get("cells")
print("cells type", type(c), "n", len(c) if hasattr(c,"__len__") else None)
labs = list(c.keys())[:5]
print("labels", labs)
print("sample record", json.dumps(c[labs[0]])[:400])
z = np.load(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz")
print("z_mass_table keys", z.files, "n", z["onia_m"].size)
