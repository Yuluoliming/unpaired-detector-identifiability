import json
u4 = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_anchor_fits.json", encoding="utf-8"))
print("z lab keys:", sorted(k for k in u4["cells"] if k.startswith("e")))
print("z e0_p4:", json.dumps(u4["cells"]["e0_p4"]["nominal"], ensure_ascii=False)[:900])
v3 = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r\V3_z_errors.json", encoding="utf-8"))
print("V3 top", list(v3.keys()), "n_cells", len(v3["cells"]))
print("V3 cell0", json.dumps(v3["cells"][0], ensure_ascii=False)[:700])
print([(c["label"], c.get("usable"), round(c.get("mu_MeV", 0), 3), round(c.get("sigma_MeV", 0), 4), round(c.get("sigma_err_scaled_MeV", 0), 5)) for c in v3["cells"]])
v2 = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r\V2_alpha_n.json", encoding="utf-8"))
for reg in ("jpsi", "psi2s"):
    cells = v2["data_tables"][reg]["cells"]
    print(reg, "n cells", len(cells), sorted(cells))
    print("sample ieta/ipt", cells[sorted(cells)[0]].get("ieta"), cells[sorted(cells)[0]].get("ipt"), "usable", cells[sorted(cells)[0]].get("usable"))
