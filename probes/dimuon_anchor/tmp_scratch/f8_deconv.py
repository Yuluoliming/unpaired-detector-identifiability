import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json"))
for r in d["rows"]:
    f=r["z_deconvolved_sigma_MeV"]/r["z_weighted_sigma_MeV"]
    dr=r["z_weighted_rel"]*f
    print(r["eta"], "deconv_rel_pct %.9f"%(100*dr), "ratio %.9f"%(dr/r["jpsi_rel"]))
