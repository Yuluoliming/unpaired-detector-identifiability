import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json"))
print("inclusive",d["inclusive"]["free_gamma"]["sigma"],d["inclusive"]["fixed_gamma"]["sigma"],d["inclusive"]["old_table_value_MeV"],d["inclusive"]["old_fit_gamma"])
for b in d["per_eta"]:
    fg=b["free_gamma"]; xg=b["fixed_gamma"]
    print(b["eta_bin"], "free sigma",round(fg["sigma"],4),"gamma",round(fg["gamma"],3),"fixed sigma",round(xg["sigma"],4),"mu",round(xg["mu"],3))
print("keys",[k for k in d if k!="per_eta"])
