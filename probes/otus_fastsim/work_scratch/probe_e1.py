import json
from collections import Counter
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json",encoding="utf-8"))
for res,entries in d["bins"].items():
    c=Counter((e["category"],e["role"]) for e in entries)
    nc=Counter((e["category"],e["role"]) for e in entries if not e["converged"])
    print(res, "counts", dict(c), "nonconv", dict(nc))
print("=== shape chi2/ndf ===")
j=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json",encoding="utf-8"))
for res,roles in j["shape_a_b"].items():
    for role,bins in roles.items():
        xs=[b["chi2_ndf"] for b in bins.values()]
        print(res, role, "chi2ndf:", [round(x,1) for x in xs])