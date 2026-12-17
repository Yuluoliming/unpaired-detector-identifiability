import json
for f,c in [("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_z_nominal.json","cz__nominal"),("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_z_nofsr.json","cz__nofsr")]:
    d=json.load(open(f,encoding="utf-8"))["cases"][c]
    print("=====",f)
    print(json.dumps(d["merged"], indent=1))
    for k,v in d["cells"].items():
        print(k, {kk:(round(vv,4) if isinstance(vv,float) else vv) for kk,vv in v.items() if kk in ("mu_O","mu_E","sigma_O","sigma_E","rel_mu_pct","rel_sigma_pct")})
