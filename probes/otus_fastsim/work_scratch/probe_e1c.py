import json
j=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json",encoding="utf-8"))
for res in ["jpsi","ups1s","z","z_mc"]:
    for role in ["plus","minus"]:
        bins=j["shape_a_b"][res][role]
        for k in sorted(bins, key=lambda x: int(x)):
            b=bins[k]
            alt=b.get("alt_model") or {}
            print(res, role, k, "eta[%.1f,%.1f]"%(b["eta_lo"],b["eta_hi"]), "A=%.3e"%b["A"], "err=%.1e"%b["A_err"], "ph=%.3f"%b["phase"], "chi2ndf=%.1f"%b["chi2_ndf"], "altA=%s"%("NA" if not alt else "%.3e"%alt["A"]), "altchi=%s"%("NA" if not alt else "%.1f"%alt.get("chi2_ndf",float("nan"))))