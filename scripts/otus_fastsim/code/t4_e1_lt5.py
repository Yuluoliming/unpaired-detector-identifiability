import json
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4\E1_charge_phi_eta_structure.json", encoding="utf-8"))
rows = d["amplitude_by_eta"]
print("group role eta_lo eta_hi A A_err phase phase_err chi2_ndf altA")
for r in rows:
    alt = "None" if r["A_alt_model"] is None else "%.4g" % r["A_alt_model"]
    print("%-6s %-5s %+5.1f %+5.1f  %.4g  %.3g  %+.3f  %.3f  %8.3f  %s" % (
        r["group"], r["role"], r["eta_lo"], r["eta_hi"], r["A"], r["A_err"],
        r["phase"], r["phase_err"], r["chi2_ndf"], alt))
