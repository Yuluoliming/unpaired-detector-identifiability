import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_claims.py")
s = p.read_text(encoding="utf-8")
s = s.replace('"ks_eta": v.get("ks_eta_test")', '"ks_abseta": v.get("ks_abseta_test")')
s = s.replace('"ks_pt": v.get("ks_pt_fit")', '"ks_pt": v.get("ks_pt_fitted")')
p.write_text(s, encoding="utf-8", newline="\n")
print("audit tool keys fixed")
