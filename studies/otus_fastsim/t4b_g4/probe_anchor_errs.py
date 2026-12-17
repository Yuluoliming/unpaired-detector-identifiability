import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json"
s = json.load(open(p))
for k in ("jpsi","psi2s","ups1s"):
    inc = s["regions"][k]["inclusive"]["fit"]
    print(k, "inclusive n", s["regions"][k]["inclusive"]["n_window"], "mu", inc["mu"], "mu_err", inc["mu_err"], "sig", inc["sigma"], "sig_err", inc["sigma_err"])
    for sl in s["regions"][k]["slices"]:
        ab = sl["abseta"]; ap = sl["apt"]
        f = sl.get("fit") or {}
        if f and ((k=="jpsi" and ab==[1.8,2.4] and ap in ([3.5,5.0],[5.0,8.0])) or (k=="jpsi" and ab==[0.0,0.6] and ap==[3.5,5.0])):
            print("  slice", ab, ap, "nwin", sl["n_window"], "mu", f.get("mu"), "mu_err", f.get("mu_err"), "sig", f.get("sigma"), "sig_err", f.get("sigma_err"))
