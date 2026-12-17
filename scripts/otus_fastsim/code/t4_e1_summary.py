import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4\E1_charge_phi_eta_structure.json"
d = json.load(open(p, encoding="utf-8"))
s = d["summary"]
print(json.dumps(s["inclusive_peaks"], indent=0))
print(json.dumps(s["mc_inclusive_z"], indent=0))
for k, v in s["max_amplitude"].items():
    print("%-12s A=%.3e +- %.2e phase=%.3f eta=[%.1f,%.1f) chi2/ndf=%.1f" % (
        k, v["A"], v["A_err"], v["phase"], v["eta_lo"], v["eta_hi"], v["chi2_ndf"]))
print("Z data-MC: n=%d max|diff|=%.3e at %s eta[%.1f,%.1f) phi[%.2f,%.2f) pull=%.1f" % (
    s["z_data_mc"]["n_bins"], s["z_data_mc"]["max_abs_diff"]["diff"],
    s["z_data_mc"]["max_abs_diff"]["category"] + "/" + s["z_data_mc"]["max_abs_diff"]["role"],
    s["z_data_mc"]["max_abs_diff"]["eta_lo"], s["z_data_mc"]["max_abs_diff"]["eta_hi"],
    s["z_data_mc"]["max_abs_diff"]["phi_lo"], s["z_data_mc"]["max_abs_diff"]["phi_hi"],
    s["z_data_mc"]["max_abs_diff"]["pull"]))
print("pull rms %.2f mean %.2f" % (s["z_data_mc"]["pull_rms"], s["z_data_mc"]["pull_mean"]))
# alt model amplitudes
print("\nmodel cross-check (primary anchor vs fallback per eta bin):")
for res in ("jpsi", "ups1s", "z"):
    for role in ("plus", "minus"):
        for e in range(4):
            b = d["shape_a_b"][res][role].get(str(e))
            if not b or not b.get("converged"):
                continue
            al = b.get("alt_model")
            print("%-5s %-5s eta[%4.1f,%4.1f) A=%.3e (alt %.3e, d=%+.2e) phase=%.2f (alt %.2f)" % (
                res, role, b["eta_lo"], b["eta_hi"], b["A"],
                al["A"] if al else float("nan"), al["A_minus_primary"] if al else float("nan"),
                b["phase"], al["phase"] if al else float("nan")))
