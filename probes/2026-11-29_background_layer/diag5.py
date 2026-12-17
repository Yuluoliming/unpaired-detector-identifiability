import json
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\2026-11-29_background_layer\bg_fitlayer.json"))
print("| res | cell | N_m | t | k0 | k1 | B | sB | B/window | chi2/ndf | K1 N | K1 B | toys chi2 | K4 | K5 N | K5 B |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for res in ("Z", "J"):
    for c, v in d[res].items():
        f = v["fit"]; a = v["K1"]; k4 = v["K4_bias_sigma"]; k5 = v["K5"]
        print("| %s | %s | %.3e | %.3f | %+.2f | %+.3f | %.0f | %.0f | %.2f%% | %.2f | %.3f | %.3f | %.2f | %+.2f | %.3f | %.3f |"
              % (res, c, f["N_m"], f["t"], f["k0"], f["k1"], f["B"], f["sB"], 100*f["B_over_window"],
                 f["chi2_ndf"], a["N_pull_w"], a["B_pull_w"], a["chi2_ndf"], k4, k5["N_pull_w"], k5["B_pull_w"]))
print()
for res in ("Z", "J"):
    for c, v in d[res].items():
        if "K2" in v:
            k2 = v["K2"]
            print("K2 %s %s var_mu %.3f [%.3f,%.3f] var_v %.3f [%.3f,%.3f] q_cov_ratio %s" % (
                res, c, k2["var_mu_ratio_median"], k2["var_mu_ratio_min"], k2["var_mu_ratio_max"],
                k2["var_v_ratio_median"], k2["var_v_ratio_min"], k2["var_v_ratio_max"],
                [round(x, 2) for row in k2["q_cov_ratio"] for x in row]))
print("K3", d["K3_mixture"]); print("meta", d["meta"])
print("Z19", d["Z"]["19"]["fit"]["B_used"], d["Z"]["19"]["fit"]["B_is_negative"])
