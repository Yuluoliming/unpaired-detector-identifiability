import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
o = d["otus_reference"]["variants"]
def V(x): return x["value"] if isinstance(x, dict) else x
for var in ("pt3_native", "anchor_acc"):
    P = o[var]["pooled"]
    for k, v in P.items():
        print("==", var, k, "n", v["n_pairs_noFSR"], v["n_pairs_FSR"], "nwin", v["fits"]["modelA"]["noFSR"]["n_window"], v["fits"]["modelA"]["FSR"]["n_window"])
        print("   mu", round(v["fits"]["modelA"]["noFSR"]["mu"],6), round(v["fits"]["modelA"]["FSR"]["mu"],6),
              "sig", round(v["fits"]["modelA"]["noFSR"]["sigma"],5), round(v["fits"]["modelA"]["FSR"]["sigma"],5))
        for M in ("modelA","modelB"):
            print("  ", M, "dmu%", round(100*V(v["dmu_over_mu"][M]),5), "dsig%", round(100*V(v["dsigma_over_sigma"][M]),4))
        print("   keys", list(v))
