import json, numpy as np
g1 = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G1_settings_test.json", encoding="utf-8"))
on = g1["control_test"]["runs"]["qed_on"]; off = g1["control_test"]["runs"]["qed_off"]
print("on keys", list(on))
print("off keys", list(off))
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
def V(x): return x["value"] if isinstance(x, dict) else x
for s in ("jpsi", "psi2s", "ups1s"):
    r = d["resonances"][s]
    for tier in ("all", "anchor_acc"):
        P = r["pooled"][tier]
        out = [s, tier]
        for M in ("modelA", "modelB"):
            out += [f"{M} dmu {100*V(P['dmu_over_mu'][M]):.5f}%", f"dsig {100*V(P['dsigma_over_sigma'][M]):.3f}%",
                    f"totmu {100*P['dmu_over_mu'][M]['total_err']:.5f}%", f"totsig {100*P['dsigma_over_sigma'][M]['total_err']:.3f}%"]
        print(" | ".join(out))
