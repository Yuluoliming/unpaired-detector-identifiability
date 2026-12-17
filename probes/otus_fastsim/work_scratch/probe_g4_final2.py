import json, os
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p, encoding="utf-8"))
u = d["resonances"]["ups1s"]
def V(x):
    return x["value"] if isinstance(x, dict) else x
for tier in ("all", "eta_acc", "anchor_acc"):
    v = u["pooled"][tier]
    for M in ("modelA", "modelB"):
        fa = v["fits"][M]["noFSR"]; fb = v["fits"][M]["FSR"]
        print(tier, M, "nwin", fa["n_window"], fb["n_window"],
              "mu", round(fa["mu"], 7), round(fb["mu"], 7),
              "sig", round(fa["sigma"], 6), round(fb["sigma"], 6),
              "dmu%", round(100*V(v["dmu_over_mu"][M]), 5), "dsig%", round(100*V(v["dsigma_over_sigma"][M]), 4),
              "tot_err", round(100*V(v["dmu_over_mu_total_err"][M]) if "dmu_over_mu_total_err" in v else -1, 5))
print("cells", len(u["cells"]), "ok", sum(1 for c in u["cells"] if c["status"] == "ok"))
for c in u["cells"]:
    print(c["label"], c["status"], c.get("n_acc_noFSR"), c.get("n_acc_FSR"),
          (c["fits"]["modelA"]["noFSR"] or {}).get("n_window"), (c["fits"]["modelA"]["FSR"] or {}).get("n_window"),
          "A", c["dmu_over_mu"]["modelA"] if not isinstance(c["dmu_over_mu"]["modelA"], dict) else round(100*c["dmu_over_mu"]["modelA"]["value"], 4),
          c["dsigma_over_sigma"]["modelA"] if not isinstance(c["dsigma_over_sigma"]["modelA"], dict) else round(100*c["dsigma_over_sigma"]["modelA"]["value"], 3),
          "B", c["dmu_over_mu"]["modelB"] if not isinstance(c["dmu_over_mu"]["modelB"], dict) else round(100*c["dmu_over_mu"]["modelB"]["value"], 4))
print("anchor", json.dumps(u["anchor"], ensure_ascii=False)[:400])
print("mixed", json.dumps(u["mixed_scope_reference"], ensure_ascii=False)[:500])
print("otus", json.dumps(d.get("otus_reference"), ensure_ascii=False)[:900])
