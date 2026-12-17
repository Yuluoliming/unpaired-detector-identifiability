import json, os
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p, encoding="utf-8"))
print("size", os.path.getsize(p), "gen", d.get("generated_at_utc"), "pending", d.get("pending"), "blocked", d.get("blocked"))
print("resonances", list(d["resonances"]))
u = d["resonances"]["ups1s"]
print("keys", list(u))
print("acceptance", json.dumps(u["acceptance"], ensure_ascii=False))
print("summary", json.dumps(u["summary"], ensure_ascii=False)[:600])
for tier in ("all", "eta_acc", "anchor_acc"):
    v = u["pooled"][tier]
    fa = v["fits"]["modelA"]; fb = v["fits"]["modelB"]
    print(tier, "nwin", fa["noFSR"]["n_window"], fa["FSR"]["n_window"],
          "A mu", round(fa["noFSR"]["mu"], 7), round(fa["FSR"]["mu"], 7),
          "sig", round(fa["noFSR"]["sigma"], 6), round(fa["FSR"]["sigma"], 6),
          "dmu", round(v["dmu_over_mu"]["modelA"], 6), "dsig", round(v["dsigma_over_sigma"]["modelA"], 6),
          "B dmu", round(v["dmu_over_mu"]["modelB"], 6), "B dsig", round(v["dsigma_over_sigma"]["modelB"], 6))
ok = [c for c in u["cells"] if c["status"] != "insufficient"]
print("cells total", len(u["cells"]), "ok", len(ok))
for c in ok:
    print(" ", c["label"], c["n_acc_noFSR"], c["n_acc_FSR"], c["fits"]["modelA"]["noFSR"]["n_window"],
          "A dmu", None if c["dmu_over_mu"]["modelA"] is None else round(100*c["dmu_over_mu"]["modelA"], 4),
          "A dsig", None if c["dsigma_over_sigma"]["modelA"] is None else round(100*c["dsigma_over_sigma"]["modelA"], 3),
          "B dmu", None if c["dmu_over_mu"]["modelB"] is None else round(100*c["dmu_over_mu"]["modelB"], 4),
          "B dsig", None if c["dsigma_over_sigma"]["modelB"] is None else round(100*c["dsigma_over_sigma"]["modelB"], 3))
print("otus keys", list(d.get("otus_reference") or {}))
