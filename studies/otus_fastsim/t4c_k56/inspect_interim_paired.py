import json, os
K6 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56", "K6_interim.json")
with open(K6, encoding="utf-8") as f:
    k6 = json.load(f)
for st, rec in k6["resonances"].items():
    print("\n==", st)
    for c in rec["cells"]:
        d = c.get("dmu_over_mu", {})
        s = c.get("dsigma_over_sigma", {})
        pm = {m: (d.get(m,{}).get("err_paired_moments"), s.get(m,{}).get("err_paired_moments")) for m in ("modelA","modelB")}
        pf = {m: (d.get(m,{}).get("err_paired"), s.get(m,{}).get("err_paired")) for m in ("modelA","modelB")}
        if c["status"] != "insufficient" or any(v[0] is not None or v[1] is not None for v in pm.values()):
            print(c["label"], c["status"], "n_eff", round(c["n_eff_noFSR"],1), round(c["n_eff_FSR"],1), "mom", pm, "fit", pf)
    print("pooled tier statuses", [(t["tier"], t["status"], t.get("n_window_noFSR"), t.get("n_window_FSR"), t.get("n_eff_noFSR"), t.get("n_eff_FSR")) for t in rec["pooled"]])
