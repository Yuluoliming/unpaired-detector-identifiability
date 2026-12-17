import json, glob, sys
sys.stdout.reconfigure(encoding="utf-8")
for f in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_*.json")):
    d=json.load(open(f,encoding="utf-8"))
    for case,v in d.get("cases",{}).items():
        if case.startswith("smoke"): continue
        m=v.get("merged") or {}
        agg=v.get("merged_aggregate") or {}
        print(f.split("\\")[-1], "|", case, "| merged rel_mu=%s rel_sig=%s | agg mu=%s sig=%s | n_ok=%s" % (
            ("%.4f"%m["rel_mu_pct"]) if "rel_mu_pct" in m else "-",
            ("%.4f"%m["rel_sigma_pct"]) if "rel_sigma_pct" in m else "-",
            ("%.4f"%agg["mu"]["central_pct"]) if agg.get("mu") else "-",
            ("%.4f"%agg["sigma"]["central_pct"]) if agg.get("sigma") else "-",
            (agg.get("mu") or {}).get("n_ok")))
