import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
print("timing", json.dumps(d["timing_s"]))
print("timestamps", json.dumps(d["timestamps"]))
for st in ("jpsi","psi2s"):
    r = d["resonances"][st]
    ms = (r.get("anchor") or {}).get("mixed_scope_reference") or {}
    rows = ms.get("by_cell") or []
    print(st, "mixed cells", len(rows))
    for m in ("modelA","modelB"):
        best_mu = None; best_sig = None
        for e in rows:
            for key, best in (("ratio_mu", "mu"), ("ratio_sigma", "sig")):
                v = e[key].get(m)
                if v is None: continue
                cur = (v, e["ieta"], e["ipt"])
                if best == "mu" and (best_mu is None or cur[0] > best_mu[0]): best_mu = cur
                if best == "sig" and (best_sig is None or cur[0] > best_sig[0]): best_sig = cur
        print(st, m, "max_ratio_mu", best_mu, "max_ratio_sigma", best_sig)
    inc = ms.get("inclusive")
    if inc: print(st, "inclusive", json.dumps(inc)[:500])
