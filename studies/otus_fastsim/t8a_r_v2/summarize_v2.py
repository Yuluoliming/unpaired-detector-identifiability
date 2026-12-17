# -*- coding: utf-8 -*-
import json
from pathlib import Path
d = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify")/"T8a-r"/"V2_alpha_n.json").read_text(encoding="utf-8"))
print("top keys", list(d.keys()))
s = d["settings"]
print("sigma_bounds", s["sigma_bounds_GeV"])
print("default attempt summary", json.dumps(s.get("default_bounds_attempt", {}), indent=1)[:1200])
for st in ("jpsi","psi2s"):
    b = d["states"][st]
    print("==", st, "status", b.get("status"), "fallback", b.get("fallback_used"), "trigger", b.get("fallback_trigger"))
    a = b["acceptance"]
    print("  n_eff %.2f  n_acc %.2f sumw %.2f" % (a["n_eff_within_window"], a["n_accepted_within_window"], a["sumw_within_window"]))
    ff = b["free_fit"]
    print("  free params", {k: (round(v,6) if v is not None else None) for k,v in ff["params"].items()})
    print("  free errors", {k: (round(v,6) if v is not None else None) for k,v in ff["errors"].items()}, "at_bound", ff["at_bound"], "chi2/ndf %.3f" % ff["chi2_ndf"])
    if "fallback_fit" in b:
        fb = b["fallback_fit"]
        print("  fallback params", {k: round(v,6) for k,v in fb["params"].items()}, "errors", {k: (round(v,6) if v is not None else None) for k,v in fb["errors"].items()}, "at_bound", fb["at_bound"], "chi2/ndf %.3f" % fb["chi2_ndf"])
    print("  final", b["final"])
    t = d["data_tables"][st]
    print("  table", t["csv"], "fitted", t["n_fitted"], "skipped", t["n_skipped"], "at_bound_cells", t["at_bound_cells"])
    usable = [c for c,e in t["cells"].items() if e.get("usable")]
    print("  usable", len(usable), usable)
    for c,e in t["cells"].items():
        nom = e.get("nominal")
        if not nom:
            print("   ", c, e.get("reason") or e.get("error")); continue
        print("   %-6s usable=%-5s bound=%-18s chi2/ndf=%6.2f mu=%.2f sig=%.2f" % (c, e.get("usable"), ",".join(e.get("at_bound") or []), nom["chi2_ndf"], nom["params"]["mu"]*1e3, nom["params"]["sigma"]*1e3))
