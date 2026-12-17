import json, glob, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V7_closure_ups1s.json"
d = json.load(open(p, encoding="utf-8"))
print("top keys", list(d))
print("model", json.dumps(d.get("model"), ensure_ascii=False)[:800])
print("cases", list(d.get("cases", {})))
for name, c in d.get("cases", {}).items():
    m = c.get("merged") or {}
    print("---", name, "n_os", c.get("n_os"), "n_events", c.get("n_events"), "n_ent", c.get("n_entries_O"), c.get("n_entries_E"))
    print("   drop", c.get("drop_cells"), "cells_used", c.get("cells_used"))
    print("   muO", m.get("mu_O"), "sigO", m.get("sigma_O"), "rel", m.get("rel_mu_pct"), m.get("rel_sigma_pct"))
    print("   paramsO", m.get("params_O"))
    print("   paramsE", m.get("params_E"))
    print("   boot", (c.get("bootstrap") or {}).get("rel_sigma_pct_mean"), (c.get("bootstrap") or {}).get("rel_sigma_pct_err"))
