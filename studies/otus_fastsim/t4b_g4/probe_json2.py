import json, sys
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p, encoding="utf-8"))
print("keys", list(d.keys()))
print("generated", d.get("generated_at_utc"))
print("pipeline_order", d.get("pipeline_order"))
print("timing", json.dumps(d.get("timing_s"), indent=1)[:1200])
print("states in resonances", {k: (v is not None) for k, v in d["resonances"].items()})
for st in ("jpsi","psi2s"):
    r = d["resonances"][st]
    ins = [c["label"] for c in r["cells"] if c.get("status") == "insufficient"]
    print(st, "cells", len(r["cells"]), "insufficient", len(ins), "summary", json.dumps(r.get("summary"))[:700])
    a = r.get("anchor") or {}
    ms = a.get("mixed_scope_reference") or {}
    print(st, "mixed keys", list(ms.keys())[:5])
    print(st, "mixed", json.dumps({k: ms[k] for k in list(ms)[:4]})[:900])
print("paired/repro", json.dumps(d.get("reproducibility_check"))[:600])
print("seed_rep", json.dumps(d.get("seed_replicate"))[:600])
print("caveats count", len(d.get("caveats") or []))
