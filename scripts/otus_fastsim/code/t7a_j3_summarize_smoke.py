# -*- coding: utf-8 -*-
import json
from pathlib import Path

doc = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J3_b0_smoke.json").read_text(encoding="utf-8"))
ev = doc["evaluations"]
print("evaluations type", type(ev).__name__, "keys", list(ev)[:5] if isinstance(ev, dict) else len(ev))
cut = ev["B"] if isinstance(ev, dict) else ev[0]
print("cut keys", sorted(cut))
print("n_a", cut.get("n_a"), "n_b", cut.get("n_b"), "n_rows", cut.get("n_rows"))
print("timing", json.dumps(cut.get("timing_seconds"), sort_keys=True))
print("halves", json.dumps(cut.get("halves"), sort_keys=True)[:800])
for comp in ("C1", "C2", "C3", "C4"):
    sec = cut.get("evaluation", {}).get(comp)
    print(comp, "summary", json.dumps(sec.get("summary") if sec else None, sort_keys=True)[:1500])
print("implementation", json.dumps(doc["implementation"], sort_keys=True)[:2500])
print("dataset", json.dumps(doc["dataset"], sort_keys=True)[:1200])
print("model", json.dumps(doc["model"], sort_keys=True)[:1200])
print("seeds", json.dumps(doc["seeds"], sort_keys=True))
