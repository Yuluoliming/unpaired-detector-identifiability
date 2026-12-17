# -*- coding: utf-8 -*-
import json, os
p = json.load(open(r"D:/otus_program_data/otus_fastsim/priors/fsr_v2/plan.json", encoding="utf-8"))
print("TOP", list(p.keys()))
for k, v in p.items():
    if k == "samples":
        print("samples n=", len(v), "keys=", list(v[0].keys()))
        for s in v:
            print(" ", s.get("name"), s.get("state"), s.get("physics"), "chains", len(s.get("chains", [])),
                  "n_batches", sum(len(c["batches"]) for c in s.get("chains", [])),
                  "batch_size", s.get("batch_size"), "events", s.get("events_requested"), "settings", s.get("settings_file"))
    elif isinstance(v, (list, dict)):
        print(k, type(v).__name__, len(v) if hasattr(v, "__len__") else "")
    else:
        print(k, v)
