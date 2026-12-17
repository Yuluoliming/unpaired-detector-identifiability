#!/usr/bin/env python
"""Aggregate the bench artifact into the deterministic/stochastic error budget."""

from __future__ import annotations

import json
from pathlib import Path

PATH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes\paired\model_on_bench.json")
payload = json.loads(PATH.read_text(encoding="utf-8"))

print("samples:", list(payload["samples"]))
for sample, block in payload["samples"].items():
    print(f"\n=== {sample}")
    print("  keys:", list(block)[:8])
    weight_total = 0.0
    deterministic = 0.0
    stochastic = 0.0
    ratio = 0.0
    for eta, entry in block.get("by_eta", {}).items():
        model = entry.get("model")
        if not model:
            continue
        n = model.get("n_muons", 0)
        weight_total += n
        deterministic += n * model["mean_map_error_over_sigma_ref"]
        stochastic += n * (model["within_event_noise"] / model["declared_s"])
        ratio += n * model["width_ratio"]
        print(f"  |eta| {eta:10s} n={n:6d} det={model['mean_map_error_over_sigma_ref']:8.2f} "
              f"stoch={model['within_event_noise'] / model['declared_s']:.3f} "
              f"width_ratio={model['width_ratio']:8.2f} coverage68={model['coverage_68']:.3f}")
    if weight_total:
        print(f"  WEIGHTED: deterministic {deterministic / weight_total:.2f} sigma_ref | "
              f"stochastic {stochastic / weight_total:.3f} x declared | "
              f"width ratio {ratio / weight_total:.2f}")
    for key in ("overall", "summary"):
        if key in block:
            print(f"  {key}: {json.dumps(block[key])[:300]}")
