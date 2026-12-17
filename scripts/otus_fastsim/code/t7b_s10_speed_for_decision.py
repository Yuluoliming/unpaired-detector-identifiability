#!/usr/bin/env python
"""T7b S10: turn the C6 speed block into the shape g2_eval decision accepts.

g2_eval decision accepts {"models": {name: {"cpu_mu_per_s": ..., "gpu_mu_per_s": ...}}}
(see _load_speed_inputs).  The S10 driver stores
speed["models"][model][device]["result"]["c6_mu_per_s"], so this script flattens it
without touching any number.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "S10_export_speed.json"
TARGET = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "S10_speed_for_decision.json"


def main(argv: list[str] | None = None) -> int:
    source = Path(argv[0]) if argv else SOURCE
    target = Path(argv[1]) if len(argv) > 1 else TARGET
    payload = json.loads(source.read_text(encoding="utf-8"))
    speed = payload.get("speed") or {}
    models = speed.get("models") or {}
    out: dict[str, dict[str, object]] = {}
    missing: list[str] = []
    for model in sorted(models):
        entry = models[model]
        row: dict[str, object] = {}
        for device, key in (("cpu", "cpu_mu_per_s"), ("gpu", "gpu_mu_per_s")):
            block = entry.get(device) or {}
            result = block.get("result") or {}
            value = result.get("c6_mu_per_s")
            row[key] = value
            if value is None:
                missing.append(f"{model}/{device}")
        out[model] = row
    document = {
        "schema": "t7b_s10_speed_for_decision/v1",
        "task": "T7b S10: C6 values in the shape accepted by g2_eval decision --speed",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": __import__("hashlib").sha256(source.read_bytes()).hexdigest(),
        "models": out,
        "missing": missing,
        "notes": [
            "C6 = median throughput of the batches completed in the last 30 s of a 60 s run after 3 warm-up batches; PREREG_G2 v1.2 section 4.2.",
            "GPU value is the faster of onnxruntime CUDA and torch CUDA.",
        ],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"target": str(target), "models": len(out), "missing": missing}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
