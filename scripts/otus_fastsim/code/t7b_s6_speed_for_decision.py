"""Adapt the T7b S6 speed JSON to the g2_eval decision speed-input shape.

One-off script (T7b S6).  Reads verify/T7b/S6_baselines_speed.json and writes
verify/T7b/S6_speed_for_decision.json = {"models": {name: {cpu_mu_per_s, gpu_mu_per_s, ...}}}
plus provenance (source sha256, git commit) for the report.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json"
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_speed_for_decision.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    speed = json.loads(SRC.read_text(encoding="utf-8"))
    models = {}
    for name, entry in speed["models"].items():
        c6 = entry.get("c6") or {}
        models[name] = {
            "cpu_mu_per_s": c6.get("cpu_mu_per_s"),
            "gpu_mu_per_s": c6.get("gpu_mu_per_s"),
            "gpu_backend": c6.get("gpu_backend"),
            "cpu_pass": c6.get("cpu_pass"),
            "gpu_pass": c6.get("gpu_pass"),
            "verdict": c6.get("verdict"),
            "onnx_sha256": (entry.get("onnx") or {}).get("sha256"),
            "onnx_path": (entry.get("onnx") or {}).get("path"),
        }
    payload = {
        "schema": "t7b_s6_speed_for_decision/v1",
        "task": "T7b S6: C6 speed inputs for the decision tool",
        "source_file": str(SRC.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha256(SRC),
        "source_git": speed.get("git"),
        "source_status": speed.get("status"),
        "idle_mean_busy_pct": (speed.get("idle_check") or {}).get("mean_busy_pct"),
        "protocol": speed.get("protocol"),
        "models": models,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} B)")
    for name, entry in models.items():
        print(f"  {name}: cpu={entry['cpu_mu_per_s']:.4g} gpu={entry['gpu_mu_per_s']:.4g} {entry['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
