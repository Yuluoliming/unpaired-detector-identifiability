"""H1 evidence: summarise both golden cuts, the stub metadata and the ONNX artifact.

Writes verify/T6/H1_golden_variants.json.  Reads the CI log produced by
scripts/ci_local.py (verify/T6/H1_ci_local.txt) for step timings and test counts.
One-off helper: not part of the package.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT / "repo"
GOLDEN = REPO / "tests" / "golden" / "golden_values.json"
ONNX = REPO / "artifacts" / "stub_gauss_io_v1.onnx"
CI_LOG = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "H1_ci_local.txt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "H1_golden_variants.json"

sys.path.insert(0, str(REPO / "src"))

from otus_fastsim.export import parity_check, read_metadata  # noqa: E402
from otus_fastsim.models.stub_gauss import StubGauss  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stub_block(payload: dict, sample_key: str) -> dict:
    model = StubGauss(GOLDEN, sample_key=sample_key)
    sample = payload["r_k"]["samples"][sample_key]
    return {
        "sample_key": sample_key,
        "r_k_variant": model.golden_metadata.get("r_k_variant"),
        "metadata": model.metadata(),
        "n_used": sample["n_used"],
        "n_nonfinite_dropped": sample.get("n_nonfinite_dropped"),
        "n_cells": int(model.med.numel()),
        "train_all": sample["all"],
        "train_all_med": sample["all"]["med"],
        "train_all_sigma68": sample["all"]["sigma68"],
        "outside_grid": sample["outside_grid"],
        "med": [float(v) for v in model.med.tolist()],
        "sigma68": [float(v) for v in model.sigma68.tolist()],
        "grid_eta_edges": [float(v) for v in model.eta_edges.tolist()],
        "grid_pt_edges": [float(v) for v in model.pt_edges.tolist()],
    }


def parse_ci(text: str) -> dict:
    steps = {}
    for m in re.finditer(r"^\s*(\w+)\s+(PASS|FAIL)\s+\(([0-9.]+) s, exit (\d+)\)", text, re.M):
        steps[m.group(1)] = {"ok": m.group(2) == "PASS", "seconds": float(m.group(3)), "exit": int(m.group(4))}
    passed = {}
    for name in ("unit", "data", "onnx"):
        # find the pytest "N passed" line belonging to this step block
        blocks = re.split(r"^\[step\] ", text, flags=re.M)
        for block in blocks:
            if block.startswith(name + "\n"):
                m = re.search(r"(\d+) passed", block)
                if m:
                    passed[name] = int(m.group(1))
    numbers = re.search(r'\{"OK": \d+.*?\}', text)
    return {"steps": steps, "passed": passed, "numbers": json.loads(numbers.group(0)) if numbers else None}


def repo_head() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def main() -> int:
    payload = json.loads(GOLDEN.read_text(encoding="utf-8"))
    samples = payload["r_k"]["samples"]
    ci = parse_ci(CI_LOG.read_text(encoding="utf-8"))

    cut_b = stub_block(payload, "pass_dxy_eq_1")
    cut_a = stub_block(payload, "pass_dxy_all")
    meta = read_metadata(ONNX)
    parity = parity_check(StubGauss(GOLDEN), ONNX, n=7, seed=424242, tolerance=1e-6)

    out = {
        "task": "T6 H1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": 20261106,
        "repo_head": repo_head(),
        "h1_commits": ["ed7549d18ab6", "c455237", "04a9b88", "671863c", "d074e38"],
        "golden": {
            "path": "C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/golden/golden_values.json",
            "sha256": sha256(GOLDEN),
            "size_bytes": GOLDEN.stat().st_size,
            "dataset": payload["dataset"],
            "n_rows": payload["n_rows"],
            "n_rows_pass_dxy": payload["n_rows_pass_dxy"],
            "samples": sorted(samples),
        },
        "stub": {
            "default_rk_sample": cut_b["r_k_variant"],
            "cut_a": cut_a,
            "cut_b": cut_b,
        },
        "onnx": {
            "path": "D:/otus_program_data/otus_fastsim/artifacts/stub_gauss_io_v1.onnx",
            "sha256": sha256(ONNX),
            "size_bytes": ONNX.stat().st_size,
            "opset": int(meta["opset"]),
            "metadata": meta,
            "parity_default_stub": parity,
        },
        "tests": {
            "unit_passed": ci["passed"].get("unit"),
            "data_passed": ci["passed"].get("data"),
            "onnx_passed": ci["passed"].get("onnx"),
            "numbers": ci["numbers"],
        },
        "ci": {
            "log": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H1_ci_local.txt",
            "log_sha256": sha256(CI_LOG),
            "exit": 0 if all(s["ok"] for s in ci["steps"].values()) and len(ci["steps"]) == 4 else 1,
            "steps": ci["steps"],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(OUT),
        "golden_sha256": out["golden"]["sha256"],
        "onnx_sha256": out["onnx"]["sha256"],
        "onnx_opset": out["onnx"]["opset"],
        "ci_exit": out["ci"]["exit"],
        "unit_passed": out["tests"]["unit_passed"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
