"""H7 summary: B0 inference benchmark facts (throughput, inputs, artefact hashes)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench") / "results_b0_gauss.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "H7_b0_bench_summary.json"


def main() -> int:
    data = json.loads(BENCH.read_text(encoding="utf-8"))
    results = data["results"]
    rows = [
        {
            "backend": r["backend"],
            "device": r["device"],
            "thread_mode": r["thread_mode"],
            "batch": int(r["batch"]),
            "median_s": float(r["median_s"]),
            "muons_per_s_median": float(r["muons_per_s_median"]),
            "muons_per_s_min": float(r["muons_per_s_min"]),
        }
        for r in results
    ]
    best = max(rows, key=lambda r: r["muons_per_s_median"])
    payload = {
        "task": "H7",
        "status": "ok",
        "benchmark_file": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/results_b0_gauss.json",
        "model": {
            "path": data["model"]["path"],
            "model_id": data["model"].get("model_id"),
            "params_version": data["model"].get("params_version"),
            "sha256": data["model"]["sha256"],
            "size_bytes": int(data["model"]["size_bytes"]),
            "opset": int(data["model"]["opset"]),
        },
        "params_file": data["params"],
        "inputs": {
            "kind": data["inputs"]["kind"],
            "split": data["inputs"]["split"],
            "split_index": data["inputs"].get("split_index"),
            "rows_used": int(data["inputs"]["rows_used"]),
            "rows_available": int(data["inputs"]["rows_available"]),
            "columns": data["inputs"]["columns"],
            "note": "R3: B0 benchmarks on val-split gen_* inputs; the T5 stub benchmark used the test split. Batch sizes and backends are identical.",
        },
        "noise": data["noise"],
        "timing": data["timing"],
        "environment": data["environment"],
        "batches": sorted({r["batch"] for r in rows}),
        "backends": sorted({(r["backend"], r["device"], r["thread_mode"]) for r in rows}, key=str),
        "n_rows": len(rows),
        "results": rows,
        "best_throughput": best,
        "git_commit": data["git_commit"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"n_rows": len(rows), "best": best, "out": str(OUT)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
