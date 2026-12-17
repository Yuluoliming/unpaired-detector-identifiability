#!/usr/bin/env python
"""T7b S13: the single, frozen test-split confirmation run.

PREREG_G2 v1.2 section 7: after val freezes K_sim, the per-layer best baselines and
the first configuration of the other family, each entity gets exactly one C1-C4
evaluation on the test split (A = event % 20 == 0, B = event % 20 == 10).  Test is
read only through repo/tools/g2_eval.py test, which requires
--confirm-test-run CONSUME-TEST and writes an immutable usage record.

Inputs: verify/T7b/S13_frozen_set.json
  {
    "k_sim": "N3",
    "other_family": "F1",
    "baselines": ["B0e", "B0phi", "B5"],       # every baseline used as a best baseline
    "onnx_sha256": {"N3": "...", ...},
    "git_commit": "..."
  }
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
G2_EVAL = REPO / "tools" / "g2_eval.py"

BASELINE_SPECS = {
    "B0": {
        "onnx": "artifacts/b0_gauss_io_v2.onnx",
        "params": ["artifacts/b0_gauss_params_v2.json"],
    },
    "B0phi": {
        "onnx": "artifacts/b0phi_gauss_io_v2.onnx",
        "params": ["artifacts/b0phi_params_v2.json"],
    },
    "B0e": {
        "onnx": "artifacts/b0e_empirical_io_v2.onnx",
        "params": ["artifacts/b0e_quantiles_v2.npz", "artifacts/b0e_quantiles_v2.json"],
    },
    "B5": {
        "onnx": "artifacts/b5_refine_io_v2.onnx",
        "params": ["artifacts/b5_refine_v2.pt"],
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _spec(name: str, checkpoint_root: str) -> dict:
    if name in BASELINE_SPECS:
        entry = BASELINE_SPECS[name]
        return {"backend": "onnx", "path": entry["onnx"], "params": list(entry["params"])}
    return {
        "backend": "onnx",
        "path": f"{checkpoint_root}/{name}/model.onnx",
        "params": ["artifacts/ksim/normalisation_v1.json", f"{checkpoint_root}/{name}/model.pt"],
    }


def _config(name: str, spec: dict, args: argparse.Namespace) -> dict:
    dataset = {
        "name": "sim12353_muons_v1",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1",
        "split": "test",
        "cut": "Bprime",
    }
    return {
        "dataset": dataset,
        "model": {"name": name, "spec": spec},
        "metrics": {
            "grid": "G40",
            "seed": 20261106,
            "n_boot": args.n_boot,
            "mmd_max_points": args.mmd_max_points,
            "n_phi_bins": 12,
            "n_workers": args.n_workers,
            "components": ["C1", "C2", "C3", "C4"],
        },
        "notes": ["T7b S13: frozen test confirmation (PREREG_G2 v1.2 section 7)"],
    }


def _summary(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    cut = next(iter(obj["evaluations"]))
    ev = obj["evaluations"][cut]
    metrics = ev.get("evaluation") or {}
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "git_commit": (obj.get("git") or {}).get("commit"),
        "git_dirty": (obj.get("git") or {}).get("dirty"),
        "n_rows": ev.get("n_rows"),
        "n_a": ev.get("n_a"),
        "n_b": ev.get("n_b"),
        "n_events_a": ev.get("n_events_a"),
        "n_events_b": ev.get("n_events_b"),
        "C1": (metrics.get("C1") or {}).get("summary"),
        "C2": (metrics.get("C2") or {}).get("summary"),
        "C3": (metrics.get("C3") or {}).get("summary"),
        "C4": (metrics.get("C4") or {}).get("summary"),
        "timing_seconds": (obj.get("timing_seconds") or {}).get("total"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S13_frozen_set.json")
    parser.add_argument("--out-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S13_test")
    parser.add_argument("--aggregate", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S13_test_confirmation.json")
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=50)
    parser.add_argument("--mmd-max-points", type=int, default=5000)
    parser.add_argument("--confirm-test-run", default=None)
    args = parser.parse_args(argv)
    if args.confirm_test_run != "CONSUME-TEST":
        print("refusing to run: pass --confirm-test-run CONSUME-TEST", file=sys.stderr)
        return 2

    frozen_path = (ROOT / args.frozen).resolve()
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    entities = [frozen["k_sim"], frozen.get("other_family")] + list(frozen.get("baselines") or [])
    seen: list[str] = []
    for name in entities:
        if name and name not in seen:
            seen.append(name)
    root = frozen.get("checkpoint_root") or "artifacts/ksim"

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = out_dir / "_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    usage_dir = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "test_usage"

    results = []
    started = time.perf_counter()
    for name in seen:
        spec = _spec(name, root)
        onnx_path = (REPO / spec["path"]).resolve()
        if not onnx_path.is_file():
            print(f"[s13] missing ONNX for {name}: {onnx_path}", file=sys.stderr)
            return 2
        expected = (frozen.get("onnx_sha256") or {}).get(name)
        actual = _sha256(onnx_path)
        if expected and expected != actual:
            print(f"[s13] sha256 mismatch for {name}: expected {expected}, got {actual}", file=sys.stderr)
            return 2
        cfg_path = cfg_dir / f"{name}.json"
        cfg_path.write_text(json.dumps(_config(name, spec, args), indent=2), encoding="utf-8")
        out_path = out_dir / f"{name}.json"
        if out_path.exists():
            print(f"[s13] {name}: output already exists, refusing to overwrite ({out_path})", file=sys.stderr)
            return 2
        cmd = [
            str(PYTHON), str(G2_EVAL), "test",
            "--config", str(cfg_path.relative_to(ROOT)),
            "--out", str(out_path.relative_to(ROOT)),
            "--usage-dir", str(usage_dir.relative_to(ROOT)),
            "--confirm-test-run", "CONSUME-TEST",
            "--n-workers", str(args.n_workers),
        ]
        print(f"[s13] test {name}: {' '.join(cmd)}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
        seconds = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"[s13] FAIL {name} rc={proc.returncode}\n{proc.stderr[-3000:]}", flush=True)
            results.append({"model": name, "error": proc.stderr[-3000:]})
            continue
        print(f"[s13] done {name} in {seconds:.1f} s", flush=True)
        results.append({"model": name, "seconds": seconds, "summary": _summary(out_path)})

    payload = {
        "schema": "t7b_s13_test_confirmation/v1",
        "task": "T7b S13: frozen test-split confirmation (PREREG_G2 v1.2 section 7)",
        "created_utc": _now(),
        "frozen": {
            "path": str(frozen_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _sha256(frozen_path),
            "content": frozen,
        },
        "halves": {
            "rule": "PREREG_G2 v1.2 section 4.1: test A = event % 20 == 0, B = event % 20 == 10",
            "modulo": 20,
            "a_value": 0,
            "b_value": 10,
        },
        "entities": seen,
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
        "usage_dir": str(usage_dir.relative_to(ROOT)).replace("\\", "/"),
        "notes": [
            "Each entity is evaluated once; the usage records under verify/T7b/test_usage refuse a second run with the same output stem.",
            "The test verdict is computed from these numbers by the same decision module used on val; any val/test disagreement is reported, never fed back.",
        ],
    }
    agg_path = (ROOT / args.aggregate).resolve()
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    agg_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"aggregate": str(agg_path), "entities": seen,
                      "elapsed_seconds": payload["elapsed_seconds"]}, indent=2), flush=True)
    errors = [item for item in results if item.get("error")]
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
