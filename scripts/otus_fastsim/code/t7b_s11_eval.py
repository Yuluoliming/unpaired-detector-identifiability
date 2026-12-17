#!/usr/bin/env python
"""T7b S11: run g2_eval over the 12 KSim configurations (plus the four baselines).

Every pair runs through repo/tools/g2_eval.py so the command line, config
sha256, PREREG sha256 and git commit end up inside the eval JSON.  The B' variant
computes C1-C4; the A' variant only computes C1 (reported, not used in the
selection, PREREG_G2 v1.2 section 2/4.2).

Examples (from the workspace root):
  repo\.venv\Scripts\python.exe code\t7b_s11_eval.py --models N1 --datasets val ^
      --out-dir verify/T7b/S11_eval --aggregate verify/T7b/S11_val_smoke.json --jobs 1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
G2_EVAL = REPO / "tools" / "g2_eval.py"

KSIM_NAMES = [f"N{index}" for index in range(1, 9)] + [f"F{index}" for index in range(1, 5)]

MODELS = {
    "B0": {
        "name": "B0",
        "spec": {
            "backend": "onnx",
            "path": "artifacts/b0_gauss_io_v2.onnx",
            "params": ["artifacts/b0_gauss_params_v2.json"],
        },
    },
    "B0phi": {
        "name": "B0phi",
        "spec": {
            "backend": "onnx",
            "path": "artifacts/b0phi_gauss_io_v2.onnx",
            "params": ["artifacts/b0phi_params_v2.json"],
        },
    },
    "B0e": {
        "name": "B0e",
        "spec": {
            "backend": "onnx",
            "path": "artifacts/b0e_empirical_io_v2.onnx",
            "params": [
                "artifacts/b0e_quantiles_v2.npz",
                "artifacts/b0e_quantiles_v2.json",
            ],
        },
    },
    "B5": {
        "name": "B5",
        "spec": {
            "backend": "onnx",
            "path": "artifacts/b5_refine_io_v2.onnx",
            "params": ["artifacts/b5_refine_v2.pt"],
        },
    },
}
CHECKPOINT_ROOT_DEFAULT = "artifacts/ksim"


def _add_ksim_models(root: str) -> None:
    """Register the 12 KSim entries under the given repo-relative root."""
    for name in KSIM_NAMES:
        MODELS[name] = {
            "name": name,
            "spec": {
                "backend": "onnx",
                "path": f"{root}/{name}/model.onnx",
                "params": [
                    "artifacts/ksim/normalisation_v1.json",
                    f"{root}/{name}/model.pt",
                ],
            },
        }


_add_ksim_models(CHECKPOINT_ROOT_DEFAULT)

DATASETS = {
    "val": {
        "name": "sim12353_muons_v1",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1",
        "split": "val",
    },
    "12354": {
        "name": "12354_TTbar",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12354_TTbar",
        "split": "crossproc",
        "record": "12354",
    },
    "12355": {
        "name": "12355_W1JetsToLNu",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12355_W1JetsToLNu",
        "split": "crossproc",
        "record": "12355",
    },
    "12356": {
        "name": "12356_W2JetsToLNu",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12356_W2JetsToLNu",
        "split": "crossproc",
        "record": "12356",
    },
    "12357": {
        "name": "12357_W3JetsToLNu",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12357_W3JetsToLNu",
        "split": "crossproc",
        "record": "12357",
    },
}

VARIANTS = {
    "bprime": {"cut": "Bprime", "components": ["C1", "C2", "C3", "C4"]},
    "aprime_c1": {"cut": "Aprime", "components": ["C1"]},
    "bprime_c123": {"cut": "Bprime", "components": ["C1", "C2", "C3"]},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _config(model_key: str, dataset_key: str, variant: str, args: argparse.Namespace) -> dict:
    ds = dict(DATASETS[dataset_key])
    ds["cut"] = VARIANTS[variant]["cut"]
    if args.row_limit is not None:
        ds["row_limit"] = int(args.row_limit)
    if args.max_shards is not None:
        ds["max_shards"] = int(args.max_shards)
    return {
        "dataset": ds,
        "model": dict(MODELS[model_key]),
        "metrics": {
            "grid": "G40",
            "seed": 20261106,
            "n_boot": args.n_boot,
            "mmd_max_points": args.mmd_max_points,
            "n_phi_bins": 12,
            "n_workers": args.n_workers,
            "components": list(VARIANTS[variant]["components"]),
        },
        "notes": [f"T7b S11 {variant}: PREREG_G2 v1.2 section 4/5"],
    }


def _summary(path: Path, model: str, dataset: str) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    cut_name = next(iter(obj["evaluations"]))
    ev = obj["evaluations"][cut_name]
    metrics = ev.get("evaluation") or {}
    row = {
        "model": model,
        "dataset": dataset,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "cut": cut_name,
        "dataset_kind": (obj.get("dataset") or {}).get("kind"),
        "record": (obj.get("dataset") or {}).get("record"),
        "git_commit": (obj.get("git") or {}).get("commit"),
        "git_dirty": (obj.get("git") or {}).get("dirty"),
        "prereg_sha256": (obj.get("prereg") or {}).get("sha256"),
        "n_rows": ev.get("n_rows"),
        "n_a": ev.get("n_a"),
        "n_b": ev.get("n_b"),
        "n_events_a": ev.get("n_events_a"),
        "n_events_b": ev.get("n_events_b"),
        "outside_a": (ev.get("outside_grid") or {}).get("a"),
        "outside_b": (ev.get("outside_grid") or {}).get("b"),
        "forward_seconds": (ev.get("timing_seconds") or {}).get("forward_seconds"),
        "evaluate_seconds": (ev.get("timing_seconds") or {}).get("evaluate_seconds"),
        "total_seconds": (obj.get("timing_seconds") or {}).get("total"),
        "model_output": ev.get("model_output"),
        "metadata": (obj.get("model") or {}).get("metadata"),
    }
    c1 = metrics.get("C1")
    if c1:
        row["C1"] = {
            "n_cells": (c1.get("summary") or {}).get("n_cells"),
            "n_cells_exceed_f3": (c1.get("summary") or {}).get("n_cells_exceed_f3"),
            "n_cells_exceed_f5": (c1.get("summary") or {}).get("n_cells_exceed_f5"),
            "exceed_cells_f3": (c1.get("summary") or {}).get("exceed_cells_f3"),
            "exceed_cells_f5": (c1.get("summary") or {}).get("exceed_cells_f5"),
        }
    c2 = metrics.get("C2")
    if c2:
        row["C2"] = {
            "n_groups": (c2.get("summary") or {}).get("n_groups"),
            "n_groups_pass": (c2.get("summary") or {}).get("n_groups_pass"),
        }
    c3 = metrics.get("C3")
    if c3:
        row["C3"] = {
            "n_cells": (c3.get("summary") or {}).get("n_cells"),
            "n_cells_exceed": (c3.get("summary") or {}).get("n_cells_exceed"),
            "exceed_cells": (c3.get("summary") or {}).get("exceed_cells"),
        }
    c4 = metrics.get("C4")
    if c4:
        row["C4"] = {
            "n_cells": (c4.get("summary") or {}).get("n_cells"),
            "z_median": (c4.get("summary") or {}).get("z_median"),
            "z_max": (c4.get("summary") or {}).get("z_max"),
            "z_max_abs": (c4.get("summary") or {}).get("z_max_abs"),
        }
    return row


def _run_one(model: str, dataset: str, variant: str, args: argparse.Namespace, out_dir: Path) -> dict:
    cfg_dir = out_dir / "_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{model}__{dataset}.json"
    out_path = out_dir / f"{model}__{dataset}.json"
    cfg_path.write_text(json.dumps(_config(model, dataset, variant, args), indent=2), encoding="utf-8")
    if args.resume and out_path.is_file():
        return {"model": model, "dataset": dataset, "skipped": True, "path": str(out_path)}
    cmd = [
        str(PYTHON),
        str(G2_EVAL),
        "eval",
        "--config",
        str(cfg_path.relative_to(ROOT)),
        "--out",
        str(out_path.relative_to(ROOT)),
    ]
    started = time.perf_counter()
    print(f"[s11] start {model} {dataset} {variant}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    seconds = time.perf_counter() - started
    if proc.returncode != 0:
        print(f"[s11] FAIL {model} {dataset} rc={proc.returncode}\n{proc.stderr[-2000:]}", flush=True)
        return {"model": model, "dataset": dataset, "error": proc.stderr[-2000:], "seconds": seconds}
    print(f"[s11] done  {model} {dataset} in {seconds:.1f} s", flush=True)
    return {"model": model, "dataset": dataset, "seconds": seconds, "path": str(out_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", default=CHECKPOINT_ROOT_DEFAULT)
    parser.add_argument("--models", default=",".join(KSIM_NAMES))
    parser.add_argument("--datasets", default="val,12354,12355,12356,12357")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="bprime")
    parser.add_argument("--out-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval")
    parser.add_argument("--aggregate", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_val_metrics.json")
    parser.add_argument("--n-workers", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=50)
    parser.add_argument("--mmd-max-points", type=int, default=5000)
    parser.add_argument("--row-limit", type=int, default=None)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    _add_ksim_models(args.checkpoint_root.rstrip("/"))
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m!r}")
    for d in datasets:
        if d not in DATASETS:
            raise SystemExit(f"unknown dataset {d!r}")

    pairs = [(m, d) for d in datasets for m in models]
    results = []
    started = time.perf_counter()
    if args.jobs <= 1:
        for m, d in pairs:
            results.append(_run_one(m, d, args.variant, args, out_dir))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(_run_one, m, d, args.variant, args, out_dir) for m, d in pairs]
            for fut in as_completed(futures):
                results.append(fut.result())
    elapsed = time.perf_counter() - started

    rows = []
    errors = []
    for item in results:
        if item.get("error"):
            errors.append(item)
            continue
        out_path = Path(item["path"])
        if out_path.is_file():
            rows.append(_summary(out_path, item["model"], item["dataset"]))
    rows.sort(key=lambda r: (r["dataset"], r["model"]))
    aggregate = {
        "schema": "t7b_s11_matrix/v1",
        "task": f"T7b S11 {args.variant}: C1-C4 on B' (A' C1 variant for aprime_c1)",
        "created_utc": _now(),
        "variant": args.variant,
        "cut": VARIANTS[args.variant]["cut"],
        "components": list(VARIANTS[args.variant]["components"]),
        "models": models,
        "datasets": datasets,
        "n_pairs": len(pairs),
        "n_rows": len(rows),
        "n_errors": len(errors),
        "elapsed_seconds": elapsed,
        "git": (rows[0]["git_commit"], rows[0]["git_dirty"]) if rows else None,
        "prereg_sha256": rows[0]["prereg_sha256"] if rows else None,
        "rows": rows,
        "errors": errors,
    }
    agg_path = (ROOT / args.aggregate).resolve()
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    agg_path.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"aggregate": str(agg_path), "rows": len(rows), "errors": len(errors),
                      "elapsed_seconds": elapsed}, indent=2), flush=True)
    for row in rows:
        c1 = row.get("C1") or {}
        c2 = row.get("C2") or {}
        c3 = row.get("C3") or {}
        c4 = row.get("C4") or {}
        print(f"{row['dataset']:>6} {row['model']:>6}  C1 {c1.get('n_cells_exceed_f3')}/{c1.get('n_cells_exceed_f5')}"
              f"  C2 {c2.get('n_groups_pass')}/{c2.get('n_groups')}"
              f"  C3 {c3.get('n_cells_exceed')}  C4 med {c4.get('z_median')}", flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())