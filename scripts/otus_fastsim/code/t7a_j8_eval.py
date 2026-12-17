#!/usr/bin/env python
"""T7a J8: run the PREREG_G2 evaluation (g2_eval.py eval) over a model x dataset matrix.

Writes one eval JSON per (model, dataset) pair plus an aggregate JSON with the
C1-C4 summary numbers used by docs/T7a_REPORT.md section 8.

Every pair is executed through repo/tools/g2_eval.py (the frozen harness), so the
recorded command line, config sha256 and git commit are part of each JSON.

Example:
  py -3.10 code/t7a_j8_eval.py --models B0,B0phi,B0e --datasets 12354,12355,12356,12357 ^
      --n-workers 16 --out-dir verify/T7a/J8_eval --aggregate verify/T7a/J8_crossprocess.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
G2_EVAL = REPO / "tools" / "g2_eval.py"

MODELS = {
    "B0": {
        "name": "B0",
        "spec": {
            "backend": "onnx",
            "path": "artifacts/b0_gauss_io_v1.onnx",
            "params": ["artifacts/b0_gauss_params_v1.json"],
        },
    },
    "B0phi": {
        "name": "B0phi",
        "spec": {
            "backend": "onnx",
            "path": "artifacts/b0phi_gauss_io_v1.onnx",
            "params": ["artifacts/b0phi_params_v1.json"],
        },
    },
    "B0e": {
        "name": "B0e",
        "spec": {
            "backend": "onnx",
            "path": "artifacts/b0e_empirical_io_v1.onnx",
            "params": [
                "artifacts/b0e_quantiles_v1.npz",
                "artifacts/b0e_quantiles_v1.json",
            ],
        },
    },
    "B5": {
        "name": "B5",
        "spec": {
            "backend": "onnx",
            "path": "artifacts/b5_refine_io_v1.onnx",
            "params": ["artifacts/b5_refine_v1.pt"],
        },
    },
}

DATASETS = {
    "val": {
        "name": "sim12353_muons_v1",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1",
        "split": "val",
        "cut": "B",
    },
    "12354": {
        "name": "12354_TTbar",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12354_TTbar",
        "split": "crossproc",
        "cut": "B",
        "record": "12354",
    },
    "12355": {
        "name": "12355_W1JetsToLNu",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12355_W1JetsToLNu",
        "split": "crossproc",
        "cut": "B",
        "record": "12355",
    },
    "12356": {
        "name": "12356_W2JetsToLNu",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12356_W2JetsToLNu",
        "split": "crossproc",
        "cut": "B",
        "record": "12356",
    },
    "12357": {
        "name": "12357_W3JetsToLNu",
        "path": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1/12357_W3JetsToLNu",
        "split": "crossproc",
        "cut": "B",
        "record": "12357",
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _summary(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    out: dict = {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "model": (obj.get("model") or {}).get("name"),
        "dataset": (obj.get("dataset") or {}).get("path"),
        "git_commit": (obj.get("git") or {}).get("commit"),
        "git_dirty": (obj.get("git") or {}).get("dirty"),
        "timing_seconds": (obj.get("timing_seconds") or {}).get("total"),
    }
    evaluation = ((obj.get("evaluations") or {}).get("B") or {})
    cut = evaluation
    out["cut"] = cut.get("cut")
    out["n_rows"] = cut.get("n_rows")
    out["n_a"] = cut.get("n_a")
    out["n_b"] = cut.get("n_b")
    out["n_events_a"] = cut.get("n_events_a")
    out["n_events_b"] = cut.get("n_events_b")
    out["outside_grid"] = cut.get("outside_grid")
    out["model_flags"] = ((cut.get("model_output") or {}).get("flags"))
    out["forward_seconds"] = (cut.get("timing_seconds") or {}).get("forward_seconds")
    out["evaluate_seconds"] = (cut.get("timing_seconds") or {}).get("evaluate_seconds")
    metrics = (cut.get("evaluation") or {})
    c1 = (metrics.get("C1") or {}).get("summary") or {}
    c2 = (metrics.get("C2") or {}).get("summary") or {}
    c3 = (metrics.get("C3") or {}).get("summary") or {}
    c4 = (metrics.get("C4") or {}).get("summary") or {}
    out["C1"] = {
        "n_cells": c1.get("n_cells"),
        "n_cells_exceed_f3": c1.get("n_cells_exceed_f3"),
        "n_cells_exceed_f5": c1.get("n_cells_exceed_f5"),
        "exceed_cells_f3": c1.get("exceed_cells_f3"),
        "exceed_cells_f5": c1.get("exceed_cells_f5"),
    }
    out["C2"] = {"n_groups": c2.get("n_groups"), "n_groups_pass": c2.get("n_groups_pass")}
    out["C3"] = {"n_cells": c3.get("n_cells"), "n_cells_exceed": c3.get("n_cells_exceed")}
    out["C4"] = {
        key: c4.get(key)
        for key in ("n_cells", "z_median", "z_mean", "z_max", "z_max_abs", "n_cells_z_gt_5")
        if key in c4
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="B0,B0phi,B0e")
    ap.add_argument("--datasets", default="val")
    ap.add_argument("--n-workers", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=50)
    ap.add_argument("--mmd-max-points", type=int, default=5000)
    ap.add_argument("--components", default="C1,C2,C3,C4")
    ap.add_argument("--row-limit", type=int, default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--out-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval")
    ap.add_argument("--aggregate", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = out_dir / "_configs"
    cfg_dir.mkdir(exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for name in models:
        if name not in MODELS:
            raise SystemExit("unknown model %r (known: %s)" % (name, ", ".join(MODELS)))
    for name in datasets:
        if name not in DATASETS:
            raise SystemExit("unknown dataset %r" % name)
    if args.tag:
        for name in models:
            spec = json.loads(json.dumps(MODELS[name]))
            for key, value in list(spec["spec"].items()):
                if isinstance(value, str) and value.endswith((".onnx", ".pt")):
                    stem, dot, suffix = value.rpartition(".")
                    spec["spec"][key] = "%s_%s.%s" % (stem, args.tag, suffix)
            MODELS[name + "_tagged"] = spec

    rows = []
    for model in models:
        for dataset in datasets:
            out = out_dir / ("%s__%s.json" % (model, dataset))
            if args.resume and out.is_file():
                print("[skip] %s" % out.name, flush=True)
                rows.append(_summary(out))
                continue
            cfg = {
                "dataset": dict(DATASETS[dataset]),
                "model": dict(MODELS[model]),
                "metrics": {
                    "grid": "G40",
                    "seed": 20261106,
                    "n_boot": args.n_boot,
                    "mmd_max_points": args.mmd_max_points,
                    "n_phi_bins": 12,
                    "n_workers": args.n_workers,
                    "components": [c.strip().upper() for c in args.components.split(",") if c.strip()],
                },
                "notes": [
                    "T7a J8 baseline evaluation (not a G2 decision).",
                    "produced by code/t7a_j8_eval.py through repo/tools/g2_eval.py",
                ],
            }
            if args.row_limit:
                cfg["dataset"]["row_limit"] = args.row_limit
            if args.max_shards:
                cfg["dataset"]["max_shards"] = args.max_shards
            cfg_path = cfg_dir / ("%s__%s.json" % (model, dataset))
            cfg_path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            cmd = [
                sys.executable,
                str(G2_EVAL),
                "eval",
                "--config",
                str(cfg_path),
                "--out",
                str(out),
            ]
            print("[run ] %s__%s" % (model, dataset), flush=True)
            started = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(REPO))
            elapsed = time.perf_counter() - started
            print("[done] %s__%s rc=%d %.1f s" % (model, dataset, proc.returncode, elapsed), flush=True)
            if proc.returncode != 0:
                raise SystemExit("g2_eval failed for %s on %s" % (model, dataset))
            rows.append(_summary(out))

    aggregate = {
        "schema": "t7a_j8_matrix/v1",
        "created_utc": _now(),
        "harness": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/tools/g2_eval.py eval",
        "models": models,
        "datasets": datasets,
        "settings": {
            "n_boot": args.n_boot,
            "mmd_max_points": args.mmd_max_points,
            "n_workers": args.n_workers,
            "components": args.components,
            "row_limit": args.row_limit,
            "max_shards": args.max_shards,
        },
        "note": "T7a J8 baseline numbers; PREREG_G2 sections 5/6 decisions are not made here.",
        "rows": rows,
    }
    target = (ROOT / args.aggregate).resolve() if args.aggregate else out_dir / "_aggregate.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(aggregate, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote %s (%d rows)" % (target, len(rows)))
    for row in rows:
        print(
            "%-6s %-9s C1 f3/f5 %s/%s  C2 %s/%s  C3 %s  C4 z_med %s"
            % (
                row["model"],
                Path(str(row["dataset"])).name,
                row["C1"]["n_cells_exceed_f3"],
                row["C1"]["n_cells_exceed_f5"],
                row["C2"]["n_groups_pass"],
                row["C2"]["n_groups"],
                row["C3"]["n_cells_exceed"],
                row["C4"].get("z_median"),
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
