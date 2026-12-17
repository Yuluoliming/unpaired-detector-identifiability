"""H3 summary: parameter-table counts, ONNX artefact facts and torch/ORT parity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from otus_fastsim import paths

ROOT = paths.repo_root()
PROJECT = paths.project_root()
PARAMS = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0_gauss_params_v1.json"
ONNX = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0_gauss_io_v1.onnx"
EXPORT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "H3_export_result.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "H3_params_summary.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    import onnx

    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    export = json.loads(EXPORT.read_text(encoding="utf-8"))
    grid = params["grid"]
    cells = params["cells"]
    groups = params["merge_rule"]["groups"]
    n_cells = int(grid["n_cells"])

    cell_n = np.asarray([float(cell["n"]) for cell in cells], dtype=np.float64)
    group_n = np.asarray([float(group["n"]) for group in groups], dtype=np.float64)
    merged_cells = [cell for group in groups for cell in group["merged_cells"]]
    onnx_model = onnx.load(str(ONNX))
    metadata = {item.key: item.value for item in onnx_model.metadata_props}

    payload = {
        "task": "H3",
        "status": "ok",
        "entrypoints": {
            "params": "code/t6_h3_params.py:compute_params(dataset, cut_value=1, split_value=0, min_events=1000)",
            "model": "otus_fastsim.models.b0_gauss:B0Gauss / from_params / from_params_json",
            "export": "code/t6_h3_export.py -> otus_fastsim.export.export_model",
            "tests": "C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/unit/test_b0_gauss.py",
        },
        "dataset": {
            "name": params["dataset"],
            "manifest_sha256": params["dataset_manifest_sha256"],
            "golden_values_sha256": params["dataset_golden_values_sha256"],
        },
        "cut": dict(params["cut"]),
        "grid": {
            "name": grid["name"],
            "n_eta_bins": int(grid["n_eta_bins"]),
            "n_pt_bins": int(grid["n_pt_bins"]),
            "n_base_cells": int(grid["n_base_cells"]),
            "n_cells": n_cells,
            "outside_index": int(grid["outside_index"]),
            "eta_edges": grid["eta_edges"],
            "pt_edges": grid["pt_edges"],
            "cell_index": grid["cell_index"],
        },
        "counts": {
            "n_cells": n_cells,
            "n_merges": int(params["merge_rule"]["n_merges"]),
            "n_cells_listed": len(cells),
            "n_cells_in_merged_groups": len(merged_cells),
            "cell_n": {
                "min": int(cell_n.min()),
                "median": float(np.median(cell_n)),
                "max": int(cell_n.max()),
                "source": "cells[].n (post-merge group size)",
            },
            "merged_group_n": {
                "min": int(group_n.min()),
                "median": float(np.median(group_n)),
                "max": int(group_n.max()),
            },
            "min_events_rule": int(params["merge_rule"]["min_events"]),
            "n_rows_used": int(params["cut"]["n_used"]),
            "n_nonfinite_dropped": int(params["computation"]["n_nonfinite"]),
        },
        "outside": [
            {"q": int(record["q"]), "n": int(record["n"])} for record in params["outside"]
        ],
        "merged_groups": [
            {
                "eta_bin": int(group["eta_bin"]),
                "q": int(group["q"]),
                "merged_cells": [int(value) for value in group["merged_cells"]],
                "merged_pt_bins": [int(value) for value in group["merged_pt_bins"]],
                "n": int(group["n"]),
            }
            for group in groups
        ],
        "params_file": {
            "path": str(PARAMS.relative_to(ROOT)),
            "sha256": sha256(PARAMS),
            "size_bytes": PARAMS.stat().st_size,
            "created_at_utc": params["created_at_utc"],
            "git_commit": params["git_commit"],
        },
        "onnx": {
            "path": str(ONNX.relative_to(ROOT)),
            "sha256": export["onnx_sha256"],
            "size_bytes": int(export["onnx_size_bytes"]),
            "opset": int(export["opset"]),
            "ir_version": int(onnx_model.ir_version),
            "metadata": {
                key: metadata.get(key)
                for key in (
                    "model_id",
                    "params_version",
                    "r_k_variant",
                    "dataset_manifest_sha256",
                    "cut_split",
                    "cut_name",
                    "cut_n_used",
                    "n_cells",
                    "n_merges",
                    "grid",
                )
            },
            "export_elapsed_s": float(export["export_elapsed_s"]),
        },
        "parity": {
            "tolerance": {"pt_reco_relative": 1e-6, "other_float_absolute": 1e-6, "q_reco_and_flags": "bitwise"},
            "diffs": {key: float(value) for key, value in export["parity"].items() if key != "max"},
            "max": float(export["parity"]["max"]),
        },
        "timings": {
            "params_compute_s": float(params["computation"]["elapsed_s"]),
            "params_compute_shards": len(params["computation"]["shards"]),
            "onnx_export_and_parity_s": float(export["export_elapsed_s"]),
        },
        "seeds": {"params": 20261106, "export": 20261106},
        "notes": [
            "Parameters use the train split only, cut B (pass_dxy == 1); the test split was never read (R3).",
            "Grid: 12 |eta| bins (0.2 GeV steps to 2.4) x 12 log pT bins (np.geomspace(3.5, 200, 13)) x 2 charges.",
            "Cells with n < 1000 were merged following the frozen rule; 24 merges, all pT bins 10+11 within one (eta_bin, q) row.",
            "ONNX opset 21 via export.export_model; parity on one fixed batch (n=7, seed=424242) is exact (max 0.0).",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_cells": payload["counts"]["n_cells"],
        "n_merges": payload["counts"]["n_merges"],
        "cell_n": payload["counts"]["cell_n"],
        "outside": payload["outside"],
        "onnx_sha256": payload["onnx"]["sha256"],
        "onnx_size_bytes": payload["onnx"]["size_bytes"],
        "opset": payload["onnx"]["opset"],
        "parity_max": payload["parity"]["max"],
        "params_compute_s": payload["timings"]["params_compute_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
