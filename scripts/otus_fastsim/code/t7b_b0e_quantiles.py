# -*- coding: utf-8 -*-
"""T7b S3: B0e empirical-quantile tables (fine grid, train split, caliber B').

Same fine grid, caliber and merge rule as B0 v2.  For every cell (and the two
outside buckets) and every residual component the train sample is summarized by
1,001 equally spaced quantiles p_k = k/1000, k = 0..1000 (endpoints included).
Cells that the frozen B0 merge rule put into one group share the merged sample.

Sampling (implemented in repo/src/otus_fastsim/models/b0e_empirical.py):

    u   = Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))
    x   = u * 1000
    q   = linear interpolation between table[floor(x)] and table[floor(x) + 1]

with z iid standard normal per component; the three components are independent.

One-off rewrite of code/t7a_b0e_quantiles.py for PREREG_G2 v1.1 section 3.1.
The only change against the v1 producer is the row selection: it now comes from
otus_fastsim.caliber (Bprime) through t7b_b0phi_params._load_cell_chunks, so no
dR / pass_dxy condition is hard-coded here.  Quantile grid (1,001 points) and
every metadata field are as in v1.

Artifacts:
  repo/artifacts/b0e_quantiles_v2.npz  float32 table [n_cells + 2, 3, 1001]
  repo/artifacts/b0e_quantiles_v2.json metadata, merge groups, quantisation error
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent / "repo"
for _p in (str(REPO_ROOT / "src"), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import t7b_b0_params as t6  # noqa: E402  (v2 B0 producer: identical grid / components)
import t7b_b0phi_params as b0phi  # noqa: E402
from otus_fastsim import export, paths  # noqa: E402

DATASET = "sim12353_muons_v1"
SEED = 20261106
PARAMS_VERSION = "v2"
N_QUANTILES = 1001
PROBABILITIES = np.linspace(0.0, 1.0, N_QUANTILES, dtype=np.float64)
DEFAULT_OUT_NPZ = REPO_ROOT / "artifacts" / "b0e_quantiles_v2.npz"
DEFAULT_OUT_JSON = REPO_ROOT / "artifacts" / "b0e_quantiles_v2.json"
B0_PARAMS = REPO_ROOT / "artifacts" / "b0_gauss_params_v2.json"


def compute_b0e(*, dataset=DATASET, b0_params_path=B0_PARAMS):
    """Build the B0e quantile table and its metadata dict."""
    t0 = time.perf_counter()
    b0 = json.loads(Path(b0_params_path).read_text(encoding="utf-8"))
    grid = b0["grid"]
    n_cells = int(grid["n_cells"])
    chunks, load_stats = b0phi._load_cell_chunks(dataset, split_value=0)

    table = np.full((n_cells + 2, 3, N_QUANTILES), np.nan, dtype=np.float64)
    cells_meta = [None] * n_cells
    outside_meta = [None, None]
    group_cache: dict[tuple[int, ...], np.ndarray] = {}

    def take(cells):
        key = tuple(int(c) for c in cells)
        if key not in group_cache:
            values, _phi = b0phi._concat(chunks, key)
            group_cache[key] = values
        return group_cache[key]

    for record in b0["cells"]:
        index = int(record["cell"])
        group = tuple(int(c) for c in (record.get("merged_from") or [record["cell"]]))
        values = take(group)
        if values.shape[0] != int(record["n"]):
            raise AssertionError("cell %d: recomputed n=%d disagrees with B0 n=%s" % (
                index, values.shape[0], record["n"]))
        for j in range(3):
            table[index, j] = np.quantile(values[:, j], PROBABILITIES)
        cells_meta[index] = {
            "cell": index,
            "label": record["label"],
            "eta_bin": int(record["eta_bin"]),
            "pt_bin": int(record["pt_bin"]),
            "q": int(record["q"]),
            "n": int(values.shape[0]),
            "merged_from": list(group),
        }

    for record in b0["outside"]:
        q = int(record["q"])
        q_bit = 0 if q == 1 else 1
        index = n_cells + q_bit
        values = take([index])
        if values.shape[0] != int(record["n"]):
            raise AssertionError("outside q=%d: recomputed n=%d disagrees with B0 n=%s" % (
                q, values.shape[0], record["n"]))
        for j in range(3):
            table[index, j] = np.quantile(values[:, j], PROBABILITIES)
        outside_meta[q_bit] = {"q": q, "n": int(values.shape[0])}

    if not np.all(np.isfinite(table)):
        raise AssertionError("quantile table contains non-finite entries")

    # float32 cast = the actual artifact; keep the float64 table for the
    # quantisation-error report.
    table64 = table
    table32 = table.astype(np.float32)
    diff = np.abs(table32.astype(np.float64) - table64)
    per_component = {
        name: {
            "max_abs": float(diff[:, j, :].max()),
            "rms_abs": float(np.sqrt(np.mean(diff[:, j, :] ** 2))),
            "std_quantiles_median": float(np.median(table64[:, j, :].std(axis=-1))),
        }
        for j, name in enumerate(t6.COMPONENTS)
    }
    violations = int(np.count_nonzero(np.diff(table32, axis=-1) < 0.0))
    elapsed = time.perf_counter() - t0

    meta = {
        "model_id": "b0e_empirical",
        "params_version": PARAMS_VERSION,
        "schema_version": "io_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": export.git_commit(),
        "regenerated_for": "T7b S3 (PREREG_G2 v1.1 section 3.1)",
        "dataset": dataset,
        "dataset_manifest_sha256": paths.sha256_file(paths.manifest_path(dataset)),
        "dataset_golden_values_sha256": paths.sha256_file(paths.dataset_dir(dataset) / "golden_values.json"),
        "caliber": dict(b0["caliber"]),
        "base_table": {
            "path": "artifacts/b0_gauss_params_v2.json",
            "sha256": paths.sha256_file(Path(b0_params_path)),
            "params_version": b0.get("params_version"),
        },
        "cut": dict(b0["cut"]),
        "grid": dict(b0["grid"]),
        "components": list(t6.COMPONENTS),
        "quantiles": {
            "n_quantiles": N_QUANTILES,
            "probabilities": "p_k = k / 1000, k = 0..1000",
            "method": "numpy.quantile(..., method='linear') per cell, component and probability",
            "u_definition": "u = Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))",
            "interpolation": "x = u * 1000; value = table[floor(x)] + (x - floor(x)) * (table[floor(x)+1] - table[floor(x)])",
            "sampling_definition": "r_k, d_eta, d_phi drawn independently from their per-cell quantile functions with u = Phi(z_j), j = 0,1,2",
        },
        "table": {
            "file": "artifacts/b0e_quantiles_v2.npz",
            "array": "quantiles",
            "shape": list(table32.shape),
            "dtype": "float32",
            "order": "cell (0..287 merged cells, 288 + q_bit outside), component (r_k, d_eta, d_phi), quantile index",
            "size_bytes": int(table32.nbytes),
        },
        "cells": cells_meta,
        "outside": outside_meta,
        "merge_rule": dict(b0["merge_rule"]),
        "quantisation": {
            "float32_vs_float64": per_component,
            "max_abs_overall": float(diff.max()),
            "monotonicity_violations": violations,
        },
        "seeds": {"params": SEED, "export": SEED},
        "computation": {
            "elapsed_s": float(elapsed),
            "n_rows_total": load_stats["n_rows_total"],
            "n_split_rows": load_stats["n_split_rows"],
            "n_caliber_removed_in_split": load_stats["n_caliber_removed_in_split"],
            "n_rows_used": load_stats["n_rows_used"],
            "n_nonfinite": load_stats["n_nonfinite"],
            "shards": load_stats["shards"],
        },
        "notes": [
            "Quantiles computed from the train split only under caliber Bprime "
            "(dR < 0.01 and pass_dxy == 1); the row mask comes from otus_fastsim.caliber, "
            "no dR / pass_dxy condition is hard-coded here. Test split never read (R3).",
            "Cells merged by the frozen B0 rule share the merged sample and therefore the same quantiles.",
            "The outside bucket is summarised from its own train sample; it only affects flagged, out-of-grid rows.",
            "Sampling uses u = Phi(z) so that a standard-normal z reproduces the empirical residual distribution.",
            "Supersedes artifacts/b0e_quantiles_v1.npz / .json (caliber B); the v1 files are left untouched.",
        ],
    }
    return table32, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the B0e quantile table")
    parser.add_argument("--out-npz", default=str(DEFAULT_OUT_NPZ))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--b0", default=str(B0_PARAMS))
    args = parser.parse_args(argv)

    table, meta = compute_b0e(b0_params_path=args.b0)
    npz_path = Path(args.out_npz)
    json_path = Path(args.out_json)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, quantiles=table, probabilities=PROBABILITIES.astype(np.float64))
    meta["table"]["size_bytes"] = int(npz_path.stat().st_size)
    meta["table"]["sha256"] = paths.sha256_file(npz_path)
    json_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote " + str(npz_path) + " (" + str(npz_path.stat().st_size) + " B)")
    print("wrote " + str(json_path) + " (" + str(json_path.stat().st_size) + " B)")
    print("table shape", table.shape, "elapsed_s=%.1f" % meta["computation"]["elapsed_s"])
    print("quantisation max_abs_overall=%.3e" % meta["quantisation"]["max_abs_overall"])
    for name, stats in meta["quantisation"]["float32_vs_float64"].items():
        print("  %-6s max_abs=%.3e rms_abs=%.3e spread_median=%.3e" % (
            name, stats["max_abs"], stats["rms_abs"], stats["std_quantiles_median"]))
    print("monotonicity violations:", meta["quantisation"]["monotonicity_violations"])
    print("sha256 " + meta["table"]["sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
