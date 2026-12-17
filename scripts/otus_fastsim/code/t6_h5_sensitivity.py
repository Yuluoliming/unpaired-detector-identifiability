"""H5: cut sensitivity for B0.

Fits B0 params again with cut A (no |dxy| requirement), samples on val cut A, and compares
truth cut A vs truth cut B with the same metric suite (esp. f3/f5).

Writes verify/T6/H5_cut_sensitivity.json (+ cache under verify/T6/cache_h5).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")))

import t6_h4_eval as H4  # noqa: E402
import otus_fastsim.metrics as M  # noqa: E402
from otus_fastsim import paths  # noqa: E402

SEED = H4.SEED
DATASET = H4.DATASET
VERIFY = H4.VERIFY
CACHE = VERIFY / "cache_h5"
PARAMS_B = H4.PARAMS
MMD_POINTS = H4.MMD_POINTS


def load_params_a(args) -> dict:
    import t6_h3_params as P  # b0 的脚本，code/ 在 sys.path 上

    t0 = time.time()
    params = P.compute_params(dataset=args.dataset, cut_value=None, split_value=0,
                              min_events=args.min_events)
    params["cut"] = {"name": "pass_dxy_all", "definition": "no dxy requirement", "split": "train",
                     "n_used": int(params.get("n_train_rows", 0))}
    params["dataset"] = args.dataset
    params["dataset_manifest_sha256"] = H4.sha256_of(paths.manifest_path(args.dataset))
    params["dataset_golden_values_sha256"] = H4.sha256_of(paths.golden_values_path(args.dataset))
    params["model_id"] = "b0_gauss"
    params["params_version"] = "v1_cutA"
    params["note"] = "cut A refit for H5 sensitivity; produced by code/t6_h5_sensitivity.py via t6_h3_params.compute_params"
    out = CACHE / "b0_gauss_params_cut_a.json"
    H4.write_json(out, params)
    return {"path": out, "params": params, "seconds": round(time.time() - t0, 1)}


def param_diffs(pa: dict, pb: dict) -> dict:
    cells_a = {int(c["cell"]): c for c in pa["cells"]}
    cells_b = {int(c["cell"]): c for c in pb["cells"]}
    out = {}
    for comp in ("r_k", "d_eta", "d_phi"):
        dmed, ratio = [], []
        for cell in sorted(cells_b):
            if cell not in cells_a:
                continue
            a = cells_a[cell]["params"][comp]
            b = cells_b[cell]["params"][comp]
            dmed.append(float(a["med"]) - float(b["med"]))
            if b["sigma68"] and float(b["sigma68"]) != 0.0:
                ratio.append(float(a["sigma68"]) / float(b["sigma68"]))
        dmed = np.asarray(dmed)
        ratio = np.asarray(ratio)
        out[comp] = {
            "median_abs_dmed": float(np.median(np.abs(dmed))) if dmed.size else None,
            "max_abs_dmed": float(np.max(np.abs(dmed))) if dmed.size else None,
            "median_sigma68_ratio_A_over_B": float(np.median(ratio)) if ratio.size else None,
            "min_sigma68_ratio_A_over_B": float(np.min(ratio)) if ratio.size else None,
            "max_sigma68_ratio_A_over_B": float(np.max(ratio)) if ratio.size else None,
            "n_cells": int(dmed.size),
        }
    out["merge"] = {"n_merges_A": int(pa.get("merge_rule", {}).get("n_merges", -1)),
                    "n_merges_B": int(pb.get("merge_rule", {}).get("n_merges", -1))}
    return out


def summarize_cmp(cmp: dict) -> dict:
    s = cmp.get("summary", {})
    return {
        "offset_median": (s.get("offset") or {}).get("median"),
        "offset_max_abs": max(abs(v) for v in ((s.get("offset") or {}).get("max"),
                                               (s.get("offset") or {}).get("min")) if v is not None) if s.get("offset") else None,
        "width_median": (s.get("width") or {}).get("median"),
        "d_f3_median": (s.get("d_f3") or {}).get("median"),
        "d_f5_median": (s.get("d_f5") or {}).get("median"),
        "ks_mean": s.get("ks_mean"),
        "mmd2": s.get("mmd2"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--min-events", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-boot", type=int, default=H4.N_BOOT)
    ap.add_argument("--skip-params-a", action="store_true")
    args = ap.parse_args(argv)
    VERIFY.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    if args.skip_params_a and (CACHE / "b0_gauss_params_cut_a.json").exists():
        pa = json.load(open(CACHE / "b0_gauss_params_cut_a.json", encoding="utf-8"))
        a_path = CACHE / "b0_gauss_params_cut_a.json"
        a_seconds = None
    else:
        built = load_params_a(args)
        pa, a_path, a_seconds = built["params"], built["path"], built["seconds"]
    pb = json.load(open(PARAMS_B, encoding="utf-8"))
    H4.log("params A ready (%s cells, n_used=%s)" % (len(pa.get("cells", [])),
                                                     (pa.get("cut") or {}).get("n_used")))

    rows = H4.load_val_rows(args.dataset)
    event = H4.event_keys(rows)                      # ordinal event id
    event_true = rows["event"].astype(np.int64)      # CMS event number
    n_val = len(event)
    truth = M.residuals(rows["gen_pt"], rows["gen_eta"], rows["gen_phi"],
                        rows["reco_pt"], rows["reco_eta"], rows["reco_phi"])
    cells = H4.cells_of(rows["gen_pt"], rows["gen_eta"], rows["gen_charge"].astype(np.int64), M.GRID_D4)

    model_a = H4.load_b0(a_path)
    out = H4.sample_model(model_a, rows, args.seed)
    model_res = M.residuals(rows["gen_pt"], rows["gen_eta"], rows["gen_phi"],
                            out["pt_reco"].astype(np.float64), out["eta_reco"].astype(np.float64),
                            out["phi_reco"].astype(np.float64))
    cmp_a = M.compare_cells(model_res, truth, cells, cells, M.GRID_D4, seed=SEED,
                            mmd_max_points=MMD_POINTS)
    sample_a = {
        "truth_r_k": truth["r_k"], "truth_d_eta": truth["d_eta"], "truth_d_phi": truth["d_phi"],
        "cells_d4": cells, "event": event_true, "event_key": event,
    }
    ref_a = H4.zero_ref_d4(sample_a, args.n_boot, MMD_POINTS)

    mask_b = rows["pass_dxy"] == 1
    truth_b = H4.subset(truth, mask_b)
    cmp_ab = M.compare_cells(truth, truth_b, cells, cells[mask_b], M.GRID_D4, seed=SEED,
                             mmd_max_points=MMD_POINTS)

    payload = {
        "task": "H5",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": H4.git_commit(),
        "dataset": args.dataset,
        "dataset_manifest_sha256": H4.sha256_of(paths.manifest_path(args.dataset)),
        "seeds": {"sampling": args.seed, "metrics": SEED, "bootstrap": SEED},
        "params_cut_a": {
            "path": str(a_path.relative_to(ROOT)),
            "sha256": H4.sha256_of(a_path),
            "compute_seconds": a_seconds,
            "n_used": (pa.get("cut") or {}).get("n_used"),
            "n_cells": len(pa.get("cells", [])),
            "merge_rule": pa.get("merge_rule"),
        },
        "params_cut_b": {"path": str(PARAMS_B.relative_to(ROOT)), "sha256": H4.sha256_of(PARAMS_B),
                         "n_used": (pb.get("cut") or {}).get("n_used")},
        "param_diffs_A_vs_B": param_diffs(pa, pb),
        "val_cut_a": {
            "n_rows": int(n_val),
            "sample_stats_truth": M.sample_stats(truth["r_k"]),
            "sample_stats_model": M.sample_stats(model_res["r_k"]),
            "compare_cells_summary": summarize_cmp(cmp_a),
            "n_flags_bit3": int((np.asarray(out["flags"]) & 8).astype(bool).sum()),
        },
        "zero_reference_cut_a": ref_a,
        "truth_cut_a_vs_cut_b": {
            "n_rows_a": int(n_val),
            "n_rows_b": int(mask_b.sum()),
            "sample_stats_a": M.sample_stats(truth["r_k"]),
            "sample_stats_b": M.sample_stats(truth_b["r_k"]),
            "f3_a_minus_b": float(M.sample_stats(truth["r_k"])["f3"] - M.sample_stats(truth_b["r_k"])["f3"]),
            "f5_a_minus_b": float(M.sample_stats(truth["r_k"])["f5"] - M.sample_stats(truth_b["r_k"])["f5"]),
            "compare_cells_summary": summarize_cmp(cmp_ab),
            "compare_cells": cmp_ab,
            "note": "cut A (model side) vs cut B (reference side); per-cell table in compare_cells.cells",
        },
        "cut_a_40cell_table": cmp_a.get("cells", []),
        "notes": [
            "params A are refit from train with cut A (no pass_dxy requirement) using b0 compute_params.",
            "model A is sampled once on val cut A with seed 20261106; its 40-cell table is cmp_a.",
            "zero reference for cut A uses event%20 halves inside val (same rule as H4).",
            "truth A vs truth B is not a model comparison: cut A sample is the model side, cut B the reference side.",
            "第 3 节报告的 H5 数字应引用本文件字段：truth_cut_a_vs_cut_b.f3_a_minus_b / f5_a_minus_b。",
        ],
    }
    H4.write_json(VERIFY / "H5_cut_sensitivity.json", payload)
    H4.log("H5 done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
