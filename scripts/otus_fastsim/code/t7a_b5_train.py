# -*- coding: utf-8 -*-
"""J7 / T7a: train the B5 baseline (Fast Perfekt-style refinement of B0e).

B5 = B0e quantile sampling of r = (r_k, d_eta, d_phi) plus a learned correction
dr = g(r, c) added to r_k.  g is an MLP with 3 hidden layers of width 128 and
SiLU activations; c = (q, 1/pt, eta, sin(phi), cos(phi)) standardised on the
train split.  The loss is

    L = sum_{bw in 0.5, 1, 2 x median pairwise distance}
            MMD^2(truth residuals, model residuals; Gaussian kernel bw)
        + 1e-3 * mean(||dr||^2)

where each mini-batch of 2,048 rows is drawn from a single D4 x charge cell
(40 cells).  Adam, lr 1e-3, at most 10 epochs, early stop on the val MMD^2 with
patience 2.  Only the MLP is trained; the B0e tables are frozen.

The script is deterministic for a fixed machine: seed 20261106, per-epoch
permutations derived from it, and all training noise generated on CPU.

Usage:
    python code/t7a_b5_train.py                     # full training + export
    python code/t7a_b5_train.py --max-epochs 1 --limit-steps 20   # smoke
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent / "repo"
for _p in (str(REPO_ROOT / "src"), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from torch import nn  # noqa: E402

from otus_fastsim import export, paths  # noqa: E402
from otus_fastsim.models.b0e_empirical import B0eEmpirical  # noqa: E402
from otus_fastsim.models.b5_refine import (  # noqa: E402
    B5Refine,
    MLP_CONFIG,
    make_mlp,
    median_pairwise_distance,
    mmd2_multibandwidth,
)
from otus_fastsim.models.b5_refine import _mmd2_gaussian  # noqa: E402

DATASET = "sim12353_muons_v1"
SEED = 20261106
BATCH_SIZE = 2048
LEARNING_RATE = 1e-3
MAX_EPOCHS = 10
PATIENCE = 2
REGULARISER = 1e-3
BANDWIDTH_FACTORS = (0.5, 1.0, 2.0)
VAL_MAX_POINTS = 4096
VAL_SUBSAMPLE_SEED = SEED

ETA_D4 = np.asarray([0.0, 0.6, 1.2, 1.8, 2.4], dtype=np.float64)
PT_D4 = np.asarray([3.5, 5.0, 8.0, 15.0, 40.0, 200.0], dtype=np.float64)
N_ETA_D4 = ETA_D4.size - 1
N_PT_D4 = PT_D4.size - 1
N_D4_CELLS = 2 * N_ETA_D4 * N_PT_D4

DEFAULT_WEIGHTS = REPO_ROOT / "artifacts" / "b5_refine_v1.pt"
DEFAULT_CURVE = REPO_ROOT.parent / "verify" / "T7a" / "J7_b5_training.json"
DEFAULT_ONNX = REPO_ROOT / "artifacts" / "b5_refine_io_v1.onnx"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def d4_cell_index(pt, eta, q):
    """D4 x charge cell index (0..39) and the out-of-grid mask."""
    eta_abs = np.abs(eta)
    eta_bin = np.searchsorted(ETA_D4[1:-1], eta_abs, side="right")
    pt_bin = np.searchsorted(PT_D4[1:-1], pt, side="right")
    outside = (eta_abs >= ETA_D4[-1]) | (pt < PT_D4[0]) | (pt >= PT_D4[-1])
    cell = (eta_bin * N_PT_D4 + pt_bin) * 2 + np.where(np.asarray(q) == 1, 0, 1)
    return cell.astype(np.int64), outside


def _condition_matrix(q, pt, eta, phi):
    """Raw (unstandardised) c = (q, 1/pt, eta, sin phi, cos phi)."""
    return np.stack(
        [
            np.asarray(q, dtype=np.float64),
            1.0 / np.asarray(pt, dtype=np.float64),
            np.asarray(eta, dtype=np.float64),
            np.sin(np.asarray(phi, dtype=np.float64)),
            np.cos(np.asarray(phi, dtype=np.float64)),
        ],
        axis=1,
    )


def load_split(split_value: int, *, subsample_cap: int | None = None):
    """Stream one split of the dataset and bucket rows by D4 x charge cell.

    Returns (cells, stats, condition moments).  Test split (2) is refused.
    """
    if split_value not in (0, 1):
        raise ValueError(f"refusing to read split {split_value}: only train (0) and val (1) are allowed (R3)")
    root = paths.dataset_dir(DATASET)
    shards = sorted(root.glob("part-*.npz"))
    if not shards:
        raise FileNotFoundError("no part-*.npz under " + str(root))

    buckets: list[list[tuple[np.ndarray, ...]]] = [[ ] for _ in range(N_D4_CELLS)]
    n_rows_total = 0
    n_cut = 0
    n_outside = 0
    n_nonfinite = 0
    n_kept = 0
    moment_sum = np.zeros(5, dtype=np.float64)
    moment_sq = np.zeros(5, dtype=np.float64)
    rows_by_shard = []
    for shard in shards:
        with np.load(shard, allow_pickle=False) as z:
            split = z["split"]
            mask = (split == split_value) & (z["pass_dxy"] == 1)
            idx = np.flatnonzero(mask)
            n_rows_total += int(split.size)
            n_cut += int(idx.size)
            rows_by_shard.append({"file": shard.name, "rows_used": int(idx.size)})
            if idx.size == 0:
                continue
            gen_pt = np.asarray(z["gen_pt"][idx], dtype=np.float64)
            gen_eta = np.asarray(z["gen_eta"][idx], dtype=np.float64)
            gen_phi = np.asarray(z["gen_phi"][idx], dtype=np.float64)
            gen_q = np.asarray(z["gen_charge"][idx], dtype=np.int8)
            reco_pt = np.asarray(z["reco_pt"][idx], dtype=np.float64)
            reco_eta = np.asarray(z["reco_eta"][idx], dtype=np.float64)
            reco_phi = np.asarray(z["reco_phi"][idx], dtype=np.float64)

        r_k = gen_pt / reco_pt - 1.0
        d_eta = reco_eta - gen_eta
        d_phi = (reco_phi - gen_phi + np.pi) % (2.0 * np.pi) - np.pi
        d_phi = np.where(d_phi <= -np.pi, np.pi, d_phi)
        finite = np.isfinite(r_k) & np.isfinite(d_eta) & np.isfinite(d_phi)
        n_nonfinite += int((~finite).sum())
        cell, outside = d4_cell_index(gen_pt, gen_eta, gen_q)
        n_outside += int(outside.sum())
        keep = finite & ~outside
        if not keep.any():
            continue
        cell = cell[keep]
        residuals = np.stack([r_k[keep], d_eta[keep], d_phi[keep]], axis=1).astype(np.float32)
        pt32 = gen_pt[keep].astype(np.float32)
        eta32 = gen_eta[keep].astype(np.float32)
        phi32 = gen_phi[keep].astype(np.float32)
        q8 = gen_q[keep]
        condition = _condition_matrix(q8, pt32, eta32, phi32)
        n_kept += int(cell.size)
        moment_sum += condition.sum(axis=0)
        moment_sq += (condition * condition).sum(axis=0)

        order = np.argsort(cell, kind="stable")
        cell_s = cell[order]
        bounds = np.flatnonzero(np.diff(cell_s)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [int(cell_s.size)]))
        for start, end in zip(starts, ends):
            target = int(cell_s[start])
            selection = order[start:end]
            buckets[target].append((
                residuals[selection],
                pt32[selection],
                eta32[selection],
                phi32[selection],
                q8[selection],
            ))

    cells: dict[int, dict[str, Any]] = {}
    rng = np.random.default_rng(VAL_SUBSAMPLE_SEED)
    for cell_id in range(N_D4_CELLS):
        parts = buckets[cell_id]
        if not parts:
            raise AssertionError(f"cell {cell_id} has no rows in split {split_value}")
        residuals = np.concatenate([p[0] for p in parts], axis=0)
        pt = np.concatenate([p[1] for p in parts], axis=0)
        eta = np.concatenate([p[2] for p in parts], axis=0)
        phi = np.concatenate([p[3] for p in parts], axis=0)
        q = np.concatenate([p[4] for p in parts], axis=0)
        n_full = int(residuals.shape[0])
        if subsample_cap is not None and n_full > subsample_cap:
            pick = rng.choice(n_full, size=subsample_cap, replace=False)
            pick.sort()
            residuals = residuals[pick]
            pt = pt[pick]
            eta = eta[pick]
            phi = phi[pick]
            q = q[pick]
        cells[cell_id] = {
            "res": residuals,
            "pt": pt,
            "eta": eta,
            "phi": phi,
            "q": q,
            "n_full": n_full,
            "n_used": int(residuals.shape[0]),
        }

    mean = moment_sum / max(n_kept, 1)
    var = moment_sq / max(n_kept, 1) - mean * mean
    var = np.clip(var, 1e-12, None)
    stats = {
        "split": int(split_value),
        "n_rows_total": int(n_rows_total),
        "n_cut_b": int(n_cut),
        "n_outside_d4": int(n_outside),
        "n_nonfinite": int(n_nonfinite),
        "n_kept": int(n_kept),
        "shards": rows_by_shard,
        "cell_counts": [int(cells[c]["n_full"]) for c in range(N_D4_CELLS)],
    }
    condition_stats = {
        "components": ["q", "inv_pt", "eta", "sin_phi", "cos_phi"],
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in np.sqrt(var)],
        "n": int(n_kept),
        "definition": "raw c standardised as (c - mean) / std; statistics from the train split, cut B, rows inside the D4 grid",
    }
    return cells, stats, condition_stats


def _to_device(cell: dict[str, Any], device: torch.device):
    return (
        torch.from_numpy(cell["res"]).to(device),
        torch.from_numpy(cell["pt"]).to(device),
        torch.from_numpy(cell["eta"]).to(device),
        torch.from_numpy(cell["phi"]).to(device),
        torch.from_numpy(cell["q"]).to(device),
    )


def validate(
    model: B5Refine,
    val_cells: dict[int, dict[str, Any]],
    val_z: dict[int, torch.Tensor],
    val_bandwidth: dict[int, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    """Per-cell val MMD^2 on the same three bandwidths as the training loss.

    The early-stopping scalar is the mean over the 40 D4 x charge cells of the
    sum of the 0.5x, 1x and 2x truth-median-distance MMD^2 values.  The 1x value
    is also reported separately so it can be compared with the B0e null level.
    """
    model.eval()
    totals: list[float] = []
    singles: list[float] = []
    per_bandwidth: list[torch.Tensor] = []
    with torch.no_grad():
        for cell_id in range(N_D4_CELLS):
            cell = val_cells[cell_id]
            residuals, pt, eta, phi, q = _to_device(cell, device)
            z = val_z[cell_id].to(device)
            model_residuals, _index = model.base.sample_residuals(q, pt, eta, phi, z)
            condition = model.condition(q, pt, eta, phi)
            delta = model.delta_r(model_residuals, condition)
            refined = model_residuals + delta
            base = val_bandwidth[cell_id].to(device)
            mmd_sum, values = mmd2_multibandwidth(
                residuals, refined, [base * factor for factor in BANDWIDTH_FACTORS]
            )
            totals.append(float(mmd_sum.item()))
            singles.append(float(values[1].item()))
            per_bandwidth.append(values.detach().cpu())
    bandwidth_means = torch.stack(per_bandwidth).mean(dim=0).tolist()
    return {
        "val_mmd": float(np.mean(totals)),
        "val_mmd_per_cell": totals,
        "val_mmd_per_bandwidth_mean": [float(value) for value in bandwidth_means],
        "val_mmd_single_bandwidth": float(np.mean(singles)),
    }


def build_val_auxiliary(val_cells, device):
    """Fixed val noise and per-cell truth bandwidth (seed 20261106)."""
    val_z: dict[int, torch.Tensor] = {}
    val_bandwidth: dict[int, torch.Tensor] = {}
    for cell_id in range(N_D4_CELLS):
        cell = val_cells[cell_id]
        generator = torch.Generator(device="cpu").manual_seed(VAL_SUBSAMPLE_SEED + 100000 + cell_id)
        z = torch.randn(cell["n_used"], 3, generator=generator, dtype=torch.float32)
        val_z[cell_id] = z
        truth = torch.from_numpy(cell["res"])
        val_bandwidth[cell_id] = median_pairwise_distance(truth).detach()
    return val_z, val_bandwidth


def train(
    *,
    max_epochs: int = MAX_EPOCHS,
    limit_steps: int | None = None,
    device_name: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    if device_name:
        device = torch.device(device_name)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = {
        "device_type": device.type,
        "name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if device.type == "cuda"
        else None,
    }

    if verbose:
        print("[b5] loading train split ...", flush=True)
    t_load = time.perf_counter()
    train_cells, train_stats, condition_stats = load_split(0)
    if verbose:
        print("[b5] loading val split (subsample <= %d per cell) ..." % VAL_MAX_POINTS, flush=True)
    val_cells, val_stats, _ = load_split(1, subsample_cap=VAL_MAX_POINTS)
    load_seconds = time.perf_counter() - t_load
    train_rows = sum(c["n_full"] for c in train_cells.values())
    val_rows_full = sum(c["n_full"] for c in val_cells.values())
    val_rows_used = sum(c["n_used"] for c in val_cells.values())
    if verbose:
        print("[b5] train_rows=%d val_rows=%d used=%d load_s=%.1f" % (
            train_rows, val_rows_full, val_rows_used, load_seconds), flush=True)

    base = B0eEmpirical.from_artifacts()
    model = B5Refine(
        base,
        condition_stats["mean"],
        condition_stats["std"],
        b0e_table_sha256=str(base.table_summary.get("sha256", "")),
    ).to(device)
    model.base.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    n_parameters = sum(p.numel() for p in model.mlp.parameters())

    train_data = {c: _to_device(train_cells[c], device) for c in range(N_D4_CELLS)}
    val_z, val_bandwidth = build_val_auxiliary(val_cells, device)
    if verbose:
        print("[b5] params=%d device=%s (%s)" % (n_parameters, device, gpu["name"]), flush=True)

    # Initial val MMD^2 = B0e (Delta r = 0). Early stopping keeps this state if
    # no epoch improves on it (best_epoch = -1 -> zero-initialised MLP).
    initial_val = validate(model, val_cells, val_z, val_bandwidth, device)
    initial_val_mmd = initial_val["val_mmd"]
    initial_val_mmd_single = initial_val["val_mmd_single_bandwidth"]
    if verbose:
        print("[b5] initial val MMD^2 (3-band sum) = %.6e, 1x band = %.6e (B0e, Delta r = 0)"
              % (initial_val_mmd, initial_val_mmd_single), flush=True)

    epoch_records: list[dict[str, Any]] = []
    best_val = float(initial_val_mmd)
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = {
        k: v.detach().cpu().clone() for k, v in model.mlp.state_dict().items()
    }
    no_improve = 0
    stopped_epoch = max_epochs - 1
    train_generator = torch.Generator(device="cpu").manual_seed(SEED)
    total_steps = 0

    for epoch in range(max_epochs):
        t_epoch = time.perf_counter()
        model.train()
        model.base.eval()
        loss_sum = 0.0
        mmd_sum = 0.0
        reg_sum = 0.0
        rows_seen = 0
        steps = 0
        epoch_rng = np.random.default_rng(SEED + epoch)
        cell_order = epoch_rng.permutation(N_D4_CELLS)
        for cell_id in cell_order:
            residuals, pt, eta, phi, q = train_data[int(cell_id)]
            n = int(residuals.shape[0])
            permutation = torch.from_numpy(epoch_rng.permutation(n)).to(device)
            for start in range(0, n, BATCH_SIZE):
                if limit_steps is not None and steps >= limit_steps:
                    break
                selection = permutation[start:start + BATCH_SIZE]
                if selection.numel() < 2:
                    continue
                batch_residuals = residuals[selection]
                batch_pt = pt[selection]
                batch_eta = eta[selection]
                batch_phi = phi[selection]
                batch_q = q[selection]
                batch_size = int(selection.numel())
                z = torch.randn(batch_size, 3, generator=train_generator, dtype=torch.float32).to(device)

                with torch.no_grad():
                    base_residuals, _index = model.base.sample_residuals(
                        batch_q, batch_pt, batch_eta, batch_phi, z)
                condition = model.condition(batch_q, batch_pt, batch_eta, batch_phi)
                delta = model.delta_r(base_residuals, condition)
                model_residuals = base_residuals + delta
                bandwidth = median_pairwise_distance(batch_residuals)
                bandwidths = [bandwidth * factor for factor in BANDWIDTH_FACTORS]
                mmd_loss, _per_bw = mmd2_multibandwidth(batch_residuals, model_residuals, bandwidths)
                reg = delta.pow(2).mean()
                loss = mmd_loss + REGULARISER * reg

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                loss_sum += float(loss.item()) * batch_size
                mmd_sum += float(mmd_loss.item()) * batch_size
                reg_sum += float(reg.item()) * batch_size
                rows_seen += batch_size
                steps += 1
                total_steps += 1
            if limit_steps is not None and steps >= limit_steps:
                break

        train_seconds = time.perf_counter() - t_epoch
        val = validate(model, val_cells, val_z, val_bandwidth, device)
        val_mmd = val["val_mmd"]
        per_cell = val["val_mmd_per_cell"]
        improved = val_mmd < best_val
        if improved:
            best_val = val_mmd
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.mlp.state_dict().items()}
        else:
            no_improve += 1
        record = {
            "epoch": int(epoch),
            "train_loss": loss_sum / max(rows_seen, 1),
            "train_mmd": mmd_sum / max(rows_seen, 1),
            "train_regulariser": reg_sum / max(rows_seen, 1),
            "train_rows_seen": int(rows_seen),
            "steps": int(steps),
            "epoch_seconds": round(train_seconds, 3),
            "val_mmd": val_mmd,
            "val_mmd_single_bandwidth": val["val_mmd_single_bandwidth"],
            "val_mmd_per_bandwidth": val["val_mmd_per_bandwidth_mean"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "seed": SEED,
            "epoch_seed": int(SEED + epoch),
            "val_mmd_per_cell_median": float(np.median(per_cell)),
            "val_mmd_per_cell_min": float(np.min(per_cell)),
            "val_mmd_per_cell_max": float(np.max(per_cell)),
            "is_best": bool(improved),
        }
        epoch_records.append(record)
        if verbose:
            print("[b5] epoch %d steps=%d loss=%.6e mmd=%.6e reg=%.3e val3=%.6e val1=%.6e%s time=%.1fs" % (
                epoch, steps, record["train_loss"], record["train_mmd"], record["train_regulariser"],
                val_mmd, record["val_mmd_single_bandwidth"], " *" if improved else "", train_seconds), flush=True)
        stopped_epoch = epoch
        if no_improve >= PATIENCE:
            if verbose:
                print("[b5] early stop: no improvement for %d epochs" % no_improve, flush=True)
            break

    if best_state is None:
        raise RuntimeError("training finished without a best state")
    model.mlp.load_state_dict(best_state)
    model.eval()
    total_seconds = time.perf_counter() - t_start

    result = {
        "started_at_utc": None,
        "gpu": gpu,
        "n_parameters": int(n_parameters),
        "load_seconds": round(load_seconds, 3),
        "train_rows": train_rows,
        "val_rows_full": val_rows_full,
        "val_rows_used": val_rows_used,
        "train_stats": train_stats,
        "val_stats": val_stats,
        "condition_stats": condition_stats,
        "initial_val_mmd": float(initial_val_mmd),
        "initial_val_mmd_single_bandwidth": float(initial_val_mmd_single),
        "initial_val_mmd_per_bandwidth": initial_val["val_mmd_per_bandwidth_mean"],
        "initial_val_mmd_per_cell_median": float(np.median(initial_val["val_mmd_per_cell"])),
        "initial_val_mmd_per_cell_min": float(np.min(initial_val["val_mmd_per_cell"])),
        "initial_val_mmd_per_cell_max": float(np.max(initial_val["val_mmd_per_cell"])),
        "epochs": epoch_records,
        "early_stop": {
            "patience": PATIENCE,
            "val_mmd_definition": "mean over the 40 D4 x charge cells of the sum of 0.5x/1x/2x truth-median-distance Gaussian MMD^2",
            "best_epoch": int(best_epoch),
            "best_val_mmd": float(best_val),
            "stopped_epoch": int(stopped_epoch),
            "epochs_run": len(epoch_records),
        },
        "total_steps": int(total_steps),
        "train_seconds": round(total_seconds - load_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "model": model,
        "best_state": best_state,
    }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train the B5 baseline")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--limit-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--out-curve", default=str(DEFAULT_CURVE))
    parser.add_argument("--out-onnx", default=str(DEFAULT_ONNX))
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    result = train(max_epochs=args.max_epochs, limit_steps=args.limit_steps, device_name=args.device)
    model: B5Refine = result["model"]
    weights_path = Path(args.out_weights)
    curve_path = Path(args.out_curve)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_id": "b5_refine",
        "params_version": "v1",
        "format": "b5_refine_v1",
        "seed": SEED,
        "created_at_utc": utc_now(),
        "mlp_config": MLP_CONFIG,
        "condition_mean": model.condition_mean.detach().cpu(),
        "condition_std": model.condition_std.detach().cpu(),
        "b0e_table_sha256": model.b0e_table_sha256,
        "b0e_table_file": str(model.base.table_summary.get("file", "")),
        "b0e_metadata_sha256": paths.sha256_file(
            REPO_ROOT / "artifacts" / "b0e_quantiles_v1.json"),
        "mlp_state_dict": model.mlp.state_dict(),
        "train_info": {
            "seed": SEED,
            "epochs_run": result["early_stop"]["epochs_run"],
            "best_epoch": result["early_stop"]["best_epoch"],
            "best_val_mmd": result["early_stop"]["best_val_mmd"],
            "initial_val_mmd": result["initial_val_mmd"],
            "initial_val_mmd_single_bandwidth": result["initial_val_mmd_single_bandwidth"],
            "val_mmd_definition": result["early_stop"]["val_mmd_definition"],
            "train_rows": result["train_rows"],
            "val_rows_used": result["val_rows_used"],
            "total_seconds": result["total_seconds"],
            "gpu": result["gpu"],
            "config": {
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "max_epochs": args.max_epochs,
                "patience": PATIENCE,
                "regulariser": REGULARISER,
                "bandwidth_factors": list(BANDWIDTH_FACTORS),
            },
        },
    }
    torch.save(checkpoint, weights_path)
    weights_sha = paths.sha256_file(weights_path)

    onnx_info = None
    curve = {
        "task": "T7a J7 B5 training",
        "model_id": "b5_refine",
        "created_at_utc": utc_now(),
        "tag": args.tag,
        "seed": SEED,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": result["gpu"],
        "config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "max_epochs": args.max_epochs,
            "limit_steps_per_epoch": args.limit_steps,
            "patience": PATIENCE,
            "regulariser": REGULARISER,
            "bandwidth_factors": list(BANDWIDTH_FACTORS),
            "bandwidth_definition": "0.5x, 1x, 2x the batch median pairwise Euclidean distance of the truth residuals",
            "mmd": "biased V-statistic, Gaussian kernel exp(-d^2 / bw^2), 3-D residuals (r_k, d_eta, d_phi) in raw physical units",
            "batch_sampling": "2,048 rows from a single D4 x charge cell (40 cells), one pass over the train rows per epoch",
            "mlp": MLP_CONFIG,
            "loss": "sum_bw MMD^2 + 1e-3 * mean(||dr||^2)",
            "train_split": "sim12353_muons_v1 train, cut B (pass_dxy == 1), rows inside the D4 grid",
            "val_split": "sim12353_muons_v1 val, cut B, <= %d rows per D4 cell" % VAL_MAX_POINTS,
            "seed": SEED,
        },
        "data": {
            "train_rows": result["train_rows"],
            "val_rows_full": result["val_rows_full"],
            "val_rows_used": result["val_rows_used"],
            "train_cell_counts": result["train_stats"]["cell_counts"],
            "val_cell_counts_full": result["val_stats"]["cell_counts"],
            "train_split_stats": {k: v for k, v in result["train_stats"].items() if k != "cell_counts"},
            "val_split_stats": {k: v for k, v in result["val_stats"].items() if k != "cell_counts"},
            "condition_stats": result["condition_stats"],
        },
        "model": {
            "n_parameters": result["n_parameters"],
            "mlp_config": MLP_CONFIG,
            "b0e_table_sha256": model.b0e_table_sha256,
        },
        "initial_val_mmd": result["initial_val_mmd"],
        "initial_val_mmd_per_cell_median": result["initial_val_mmd_per_cell_median"],
        "initial_val_mmd_per_cell_min": result["initial_val_mmd_per_cell_min"],
        "initial_val_mmd_per_cell_max": result["initial_val_mmd_per_cell_max"],
        "epochs": result["epochs"],
        "early_stop": result["early_stop"],
        "timing": {
            "load_seconds": result["load_seconds"],
            "train_seconds": result["train_seconds"],
            "total_seconds": result["total_seconds"],
            "total_steps": result["total_steps"],
        },
        "artifacts": {
            "weights": {
                "path": str(weights_path),
                "size_bytes": int(weights_path.stat().st_size),
                "sha256": weights_sha,
            },
            "b0e_table": {
                "path": str(REPO_ROOT / "artifacts" / "b0e_quantiles_v1.npz"),
                "sha256": model.b0e_table_sha256,
            },
            "onnx": onnx_info,
        },
        "deviations": [],
        "notes": [
            "Only the MLP is trained (R2); the B0e quantile tables stay frozen.",
            "Test split (event % 10 == 0) is never read; the loader refuses split 2 (R3).",
            "Rows outside the D4 grid (|eta| >= 2.4 or pT outside [3.5, 200)) are excluded from the B5 training domain.",
            "Val MMD^2 is the mean over the 40 D4 x charge cells of the sum of the 0.5x/1x/2x truth-median-distance Gaussian MMD^2 values (same bandwidth set as the training loss); the 1x-band value is reported separately in val_mmd_single_bandwidth.",
            "Training noise is drawn on CPU from a seeded torch generator; batch order is derived from seed 20261106 + epoch.",
            "Early stopping compares each epoch with the initial val MMD^2 of B0e (Delta r = 0); best_epoch = -1 means no epoch improved and the saved weights emit Delta r = 0 (B5 == B0e).",
        ],
    }
    # Write the curve before the ONNX export so a failed export cannot lose the
    # training record; the curve is rewritten with the export result afterwards.
    curve_path.write_text(json.dumps(curve, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.no_export:
        # export.export_model traces with CPU dummy inputs, so the trained model
        # has to be moved back to CPU before torch.onnx.export.
        model.to("cpu")
        export_result = export.export_model(model=model, out=Path(args.out_onnx), selfcheck=True)
        onnx_info = {
            "path": str(export_result.path),
            "size_bytes": int(export_result.size_bytes),
            "sha256": export_result.sha256,
            "opset": int(export_result.opset),
            "torch_onnx_max_abs_diff": float(export_result.parity.get("max", 0.0)),
            "parity": export_result.parity,
        }
        curve["artifacts"]["onnx"] = onnx_info
        curve_path.write_text(json.dumps(curve, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print("wrote " + str(weights_path) + " (" + str(weights_path.stat().st_size) + " B)")
    print("wrote " + str(curve_path))
    print("best_epoch=%d best_val_mmd=%.6e epochs_run=%d total_seconds=%.1f" % (
        result["early_stop"]["best_epoch"], result["early_stop"]["best_val_mmd"],
        result["early_stop"]["epochs_run"], result["total_seconds"]))
    if onnx_info:
        print("onnx %s (%d B) parity_max=%s" % (
            onnx_info["path"], onnx_info["size_bytes"], onnx_info["torch_onnx_max_abs_diff"]))
    print("total wall seconds (including export): %.1f" % (time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
