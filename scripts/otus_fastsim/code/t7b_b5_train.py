# -*- coding: utf-8 -*-
"""T7b S4: train the B5 v2 refinement network on caliber B'.

B5 v2 = B0e (v2 quantile table, caliber B') plus a learned three-component
correction dr = g(r, c):

    r     = B0e sample of (r_k, d_eta, d_phi)
    c     = (q, 1/pt, eta, sin(phi), cos(phi)) standardised on the B' train split
    dr    = g(r, c)        MLP 8 -> 128 -> 128 -> 128 -> 3, SiLU, zero-init head

Unlike T7a J7 (3-D raw-residual MMD^2, lr 1e-3), this version follows
PREREG_G2 v1.1 section 3.2: the loss is a multi-bandwidth Gaussian-kernel
MMD^2 on the 7-D joint feature

    (r_k, d_eta, d_phi, sin(phi), cos(phi), eta_tilde, log pt_tilde)

where eta_tilde and log pt_tilde are standardised with B' train statistics,
bandwidths are 0.5x / 1x / 2x the median pairwise distance of the batch's
truth joint features, and the ridge term is 1e-3 * mean(||dr||^2).  Adam with
lr 1e-4, mini-batches of 2,048 rows drawn from a single D4 x charge cell
(metrics.cell_index(..., metrics.GRID_D4)), at most 10 epochs, early stop on
the val joint-feature MMD^2 (patience 2), seed 20261106, GPU.

Only the MLP is trained; the B0e v2 tables stay frozen.  The test split is
never read (split 2 is refused).  Training happens exactly once; --smoke is a
plumbing check that writes no artifacts.

Outputs:
    artifacts/b5_refine_v2.pt
    artifacts/b5_refine_io_v2.onnx
    verify/T7b/S4_b5_training.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

from otus_fastsim import caliber, export, metrics, paths  # noqa: E402
from otus_fastsim.models.b0e_empirical import B0eEmpirical  # noqa: E402
from otus_fastsim.models.b5_refine import (  # noqa: E402
    B5Refine,
    MLP_CONFIG,
    median_pairwise_distance,
    mmd2_multibandwidth,
)

DATASET = "sim12353_muons_v1"
CALIBER = "Bprime"
SEED = 20261106
BATCH_SIZE = 2048
LEARNING_RATE = 1e-4
MAX_EPOCHS = 10
PATIENCE = 2
REGULARISER = 1e-3
BANDWIDTH_FACTORS = (0.5, 1.0, 2.0)
VAL_MAX_POINTS = 4096
VAL_SUBSAMPLE_SEED = SEED
GRID = metrics.GRID_D4
N_CELLS = int(GRID.n_cells)
OUTSIDE_INDEX = int(GRID.outside_index)

ARTIFACTS = REPO_ROOT / "artifacts"
B0E_TABLE = ARTIFACTS / "b0e_quantiles_v2.npz"
B0E_METADATA = ARTIFACTS / "b0e_quantiles_v2.json"
B0_PARAMS_V2 = ARTIFACTS / "b0_gauss_params_v2.json"

DEFAULT_WEIGHTS = ARTIFACTS / "b5_refine_v2.pt"
DEFAULT_CURVE = REPO_ROOT.parent / "verify" / "T7b" / "S4_b5_training.json"
DEFAULT_ONNX = ARTIFACTS / "b5_refine_io_v2.onnx"

JOINT_FEATURE_DEFINITION = (
    "(r_k, d_eta, d_phi, sin(phi), cos(phi), eta_tilde, log_pt_tilde); "
    "eta_tilde = (eta - mean) / std and log_pt_tilde = (log(pt) - mean) / std "
    "with B' train statistics"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
    """Stream one split, apply the caliber B' mask and bucket by D4 x charge cell.

    Returns (cells, stats, condition_stats, normalization_stats).  Split 2
    (test) is refused before any file is opened (R3).
    """
    if split_value not in (0, 1):
        raise ValueError(
            "refusing to read split %r: only train (0) and val (1) are allowed (R3)" % (split_value,)
        )
    root = paths.dataset_dir(DATASET)
    shards = sorted(root.glob("part-*.npz"))
    if not shards:
        raise FileNotFoundError("no part-*.npz under " + str(root))

    buckets: list[list[tuple[np.ndarray, ...]]] = [[] for _ in range(N_CELLS)]
    n_rows_file_total = 0
    n_split_bprime = 0
    n_outside = 0
    n_nonfinite = 0
    n_kept = 0
    cond_sum = np.zeros(5, dtype=np.float64)
    cond_sq = np.zeros(5, dtype=np.float64)
    norm_sum = np.zeros(2, dtype=np.float64)
    norm_sq = np.zeros(2, dtype=np.float64)
    rows_by_shard = []

    for shard in shards:
        with np.load(shard, allow_pickle=False) as z:
            split = z["split"]
            keep_caliber = caliber.mask_from_mapping(
                {"dR": z["dR"], "pass_dxy": z["pass_dxy"], "gen_pt": z["gen_pt"]},
                CALIBER,
            )
            mask = (split == split_value) & keep_caliber
            idx = np.flatnonzero(mask)
            n_rows_file_total += int(split.size)
            n_split_bprime += int(idx.size)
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

        cell = metrics.cell_index(gen_pt, gen_eta, gen_q, GRID).astype(np.int64)
        outside = (cell == OUTSIDE_INDEX) | (cell < 0) | (cell >= N_CELLS)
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
        n_kept += int(cell.size)

        condition = _condition_matrix(q8, pt32, eta32, phi32)
        cond_sum += condition.sum(axis=0)
        cond_sq += (condition * condition).sum(axis=0)
        norm_raw = np.stack(
            [eta32.astype(np.float64), np.log(pt32.astype(np.float64))], axis=1
        )
        norm_sum += norm_raw.sum(axis=0)
        norm_sq += (norm_raw * norm_raw).sum(axis=0)

        order = np.argsort(cell, kind="stable")
        cell_s = cell[order]
        bounds = np.flatnonzero(np.diff(cell_s)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [int(cell_s.size)]))
        for start, end in zip(starts, ends):
            target = int(cell_s[start])
            selection = order[start:end]
            buckets[target].append(
                (
                    residuals[selection],
                    pt32[selection],
                    eta32[selection],
                    phi32[selection],
                    q8[selection],
                )
            )

    cells: dict[int, dict[str, Any]] = {}
    rng = np.random.default_rng(VAL_SUBSAMPLE_SEED)
    for cell_id in range(N_CELLS):
        parts = buckets[cell_id]
        if not parts:
            raise AssertionError("cell %d has no rows in split %d" % (cell_id, split_value))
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

    cond_mean = cond_sum / max(n_kept, 1)
    cond_var = np.clip(cond_sq / max(n_kept, 1) - cond_mean * cond_mean, 1e-12, None)
    norm_mean = norm_sum / max(n_kept, 1)
    norm_var = np.clip(norm_sq / max(n_kept, 1) - norm_mean * norm_mean, 1e-12, None)

    stats = {
        "split": int(split_value),
        "n_rows_file_total": int(n_rows_file_total),
        "n_split_bprime": int(n_split_bprime),
        "n_outside_d4": int(n_outside),
        "n_nonfinite": int(n_nonfinite),
        "n_kept": int(n_kept),
        "shards": rows_by_shard,
        "cell_counts": [int(cells[c]["n_full"]) for c in range(N_CELLS)],
    }
    condition_stats = {
        "components": ["q", "inv_pt", "eta", "sin_phi", "cos_phi"],
        "mean": [float(v) for v in cond_mean],
        "std": [float(v) for v in np.sqrt(cond_var)],
        "n": int(n_kept),
        "definition": "raw c standardised as (c - mean) / std; statistics from the B' train split (dR < 0.01 and pass_dxy == 1), rows inside the D4 grid",
    }
    normalization_stats = {
        "components": ["eta", "log_pt"],
        "mean": [float(v) for v in norm_mean],
        "std": [float(v) for v in np.sqrt(norm_var)],
        "n": int(n_kept),
        "definition": "eta_tilde = (eta - mean) / std, log_pt_tilde = (log(pt) - mean) / std; statistics from the B' train split, rows inside the D4 grid",
    }
    return cells, stats, condition_stats, normalization_stats


def _to_device(cell: dict[str, Any], device: torch.device):
    return (
        torch.from_numpy(cell["res"]).to(device),
        torch.from_numpy(cell["pt"]).to(device),
        torch.from_numpy(cell["eta"]).to(device),
        torch.from_numpy(cell["phi"]).to(device),
        torch.from_numpy(cell["q"]).to(device),
    )


def _joint_features(residuals, pt, eta, phi, norm_mean, norm_std):
    """7-D joint feature (r_k, d_eta, d_phi, sin phi, cos phi, eta_t, log pt_t)."""
    eta_t = (eta.to(torch.float32) - norm_mean[0]) / norm_std[0]
    log_pt_t = (torch.log(pt.to(torch.float32)) - norm_mean[1]) / norm_std[1]
    sin_phi = torch.sin(phi.to(torch.float32))
    cos_phi = torch.cos(phi.to(torch.float32))
    return torch.cat(
        [
            residuals,
            sin_phi.unsqueeze(1),
            cos_phi.unsqueeze(1),
            eta_t.unsqueeze(1),
            log_pt_t.unsqueeze(1),
        ],
        dim=1,
    )


def validate(
    model: B5Refine,
    val_cells: dict[int, dict[str, Any]],
    val_z: dict[int, torch.Tensor],
    val_bandwidth: dict[int, torch.Tensor],
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Per-cell val joint-feature MMD^2 on the same three bandwidths as training."""
    model.eval()
    totals: list[float] = []
    singles: list[float] = []
    per_bandwidth: list[torch.Tensor] = []
    delta_max = 0.0
    delta_abs_sum = 0.0
    delta_nonzero = 0
    delta_entries = 0
    with torch.no_grad():
        for cell_id in range(N_CELLS):
            cell = val_cells[cell_id]
            residuals, pt, eta, phi, q = _to_device(cell, device)
            z = val_z[cell_id].to(device)
            model_residuals, _index = model.base.sample_residuals(q, pt, eta, phi, z)
            condition = model.condition(q, pt, eta, phi)
            delta = model.delta_r(model_residuals, condition)
            refined = model_residuals + delta
            delta_max = max(delta_max, float(delta.abs().max().item()))
            delta_abs_sum += float(delta.abs().sum().item())
            delta_nonzero += int(torch.count_nonzero(delta).item())
            delta_entries += int(delta.numel())

            truth_joint = _joint_features(residuals, pt, eta, phi, norm_mean, norm_std)
            model_joint = _joint_features(refined, pt, eta, phi, norm_mean, norm_std)
            base = val_bandwidth[cell_id].to(device)
            mmd_sum, values = mmd2_multibandwidth(
                truth_joint, model_joint, [base * factor for factor in BANDWIDTH_FACTORS]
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
        "delta_r": {
            "max_abs": float(delta_max),
            "mean_abs": float(delta_abs_sum / max(delta_entries, 1)),
            "n_entries": int(delta_entries),
            "n_nonzero": int(delta_nonzero),
            "fraction_nonzero": float(delta_nonzero / max(delta_entries, 1)),
        },
    }


def build_val_auxiliary(val_cells, norm_mean: torch.Tensor, norm_std: torch.Tensor):
    """Fixed val noise and per-cell truth joint-feature bandwidth (seed 20261106)."""
    val_z: dict[int, torch.Tensor] = {}
    val_bandwidth: dict[int, torch.Tensor] = {}
    for cell_id in range(N_CELLS):
        cell = val_cells[cell_id]
        generator = torch.Generator(device="cpu").manual_seed(VAL_SUBSAMPLE_SEED + 100000 + cell_id)
        val_z[cell_id] = torch.randn(cell["n_used"], 3, generator=generator, dtype=torch.float32)
        truth = torch.from_numpy(cell["res"])
        pt = torch.from_numpy(cell["pt"])
        eta = torch.from_numpy(cell["eta"])
        phi = torch.from_numpy(cell["phi"])
        truth_joint = _joint_features(truth, pt, eta, phi, norm_mean, norm_std)
        val_bandwidth[cell_id] = median_pairwise_distance(truth_joint).detach()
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
        print("[b5-v2] loading B' train split ...", flush=True)
    t_load = time.perf_counter()
    train_cells, train_stats, condition_stats, normalization_stats = load_split(0)
    if verbose:
        print("[b5-v2] loading B' val split (subsample <= %d per cell) ..." % VAL_MAX_POINTS,
              flush=True)
    val_cells, val_stats, _, _ = load_split(1, subsample_cap=VAL_MAX_POINTS)
    load_seconds = time.perf_counter() - t_load
    train_rows = sum(c["n_full"] for c in train_cells.values())
    val_rows_full = sum(c["n_full"] for c in val_cells.values())
    val_rows_used = sum(c["n_used"] for c in val_cells.values())
    if verbose:
        print("[b5-v2] train_rows=%d val_rows=%d used=%d load_s=%.1f" % (
            train_rows, val_rows_full, val_rows_used, load_seconds), flush=True)

    base = B0eEmpirical.from_artifacts(B0E_TABLE, B0E_METADATA)
    if base.params_version != "v2":
        raise AssertionError("base params_version=%r != v2" % (base.params_version,))
    if base.cut.get("name") != CALIBER:
        raise AssertionError("base cut=%r != %s" % (base.cut.get("name"), CALIBER))
    model = B5Refine(
        base,
        condition_stats["mean"],
        condition_stats["std"],
        b0e_table_sha256=str(base.table_summary.get("sha256", "")),
    ).to(device)
    model.params_version = "v2"
    model.condition_definition = (
        "c = (q, 1/pt, eta, sin(phi), cos(phi)) standardised on the B' train split "
        "(dR < 0.01 and pass_dxy == 1), rows inside the D4 grid"
    )
    model.base.eval()
    optimizer = torch.optim.Adam(model.mlp.parameters(), lr=LEARNING_RATE)
    n_parameters = sum(p.numel() for p in model.mlp.parameters())

    norm_mean = torch.tensor(normalization_stats["mean"], dtype=torch.float32, device=device)
    norm_std = torch.tensor(normalization_stats["std"], dtype=torch.float32, device=device)

    train_data = {c: _to_device(train_cells[c], device) for c in range(N_CELLS)}
    val_z, val_bandwidth = build_val_auxiliary(val_cells, norm_mean.cpu(), norm_std.cpu())
    if verbose:
        print("[b5-v2] params=%d lr=%g device=%s (%s)" % (
            n_parameters, LEARNING_RATE, device, gpu["name"]), flush=True)

    initial_val = validate(
        model, val_cells, val_z, val_bandwidth, norm_mean, norm_std, device
    )
    initial_val_mmd = initial_val["val_mmd"]
    if verbose:
        print("[b5-v2] initial val joint MMD^2 (3-band sum) = %.6e, 1x band = %.6e (B0e, dr = 0)"
              % (initial_val_mmd, initial_val["val_mmd_single_bandwidth"]), flush=True)

    epoch_records: list[dict[str, Any]] = []
    best_val = float(initial_val_mmd)
    best_epoch = -1
    best_state: dict[str, torch.Tensor] = {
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
        bw_sums = np.zeros(len(BANDWIDTH_FACTORS), dtype=np.float64)
        rows_seen = 0
        steps = 0
        epoch_rng = np.random.default_rng(SEED + epoch)
        cell_order = epoch_rng.permutation(N_CELLS)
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
                batch_truth = residuals[selection]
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

                truth_joint = _joint_features(
                    batch_truth, batch_pt, batch_eta, batch_phi, norm_mean, norm_std)
                model_joint = _joint_features(
                    model_residuals, batch_pt, batch_eta, batch_phi, norm_mean, norm_std)
                bandwidth = median_pairwise_distance(truth_joint)
                bandwidths = [bandwidth * factor for factor in BANDWIDTH_FACTORS]
                mmd_loss, per_bw = mmd2_multibandwidth(truth_joint, model_joint, bandwidths)
                reg = delta.pow(2).sum(dim=1).mean()
                loss = mmd_loss + REGULARISER * reg

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                loss_sum += float(loss.item()) * batch_size
                mmd_sum += float(mmd_loss.item()) * batch_size
                reg_sum += float(reg.item()) * batch_size
                bw_sums += per_bw.detach().cpu().numpy().astype(np.float64) * batch_size
                rows_seen += batch_size
                steps += 1
                total_steps += 1
            if limit_steps is not None and steps >= limit_steps:
                break

        train_seconds = time.perf_counter() - t_epoch
        val = validate(model, val_cells, val_z, val_bandwidth, norm_mean, norm_std, device)
        val_mmd = val["val_mmd"]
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
            "train_mmd_per_bandwidth": [float(v) for v in bw_sums / max(rows_seen, 1)],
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
            "delta_r_max_abs": val["delta_r"]["max_abs"],
            "delta_r_fraction_nonzero": val["delta_r"]["fraction_nonzero"],
            "is_best": bool(improved),
        }
        epoch_records.append(record)
        if verbose:
            print("[b5-v2] epoch %d steps=%d loss=%.6e mmd=%.6e reg=%.3e val3=%.6e val1=%.6e "
                  "dmax=%.3e%s time=%.1fs" % (
                      epoch, steps, record["train_loss"], record["train_mmd"],
                      record["train_regulariser"], val_mmd,
                      record["val_mmd_single_bandwidth"], record["delta_r_max_abs"],
                      " *" if improved else "", train_seconds), flush=True)
        stopped_epoch = epoch
        if no_improve >= PATIENCE:
            if verbose:
                print("[b5-v2] early stop: no improvement for %d epochs" % no_improve, flush=True)
            break

    if best_state is None:
        raise RuntimeError("training finished without a best state")
    model.mlp.load_state_dict(best_state)
    model.eval()
    final_val = validate(model, val_cells, val_z, val_bandwidth, norm_mean, norm_std, device)
    total_seconds = time.perf_counter() - t_start

    result = {
        "started_at_utc": utc_now(),
        "gpu": gpu,
        "n_parameters": int(n_parameters),
        "load_seconds": round(load_seconds, 3),
        "train_rows": train_rows,
        "val_rows_full": val_rows_full,
        "val_rows_used": val_rows_used,
        "train_stats": train_stats,
        "val_stats": val_stats,
        "condition_stats": condition_stats,
        "normalization_stats": normalization_stats,
        "initial_val": initial_val,
        "initial_val_mmd": float(initial_val_mmd),
        "initial_val_mmd_single_bandwidth": float(initial_val["val_mmd_single_bandwidth"]),
        "initial_val_mmd_per_bandwidth": initial_val["val_mmd_per_bandwidth_mean"],
        "final_val": final_val,
        "epochs": epoch_records,
        "early_stop": {
            "patience": PATIENCE,
            "val_mmd_definition": "mean over the 40 D4 x charge cells of the sum of 0.5x/1x/2x truth-median-distance Gaussian MMD^2 computed on the 7-D joint feature",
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
    parser = argparse.ArgumentParser(description="Train the B5 v2 refinement network on caliber B'")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--limit-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--out-curve", default=str(DEFAULT_CURVE))
    parser.add_argument("--out-onnx", default=str(DEFAULT_ONNX))
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="plumbing check: 1 epoch / 20 steps, no artifacts written")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow overwriting an existing weights checkpoint")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    if args.smoke:
        result = train(max_epochs=1, limit_steps=20, device_name=args.device)
        print("[b5-v2][smoke] initial_val=%.6e val=%s best_epoch=%d epochs_run=%d steps=%d "
              "dmax=%.3e" % (
                  result["initial_val_mmd"], result["early_stop"]["best_val_mmd"],
                  result["early_stop"]["best_epoch"], result["early_stop"]["epochs_run"],
                  result["total_steps"], result["final_val"]["delta_r"]["max_abs"]))
        print("[b5-v2][smoke] no artifacts written; wall %.1fs" % (time.perf_counter() - t0))
        return 0

    weights_path = Path(args.out_weights)
    if weights_path.exists() and not args.overwrite:
        raise SystemExit(
            "refusing to overwrite %s (pass --overwrite only with Lead approval)" % weights_path
        )
    result = train(max_epochs=args.max_epochs, limit_steps=args.limit_steps, device_name=args.device)
    model: B5Refine = result["model"]
    curve_path = Path(args.out_curve)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_id": "b5_refine",
        "params_version": "v2",
        "format": "b5_refine_v2",
        "seed": SEED,
        "created_at_utc": utc_now(),
        "cut": dict(model.base.cut),
        "caliber": caliber.describe(CALIBER),
        "mlp_config": MLP_CONFIG,
        "condition_mean": model.condition_mean.detach().cpu(),
        "condition_std": model.condition_std.detach().cpu(),
        "normalization_mean": torch.tensor(result["normalization_stats"]["mean"], dtype=torch.float32),
        "normalization_std": torch.tensor(result["normalization_stats"]["std"], dtype=torch.float32),
        "joint_feature_definition": JOINT_FEATURE_DEFINITION,
        "b0e_table_sha256": model.b0e_table_sha256,
        "b0e_table_file": str(B0E_TABLE),
        "b0e_metadata_sha256": sha256_file(B0E_METADATA),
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
                "joint_feature_definition": JOINT_FEATURE_DEFINITION,
                "cell_rule": "metrics.cell_index(gen_pt, gen_eta, gen_charge, metrics.GRID_D4)",
                "loss": "sum_bw MMD^2(7-D joint) + 1e-3 * mean(||dr||^2)",
                "caliber": CALIBER,
            },
        },
    }
    torch.save(checkpoint, weights_path)
    weights_sha = sha256_file(weights_path)
    weights_size = int(weights_path.stat().st_size)

    b0_params = json.loads(B0_PARAMS_V2.read_text(encoding="utf-8"))
    curve = {
        "task": "T7b S4 B5 v2 training",
        "model_id": "b5_refine",
        "params_version": "v2",
        "created_at_utc": utc_now(),
        "tag": args.tag,
        "seed": SEED,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": result["gpu"],
        "caliber": caliber.describe(CALIBER),
        "inputs": {
            "dataset": DATASET,
            "dataset_dir": str(paths.dataset_dir(DATASET)),
            "dataset_manifest_sha256": b0_params.get("dataset_manifest_sha256"),
            "dataset_golden_values_sha256": b0_params.get("dataset_golden_values_sha256"),
            "b0e_table": {"path": str(B0E_TABLE), "sha256": model.b0e_table_sha256,
                          "size_bytes": int(B0E_TABLE.stat().st_size)},
            "b0e_metadata": {"path": str(B0E_METADATA), "sha256": sha256_file(B0E_METADATA),
                             "size_bytes": int(B0E_METADATA.stat().st_size)},
            "b0_params": {"path": str(B0_PARAMS_V2), "sha256": sha256_file(B0_PARAMS_V2),
                          "params_version": b0_params.get("params_version")},
        },
        "config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam (MLP parameters only)",
            "max_epochs": args.max_epochs,
            "limit_steps_per_epoch": args.limit_steps,
            "patience": PATIENCE,
            "regulariser": REGULARISER,
            "bandwidth_factors": list(BANDWIDTH_FACTORS),
            "bandwidth_definition": "0.5x, 1x, 2x the batch median pairwise Euclidean distance of the truth 7-D joint features",
            "joint_feature_definition": JOINT_FEATURE_DEFINITION,
            "loss": "sum_bw MMD^2(7-D joint) + 1e-3 * mean(||dr||^2)",
            "cell_rule": "metrics.cell_index(gen_pt, gen_eta, gen_charge, metrics.GRID_D4)",
            "grid": GRID.describe(),
            "batch_sampling": "2,048 rows from a single D4 x charge cell (40 cells), one pass over the B' train rows per epoch",
            "mlp": MLP_CONFIG,
            "train_split": "sim12353_muons_v1 train, caliber B' (dR < 0.01 and pass_dxy == 1), rows inside the D4 grid",
            "val_split": "sim12353_muons_v1 val, caliber B', <= %d rows per D4 cell" % VAL_MAX_POINTS,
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
            "normalization_stats": result["normalization_stats"],
        },
        "model": {
            "n_parameters": result["n_parameters"],
            "mlp_config": MLP_CONFIG,
            "b0e_table_sha256": model.b0e_table_sha256,
        },
        "initial_val": {
            "val_mmd": result["initial_val_mmd"],
            "val_mmd_single_bandwidth": result["initial_val_mmd_single_bandwidth"],
            "val_mmd_per_bandwidth": result["initial_val_mmd_per_bandwidth"],
            "delta_r": result["initial_val"]["delta_r"],
            "note": "B0e with dr = 0; early stopping keeps this state when no epoch improves (best_epoch = -1)",
        },
        "final_val": {
            "val_mmd": result["final_val"]["val_mmd"],
            "val_mmd_single_bandwidth": result["final_val"]["val_mmd_single_bandwidth"],
            "val_mmd_per_bandwidth": result["final_val"]["val_mmd_per_bandwidth_mean"],
            "delta_r": result["final_val"]["delta_r"],
            "note": "validation of the checkpoint actually saved (best state re-loaded)",
        },
        "epochs": result["epochs"],
        "early_stop": result["early_stop"],
        "identity": {
            "is_b0e_identical": bool(result["final_val"]["delta_r"]["max_abs"] == 0.0),
            "criterion": "best_epoch == -1 and max|dr| == 0 over all val rows",
            "max_abs_delta_r_over_val": result["final_val"]["delta_r"]["max_abs"],
        },
        "timing": {
            "load_seconds": result["load_seconds"],
            "train_seconds": result["train_seconds"],
            "total_seconds": result["total_seconds"],
            "total_steps": result["total_steps"],
            "wall_seconds_including_export": None,
        },
        "artifacts": {
            "weights": {"path": str(weights_path), "size_bytes": weights_size, "sha256": weights_sha},
            "b0e_table": {"path": str(B0E_TABLE), "sha256": model.b0e_table_sha256},
            "onnx": None,
        },
        "deviations": [
            "Loss and validation use the 7-D joint feature of PREREG_G2 v1.1 section 3.2 instead of the 3-D raw-residual MMD^2 used by T7a J7; val MMD^2 values are therefore not comparable with verify/T7a/J7_b5_training.json.",
            "Adam learning rate is 1e-4 (PREREG_G2 v1.1 section 3.2) instead of the v1 1e-3.",
            "The ridge term is 1e-3 * mean(||dr||^2) with ||dr||^2 summed over the three components (v1 used 1e-3 * mean over all nine entries, i.e. 1/3 of this value).",
            "Row selection uses caliber.mask_from_mapping(..., 'Bprime') and metrics.cell_index(..., metrics.GRID_D4); dR and pass_dxy are not hard-coded in this script.",
        ],
        "notes": [
            "Only the MLP is trained (R2); the B0e v2 quantile tables stay frozen.",
            "Test split (event % 10 == 0) is never read; the loader refuses split 2 (R3).",
            "Rows outside the D4 grid (|eta| >= 2.4 or pT outside [3.5, 200)) are excluded from the B5 training domain.",
            "Val MMD^2 is the mean over the 40 D4 x charge cells of the sum of the 0.5x/1x/2x truth-median-distance Gaussian MMD^2 values computed on the 7-D joint feature; the 1x-band value is reported separately.",
            "Training noise is drawn on CPU from a seeded torch generator; batch order is derived from seed 20261106 + epoch.",
            "Early stopping compares each epoch with the initial val MMD^2 of B0e (dr = 0); best_epoch = -1 means no epoch improved and the saved weights emit dr = 0 (B5 == B0e v2).",
        ],
    }
    curve_path.write_text(json.dumps(curve, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    onnx_info = None
    if not args.no_export:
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

    curve["timing"]["wall_seconds_including_export"] = round(time.perf_counter() - t0, 3)
    curve_path.write_text(json.dumps(curve, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print("wrote %s (%d B, sha256 %s)" % (weights_path, weights_size, weights_sha))
    print("wrote %s" % curve_path)
    print("best_epoch=%d best_val_mmd=%.6e epochs_run=%d total_seconds=%.1f" % (
        result["early_stop"]["best_epoch"], result["early_stop"]["best_val_mmd"],
        result["early_stop"]["epochs_run"], result["total_seconds"]))
    print("identity: b5==b0e %s (max|dr|=%.3e)" % (
        curve["identity"]["is_b0e_identical"], curve["identity"]["max_abs_delta_r_over_val"]))
    if onnx_info:
        print("onnx %s (%d B) sha256=%s parity_max=%s" % (
            onnx_info["path"], onnx_info["size_bytes"], onnx_info["sha256"],
            onnx_info["torch_onnx_max_abs_diff"]))
    print("total wall seconds (including export): %.1f" % (time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
