#!/usr/bin/env python
"""The mean map's parameter space, both directions, on one figure set.

Four questions this answers, all on the P1a paired pilot plus frozen checkpoints:

1. **What parameter space?** The per-muon conditional mean
   `E[log(pT_reco/pT_true) | |eta|, pT]` is a smooth function on TWO per-muon
   variables. The figure shows the measured (|eta|, pT) grid with per-cell
   occupancy, the fitted values of the low-capacity forms, and the residual after
   the fit -- i.e. the part of the signal that no map in that family can remove.
2. **How big is the excess of the network's map?** The frozen decoder's mean map
   is compared, in the same units, with the structured fit. The ratio is the
   amount of mean map the loss bought that the data does not support.
3. **Can the inverse be aligned?** Inversion is a property of the deterministic
   mean maps: the encoder's map `Ebar: x -> z` and the decoder's `Dbar: z -> x`
   are two 6-D maps with identical parameterisation, so alignment means
   `Ebar . Dbar = id` on the prior support. The probe measures, at fixed truth
   events, the local Jacobian of the decoder's mean map (finite differences) and
   the encoder's own mean-map norm, so the conditioning of the inverse is
   measured rather than assumed.
4. **Are we still unpaired?** Reported as provenance, not measured: the training
   path draws x and z independently (source-verified in the previous session);
   the pairs used here are the diagnostic/calibration instrument only.

Read-only. Writes figures plus a JSON; no checkpoint or data file modified.

Run::

    python scripts_joint/mean_map_parameterspace_probe.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    REPO_ROOT / "scripts",
    REPO_ROOT / "scripts_sota",
    REPO_ROOT / "scripts_joint",
    REPO_ROOT / "scripts_joint" / "upsilon",
    REPO_ROOT / "scripts" / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402
from paired_pilot_audit import EFFICIENCY_BINS, kinematics  # noqa: E402

DEFAULT_PAIRS = REPO_ROOT / "pilot_delphes" / "paired" / "delphes_pilot_pairs.h5"
CHECKPOINTS = {
    "kneeStd": REPO_ROOT / "outputs" / "cms_Joint" / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt",
    "MEANOFF": REPO_ROOT / "outputs" / "cms_Joint" / "Run_H_kneeStdMEANOFF" / "best_model.pt",
}
SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}
PT_BINS = [(2.0, 5.0), (5.0, 10.0), (10.0, 1e9)]
ETA_EDGES = [b[0] for b in EFFICIENCY_BINS] + [EFFICIENCY_BINS[-1][1]]


def log_ratio(pair: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """log(pT_out / pT_truth) with the pathological tail clipped.

    The trained mean map produces a heavy tail: a small fraction of events are
    pushed far enough in the cylindrical coordinates that the decoded transverse
    momentum leaves the physical range entirely. `mean_map_flatness_probe.py`
    measured this on the same checkpoint (final residual mean +0.017, std 0.379,
    MAD 0.625 at J/psi, i.e. MAD > std -- a bimodal, edge-piled distribution).
    An unclipped RMS is therefore dominated by a handful of events and is not a
    summary of the map's central behaviour, so the ratio is clipped to
    `exp(+-CLIP)` = a factor 20 in pT, and the clipped fraction is reported
    separately as its own diagnostic.
    """
    pt_pair = np.hypot(pair[..., 0], pair[..., 1])
    pt_truth = np.hypot(truth[..., 0], truth[..., 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.log(pt_pair / pt_truth)
    return np.clip(np.nan_to_num(value, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)


CLIP = 3.0
OUTLIER = 0.5


def bin_indices(abs_eta: np.ndarray, pt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.clip(np.searchsorted(ETA_EDGES, abs_eta, side="right") - 1, 0, len(ETA_EDGES) - 2)
    edges = np.array([b[0] for b in PT_BINS] + [PT_BINS[-1][1]])
    j = np.clip(np.searchsorted(edges, pt, side="right") - 1, 0, len(PT_BINS) - 1)
    return i, j


def decode_mean_map(model, truth: np.ndarray, *, draws: int, device, seed: int,
                    batch: int = 4096) -> np.ndarray:
    """Per-event conditional mean of the decoder's log(pT_reco/pT_truth), (N, 2)."""
    flat = truth.reshape(len(truth), 8).astype(np.float32)
    out = np.empty((len(truth), 2), dtype=np.float64)
    with torch.no_grad():
        for draw in range(draws):
            torch.manual_seed(seed + draw)
            for start in range(0, len(flat), batch):
                block_np = flat[start:start + batch]
                values = torch.as_tensor(np.ascontiguousarray(block_np), dtype=torch.float32,
                                         device=device)
                decoded = model.decode(values).detach().cpu().numpy().reshape(len(block_np), 2, 4)
                out[start:start + len(block_np)] += log_ratio(
                    decoded, truth[start:start + len(block_np)]
                )
    return out / draws


def encoder_mean_map(model, reco: np.ndarray, truth: np.ndarray, *, device,
                     batch: int = 4096) -> np.ndarray:
    """Encoder's deterministic response: log(pT_encoded / pT_truth), (N, 2).

    The encoder takes the detector four-vector and returns its latent estimate,
    so its per-event shift measured against the truth is the encoder's mean map.
    """
    flat_reco = reco.reshape(len(reco), 8).astype(np.float32)
    out = np.empty((len(reco), 2), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(flat_reco), batch):
            block_np = flat_reco[start:start + batch]
            values = torch.as_tensor(np.ascontiguousarray(block_np), dtype=torch.float32,
                                     device=device)
            encoded = model.encode(values).detach().cpu().numpy().reshape(len(block_np), 2, 4)
            out[start:start + len(block_np)] = log_ratio(
                encoded, truth[start:start + len(block_np)]
            )
    return out


def decoder_jacobian(model, truth: np.ndarray, *, device, epsilon: float = 0.02,
                     draws: int = 1, seed: int = 0) -> dict:
    """Local derivative of the decoder's mean map w.r.t. truth log pT.

    Central finite difference of the deterministic (zero-noise) decode:
    `d log pT_out / d log pT_in`, averaged over events and reported per muon and
    as the cross term. An invertible per-muon map needs the diagonal positive and
    well away from zero; the off-diagonal is the two-muon coupling.
    """
    flat = truth.reshape(len(truth), 8).astype(np.float64).copy()
    results = {}
    for index, sign in ((0, +1.0), (0, -1.0), (4, +1.0), (4, -1.0)):
        perturbed = flat.copy()
        pt = np.hypot(perturbed[:, index], perturbed[:, index + 1])
        log_pt = np.log(np.maximum(pt, 1e-6))
        scale = np.exp(sign * epsilon * log_pt)
        perturbed[:, index] *= scale
        perturbed[:, index + 1] *= scale
        energy = np.sqrt(
            perturbed[:, index] ** 2 + perturbed[:, index + 1] ** 2
            + perturbed[:, index + 2] ** 2 + 0.1056583755 ** 2
        )
        perturbed[:, index + 3] = energy
        with torch.no_grad():
            values = torch.as_tensor(np.ascontiguousarray(perturbed), dtype=torch.float32,
                                     device=device)
            decoded = model.decode(values).detach().cpu().numpy().reshape(len(perturbed), 2, 4)
        results[(index, sign)] = log_ratio(decoded, truth)
    diagonal_minus = results[(0, -1.0)][:, 0]
    diagonal_plus = results[(0, +1.0)][:, 0]
    diagonal_minus_plus = results[(4, -1.0)][:, 1]
    diagonal_plus_plus = results[(4, +1.0)][:, 1]
    return {
        "dlogpt_minus_dlogpt_minus": float(np.mean((diagonal_plus - diagonal_minus) / (2 * epsilon))),
        "dlogpt_plus_dlogpt_plus": float(np.mean((diagonal_plus_plus - diagonal_minus_plus) / (2 * epsilon))),
        "dlogpt_plus_dlogpt_minus": float(np.mean((results[(0, +1.0)][:, 1] - results[(0, -1.0)][:, 1]) / (2 * epsilon))),
        "dlogpt_minus_dlogpt_plus": float(np.mean((results[(4, +1.0)][:, 0] - results[(4, -1.0)][:, 0]) / (2 * epsilon))),
        "epsilon": float(epsilon),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=0)
    parser.add_argument("--draws", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--output-dir", type=Path,
                        default=REPO_ROOT / "outputs" / "cms_Joint" / "mean_map_parameterspace")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "eta_edges": ETA_EDGES,
        "pt_bins": [list(b) for b in PT_BINS],
        "provenance": {
            "training_pairs": "none - train_joint_epoch draws x and z independently "
                              "(joint_trainer.py:311-324); source-verified",
            "pairs_used_here": "P1a paired Delphes pilot, diagnostic/calibration instrument only",
        },
        "samples": {},
    }

    models = {}
    for name, path in CHECKPOINTS.items():
        if path.exists():
            model, checkpoint, _config = load_frozen_model(path, device)
            # The question here is about the DETERMINISTIC maps. With the stage
            # native multipliers (core 1.0 / tail 0.25) the measured per-muon
            # shift is the mean map plus the sampled channel, and for the
            # kernel-frozen arms the channel dominates by an order of magnitude
            # (measured: a zero-mean-map arm reads 94 sigma_ref at J/psi with the
            # channel on). Both directions are therefore measured at zero noise.
            model.set_noise_multipliers(0.0, 0.0)
            models[name] = model
            print(f"loaded {name}: {path.name} epoch {checkpoint.get('global_epoch')} "
                  f"(noise multipliers forced to 0/0 for the deterministic maps)")

    payload: dict = {}
    with h5py.File(args.package.expanduser().resolve(), "r") as data:
        for sample in SAMPLES:
            if sample not in data:
                continue
            group = data[sample]
            keep = np.flatnonzero(group["match_status"][:] == 0)
            if args.events:
                keep = keep[: args.events]
            truth = group["truth"][:][keep].astype(np.float64)
            reco = group["reco"][:][keep].astype(np.float64)
            split = group["split"][:][keep] if "split" in group else None
            target = log_ratio(reco, truth)
            pt, eta = kinematics(truth)
            abs_eta = np.abs(eta)
            i, j = bin_indices(abs_eta, pt)
            print(f"== {sample}: {len(truth)} accepted pairs")

            block: dict = {"n_pairs": int(len(truth)), "cells": {}}
            # --- measured grid (per muon)
            measured = np.full((len(ETA_EDGES) - 1, len(PT_BINS)), np.nan)
            occupancy = np.zeros_like(measured)
            for a in range(measured.shape[0]):
                for b in range(measured.shape[1]):
                    mask = (i == a) & (j == b)
                    occupancy[a, b] = int(mask.sum())
                    if mask.sum() >= 30:
                        measured[a, b] = float(np.mean(target[mask]))
            sigma_ref = float(np.std(target, ddof=1))
            block["sigma_ref_per_muon"] = sigma_ref
            block["measured_grid_sigma_ref"] = (measured / sigma_ref).tolist()
            block["occupancy"] = occupancy.tolist()

            # --- fitted structured family (train/test split, same as the capacity probe)
            structured = {}
            if split is not None:
                train = split == 0
                train_i, train_j = bin_indices(abs_eta[train], pt[train])
                fitted = np.full_like(measured, np.nan)
                for a in range(measured.shape[0]):
                    for b in range(measured.shape[1]):
                        mask = (train_i == a) & (train_j == b)
                        if mask.sum() >= 30:
                            fitted[a, b] = float(np.mean(target[train][mask]))
                structured["fitted_grid_sigma_ref"] = (fitted / sigma_ref).tolist()
                residual = measured - fitted
                structured["grid_fit_residual_sigma_ref"] = (residual / sigma_ref).tolist()
                block["structured"] = structured
                block["n_parameters"] = int(np.sum(np.isfinite(fitted)))

            # --- network mean map on the same grid
            block["networks"] = {}
            for name, model in models.items():
                mean_map = decode_mean_map(model, truth, draws=args.draws, device=device,
                                           seed=args.seed)
                grid = np.full((len(ETA_EDGES) - 1, len(PT_BINS)), np.nan)
                for a in range(grid.shape[0]):
                    for b in range(grid.shape[1]):
                        mask = (i == a) & (j == b)
                        if mask.sum() >= 30:
                            grid[a, b] = float(np.mean(mean_map[mask]))
                excess = np.full_like(grid, np.nan)
                if split is not None:
                    excess = grid - np.asarray(structured["fitted_grid_sigma_ref"]) * sigma_ref
                block["networks"][name] = {
                    "grid_sigma_ref": (grid / sigma_ref).tolist(),
                    "excess_over_structured_sigma_ref": (excess / sigma_ref).tolist(),
                    "rms_sigma_ref": float(np.sqrt(np.mean((mean_map) ** 2)) / sigma_ref),
                    "median_abs_sigma_ref": float(np.median(np.abs(mean_map)) / sigma_ref),
                    "rms_effective_sigma_ref": float(
                        np.sqrt(np.mean(np.clip(mean_map, -OUTLIER, OUTLIER) ** 2)) / sigma_ref
                    ),
                    "clipped_fraction": float(np.mean(np.abs(mean_map) > CLIP)),
                    "outlier_fraction": float(np.mean(np.abs(mean_map) > OUTLIER)),
                    "two_muon_corr": float(np.corrcoef(mean_map[:, 0], mean_map[:, 1])[0, 1]),
                    "per_muon_rms_minus": float(np.sqrt(np.mean(mean_map[:, 0] ** 2)) / sigma_ref),
                    "per_muon_rms_plus": float(np.sqrt(np.mean(mean_map[:, 1] ** 2)) / sigma_ref),
                    "mean_map": mean_map,
                }
                # --- encoder direction
                enc = encoder_mean_map(model, reco, truth, device=device)
                block["networks"][name]["encoder"] = {
                    "rms_sigma_ref": float(np.sqrt(np.mean(enc ** 2)) / sigma_ref),
                    "bias_sigma_ref": float(np.mean(enc) / sigma_ref),
                    "two_muon_corr": float(np.corrcoef(enc[:, 0], enc[:, 1])[0, 1]),
                }
                # --- invertibility of the decoder's mean map
                block["networks"][name]["decoder_jacobian"] = decoder_jacobian(
                    model, truth, device=device
                )
                print(f"   {name:8s} mean-map RMS {block['networks'][name]['rms_sigma_ref']:9.4f} "
                      f"median|.| {block['networks'][name]['median_abs_sigma_ref']:8.4f} "
                      f"outliers {100*block['networks'][name]['outlier_fraction']:5.1f}% "
                      f"| encoder RMS {block['networks'][name]['encoder']['rms_sigma_ref']:8.4f} "
                      f"| J_11 {block['networks'][name]['decoder_jacobian']['dlogpt_minus_dlogpt_minus']:+.4f} "
                      f"J_12 {block['networks'][name]['decoder_jacobian']['dlogpt_plus_dlogpt_minus']:+.4f}")

            report["samples"][sample] = block
            payload[sample] = {
                "measured": measured / sigma_ref,
                "fitted": (np.asarray(structured.get("fitted_grid_sigma_ref", np.full_like(measured, np.nan)))),
                "occupancy": occupancy,
                "networks": {k: np.asarray(v["grid_sigma_ref"]) for k, v in block["networks"].items()},
                "eta_edges": ETA_EDGES,
                "pt_bins": PT_BINS,
            }

    for sample, block in report["samples"].items():
        for name, entry in block["networks"].items():
            payload[sample]["raw_mean_map_" + name] = entry.pop("mean_map", None)
    (output_dir / "parameterspace.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        make_figures(payload, output_dir)
    except Exception as error:  # pragma: no cover
        print(f"[warn] figure generation failed: {error}")
    print(f"\nwrote {output_dir}")
    return 0


def make_figures(payload: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = [s for s in SAMPLES if s in payload]
    figure, axes = plt.subplots(1, len(samples), figsize=(5.2 * len(samples), 5.4), squeeze=False)
    axes = axes[0]
    for axis, sample in zip(axes, samples):
        block = payload[sample]
        measured = np.asarray(block["measured"], dtype=float)
        occupancy = np.asarray(block["occupancy"], dtype=float)
        eta_centres = [(block["eta_edges"][k] + block["eta_edges"][k + 1]) / 2
                       for k in range(len(block["eta_edges"]) - 1)]
        pt_centres = [np.sqrt(b[0] * max(b[1], 40.0)) if b[1] > 1e8 else np.sqrt(b[0] * b[1])
                      for b in block["pt_bins"]]
        mesh = axis.pcolormesh(
            np.arange(measured.shape[1] + 1), np.arange(measured.shape[0] + 1),
            measured * 1e3, cmap="RdBu_r", shading="flat",
            vmin=-2.5, vmax=2.5,
        )
        for a in range(measured.shape[0]):
            for b in range(measured.shape[1]):
                if np.isfinite(measured[a, b]):
                    axis.text(b + 0.5, a + 0.62, f"{measured[a, b]*1e3:+.2f}",
                              ha="center", va="center", fontsize=8, color="black")
                    axis.text(b + 0.5, a + 0.28, f"n={int(occupancy[a, b])}",
                              ha="center", va="center", fontsize=6, color="dimgrey")
        axis.set_xticks(np.arange(measured.shape[1]) + 0.5)
        axis.set_xticklabels([f"{b[0]:g}-{'' if b[1]>1e8 else format(b[1],'g')}"
                              + ("" if b[1] <= 1e8 else "inf") for b in block["pt_bins"]])
        axis.set_yticks(np.arange(measured.shape[0]) + 0.5)
        axis.set_yticklabels([f"{block['eta_edges'][k]:g}-{block['eta_edges'][k+1]:g}"
                              for k in range(len(block["eta_edges"]) - 1)])
        axis.set_xlabel(r"muon $p_T$ bin [GeV]")
        axis.set_ylabel(r"muon $|\eta|$ bin")
        axis.set_title(f"{LABELS.get(sample, sample)}: the parameter space\n"
                       r"measured $\langle\log p_T^{reco}/p_T^{truth}\rangle$"
                       r" ($\times 10^{3}\,\sigma_{\rm ref}$)", fontsize=9)
        figure.colorbar(mesh, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_dir / "fig_parameterspace.png", dpi=150)
    plt.close(figure)

    # network vs structured, per cell
    figure, axes = plt.subplots(1, len(samples), figsize=(5.2 * len(samples), 4.8), squeeze=False)
    axes = axes[0]
    for axis, sample in zip(axes, samples):
        block = payload[sample]
        fitted = np.asarray(block["fitted"], dtype=float) * 1e3
        for name, grid in block["networks"].items():
            grid = np.asarray(grid, dtype=float) * 1e3
            mask = np.isfinite(grid) & np.isfinite(fitted)
            axis.scatter(fitted[mask], grid[mask], s=64, label=name, alpha=0.85,
                         edgecolor="black", linewidth=0.5)
        limit = max(np.nanmax(np.abs(fitted)) if np.isfinite(fitted).any() else 1.0,
                    max(np.nanmax(np.abs(np.asarray(g, dtype=float) * 1e3))
                        for g in block["networks"].values()))
        limit = float(limit) * 1.15
        axis.plot([-limit, limit], [-limit, limit], color="grey", ls="--", lw=1,
                  label="network = structured")
        axis.axhline(0, color="grey", lw=0.6)
        axis.axvline(0, color="grey", lw=0.6)
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        axis.set_xlabel(r"structured fit [$\times 10^{3}\sigma_{\rm ref}$]")
        axis.set_ylabel(r"network mean map [$\times 10^{3}\sigma_{\rm ref}$]")
        axis.set_title(f"{LABELS.get(sample, sample)}: what the network learned\n"
                       "vs what the paired data supports", fontsize=9)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(output_dir / "fig_network_vs_structured.png", dpi=150)
    plt.close(figure)
    print("figures: fig_parameterspace.png, fig_network_vs_structured.png")


if __name__ == "__main__":
    raise SystemExit(main())
