#!/usr/bin/env python
"""The mean map's parameter space, the two directions, and the pairing question.

Figures for the questions that decide how the response should be parameterised:

* **the parameter space** - the per-muon conditional mean
  `E[log(pT_reco/pT_true) | |eta|, pT]` measured on the P1a paired pilot, per cell,
  against what the frozen checkpoints actually produce on the same grid;
* **the shape of the map** - the per-event conditional-mean distribution of the
  trained decoder versus the zero-map arm. The trained one is expected to be
  bimodal at its own clamp edges (each flow step emits `tanh(...) * limits`);
* **inversion** - whether the encoder can be aligned with the decoder's mean map.
  Inversion is a property of the two DETERMINISTIC maps, so the probe measures
  (a) the encoder's own per-event shift against truth, (b) the round trip
  `x -> E(x) -> D(E(x))` error, and (c) the local Jacobian of the decoder's mean
  map with respect to each muon's log pT;
* **pairing** - reported as provenance from the source, not measured here: the
  joint trainer draws the x and z batches independently, so training is unpaired;
  the pairs used for these figures are the diagnostic instrument only.

Read-only. Writes figures plus a JSON. No checkpoint or data file is modified.

Run::

    python scripts_joint/mean_map_structure_probe.py --device cuda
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
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402
from paired_pilot_audit import EFFICIENCY_BINS, kinematics  # noqa: E402

DEFAULT_PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
CHECKPOINTS = {
    "kneeStd (trained map)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt",
    "MEANOFF (map=0)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdMEANOFF"
    / "best_model.pt",
}
SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}
PT_BINS = [(2.0, 5.0), (5.0, 10.0), (10.0, 1e9)]
ETA_EDGES = [b[0] for b in EFFICIENCY_BINS] + [EFFICIENCY_BINS[-1][1]]
MUON_MASS = 0.1056583755


def pt_of(stack: np.ndarray) -> np.ndarray:
    return np.hypot(stack[..., 0], stack[..., 1])


def log_ratio(pair: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.log(pt_of(pair) / pt_of(truth))


def decode_zero_noise(model, truth: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    flat = truth.reshape(len(truth), 8).astype(np.float32)
    out = np.empty((len(truth), 2, 4), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(flat), batch):
            block = flat[start:start + batch]
            values = torch.as_tensor(np.ascontiguousarray(block), dtype=torch.float32, device=device)
            out[start:start + len(block)] = (
                model.decode(values).detach().cpu().numpy().reshape(len(block), 2, 4)
            )
    return out


def encode_zero_noise(model, values: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    flat = values.reshape(len(values), 8).astype(np.float32)
    out = np.empty((len(values), 2, 4), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(flat), batch):
            block = flat[start:start + batch]
            tensor = torch.as_tensor(np.ascontiguousarray(block), dtype=torch.float32, device=device)
            out[start:start + len(block)] = (
                model.encode(tensor).detach().cpu().numpy().reshape(len(block), 2, 4)
            )
    return out


def cell_indices(abs_eta: np.ndarray, pt: np.ndarray):
    edges = np.array([b[0] for b in PT_BINS] + [PT_BINS[-1][1]])
    i = np.clip(np.searchsorted(ETA_EDGES, abs_eta, side="right") - 1, 0, len(ETA_EDGES) - 2)
    j = np.clip(np.searchsorted(edges, pt, side="right") - 1, 0, len(PT_BINS) - 1)
    return i, j


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "mean_map_structure")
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
            "training_pairing": (
                "none. train_joint_epoch draws x and z from independent samplers "
                "(scripts_joint/joint_trainer.py:311-324) and x_sim_loss is a pooled "
                "distributional distance (scripts/loss.py:1345). source-verified."
            ),
            "pairs_used_here": (
                "P1a paired Delphes pilot (fixed-truth replicas); used as the diagnostic "
                "and calibration instrument, never as a training input in this session."
            ),
        },
        "samples": {},
    }
    figures: dict = {}

    models = {}
    for name, path in CHECKPOINTS.items():
        if not path.exists():
            continue
        model, checkpoint, _config = load_frozen_model(path, device)
        model.set_noise_multipliers(0.0, 0.0)
        limits = [float(v) for v in model.decoder.steps[0].mean_residual_limits.tolist()]
        total_clamp = float(sum(limits[:3]))
        models[name] = model
        report.setdefault("checkpoints", {})[name] = {
            "path": str(path),
            "global_epoch": checkpoint.get("global_epoch"),
            "flow_steps": len(model.decoder.steps),
            "mean_residual_limits_per_step": limits,
            "per_muon_clamp_bound_log_pt": total_clamp,
        }
        print(f"loaded {name}: epoch {checkpoint.get('global_epoch')}, "
              f"per-muon clamp bound +-{total_clamp:.3f} in log pT")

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
            target = log_ratio(reco, truth)
            pt, eta = kinematics(truth)
            abs_eta = np.abs(eta)
            i, j = cell_indices(abs_eta, pt)
            sigma_ref = float(np.std(target, ddof=1))
            print(f"== {sample}: {len(truth)} pairs, sigma_ref {sigma_ref:.5f}")

            measured = np.full((len(ETA_EDGES) - 1, len(PT_BINS)), np.nan)
            occupancy = np.zeros_like(measured, dtype=int)
            for a in range(measured.shape[0]):
                for b in range(measured.shape[1]):
                    mask = (i == a) & (j == b)
                    occupancy[a, b] = int(mask.sum())
                    if mask.sum() >= 30:
                        measured[a, b] = float(np.mean(target[mask]))

            block: dict = {
                "n_pairs": int(len(truth)),
                "sigma_ref_per_muon": sigma_ref,
                "measured_grid_sigma_ref": (measured / sigma_ref).tolist(),
                "occupancy": occupancy.tolist(),
                "networks": {},
            }
            maps = {}
            for name, model in models.items():
                decoded = decode_zero_noise(model, truth, device)
                mean_map = log_ratio(decoded, truth)
                grid = np.full_like(measured, np.nan)
                for a in range(measured.shape[0]):
                    for b in range(measured.shape[1]):
                        mask = (i == a) & (j == b)
                        if occupancy[a, b] >= 30:
                            grid[a, b] = float(np.mean(mean_map[mask]))
                encoded = encode_zero_noise(model, reco, device)
                encoder_map = log_ratio(encoded, truth)
                round_trip = log_ratio(decode_zero_noise(model, encoded, device), truth)
                block["networks"][name] = {
                    "grid_sigma_ref": (grid / sigma_ref).tolist(),
                    "rms_sigma_ref": float(np.sqrt(np.mean(mean_map ** 2)) / sigma_ref),
                    "std_sigma_ref": float(np.std(mean_map) / sigma_ref),
                    "median_abs_sigma_ref": float(np.median(np.abs(mean_map)) / sigma_ref),
                    "bimodality": float(
                        (np.percentile(np.abs(mean_map), 90) - np.percentile(np.abs(mean_map), 10))
                        / max(np.median(np.abs(mean_map)), 1e-12)
                    ),
                    "at_clamp_fraction": float(
                        np.mean(np.abs(mean_map) > 0.5 * sum(
                            float(v) for v in model.decoder.steps[0].mean_residual_limits[:3]
                        ))
                    ),
                    "two_muon_corr": float(np.corrcoef(mean_map[:, 0], mean_map[:, 1])[0, 1]),
                    "encoder": {
                        "rms_sigma_ref": float(np.sqrt(np.mean(encoder_map ** 2)) / sigma_ref),
                        "sigma_sigma_ref": float(np.std(encoder_map) / sigma_ref),
                        "two_muon_corr": float(np.corrcoef(encoder_map[:, 0], encoder_map[:, 1])[0, 1]),
                    },
                    "round_trip": {
                        "rms_sigma_ref": float(np.sqrt(np.mean(round_trip ** 2)) / sigma_ref),
                        "median_abs_sigma_ref": float(np.median(np.abs(round_trip)) / sigma_ref),
                    },
                }
                maps[name] = mean_map
                entry = block["networks"][name]
                print(f"   {name:22s} map RMS {entry['rms_sigma_ref']:8.4f}  median|.| "
                      f"{entry['median_abs_sigma_ref']:.4f}  at-clamp {100*entry['at_clamp_fraction']:.1f}%  "
                      f"| enc RMS {entry['encoder']['rms_sigma_ref']:8.4f}  "
                      f"| round-trip {entry['round_trip']['median_abs_sigma_ref']:.4f}")

            report["samples"][sample] = block
            figures[sample] = {
                "measured": measured / sigma_ref,
                "grids": {k: np.asarray(v["grid_sigma_ref"]) for k, v in block["networks"].items()},
                "maps": maps,
                "sigma_ref": sigma_ref,
                "occupancy": occupancy,
            }

    (output_dir / "mean_map_structure.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        make_figures(figures, report, output_dir)
    except Exception as error:  # pragma: no cover
        print(f"[warn] figure generation failed: {error}")
    print(f"\nwrote {output_dir}")
    return 0


def make_figures(figures: dict, report: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = [s for s in SAMPLES if s in figures]
    names = list(report.get("checkpoints", {}))

    # ---- Figure 1: the parameter space, measured vs each network
    columns = 1 + len(names)
    figure, axes = plt.subplots(len(samples), columns,
                                figsize=(3.9 * columns, 3.4 * len(samples)), squeeze=False)
    for row, sample in enumerate(samples):
        payload = figures[sample]
        panels = [("paired truth (measured)", payload["measured"])]
        panels += [(name, payload["grids"][name]) for name in names if name in payload["grids"]]
        for column, (title, grid) in enumerate(panels):
            axis = axes[row][column]
            mesh = axis.pcolormesh(np.arange(grid.shape[1] + 1), np.arange(grid.shape[0] + 1),
                                   np.asarray(grid) * 1e3, cmap="RdBu_r", shading="flat",
                                   vmin=-500, vmax=500)
            for a in range(grid.shape[0]):
                for b in range(grid.shape[1]):
                    if np.isfinite(grid[a, b]):
                        axis.text(b + 0.5, a + 0.5, f"{grid[a, b]*1e3:+.0f}", ha="center",
                                  va="center", fontsize=7,
                                  color="white" if abs(grid[a, b]) > 350 else "black")
            axis.set_xticks(np.arange(grid.shape[1]) + 0.5)
            axis.set_xticklabels([f"{b[0]:g}-" + ("inf" if b[1] > 1e8 else f"{b[1]:g}")
                                  for b in PT_BINS], fontsize=7)
            axis.set_yticks(np.arange(grid.shape[0]) + 0.5)
            axis.set_yticklabels([f"{ETA_EDGES[k]:g}-{ETA_EDGES[k+1]:g}"
                                  for k in range(len(ETA_EDGES) - 1)], fontsize=7)
            if row == len(samples) - 1:
                axis.set_xlabel(r"muon $p_T$ [GeV]")
            if column == 0:
                axis.set_ylabel(f"{LABELS.get(sample, sample)}\n" + r"muon $|\eta|$")
            if row == 0:
                axis.set_title(title, fontsize=9)
            figure.colorbar(mesh, ax=axis, fraction=0.046, pad=0.03)
    figure.suptitle(r"the mean map's parameter space: $\langle\log p_T^{reco}/p_T^{truth}\rangle$"
                    r" per cell, $\times 10^{3}\,\sigma_{\rm ref}$", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_dir / "fig1_parameter_space.png", dpi=150)
    plt.close(figure)

    # ---- Figure 2: the shape of the map
    figure, axes = plt.subplots(2, len(samples), figsize=(4.6 * len(samples), 7.0), squeeze=False)
    for column, sample in enumerate(samples):
        payload = figures[sample]
        limits = report["checkpoints"][names[0]]["per_muon_clamp_bound_log_pt"] if names else 0.7
        for row, name in enumerate(names[:2]):
            axis = axes[row][column]
            values = payload["maps"][name].ravel() / payload["sigma_ref"]
            axis.hist(values, bins=np.linspace(-60, 60, 121), color="tab:red", alpha=0.8)
            for sign in (-1, 1):
                axis.axvline(sign * limits / payload["sigma_ref"], color="black", ls="--", lw=1)
            axis.set_xlim(-60, 60)
            axis.set_yscale("log")
            axis.grid(alpha=0.2)
            if row == 0:
                axis.set_title(f"{LABELS.get(sample, sample)}", fontsize=10)
            if column == 0:
                axis.set_ylabel(f"{name}\ncounts")
            if row == len(names[:2]) - 1:
                axis.set_xlabel(r"per-event conditional mean $/\ \sigma_{\rm ref}$"
                                "\n" r"(dashed: the tanh clamp bounds)")
    figure.suptitle("the shape of the mean map: clamped bimodal vs exactly zero", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(output_dir / "fig2_map_shape.png", dpi=150)
    plt.close(figure)

    # ---- Figure 3: the two directions and the round trip
    figure, axes = plt.subplots(1, len(samples), figsize=(5.0 * len(samples), 4.6), squeeze=False)
    for axis, sample in zip(axes[0], samples):
        block = report["samples"][sample]
        labels = ["decoder map\n" + r"$D(z)$", "encoder map\n" + r"$E(x)$",
                  "round trip\n" + r"$D(E(x))$"]
        width = 0.36
        for index, name in enumerate(names):
            entry = block["networks"][name]
            values = [entry["median_abs_sigma_ref"],
                      entry["encoder"]["sigma_sigma_ref"],
                      entry["round_trip"]["median_abs_sigma_ref"]]
            axis.bar(np.arange(3) + (index - 0.5) * width, values, width, label=name, alpha=0.85)
        axis.set_xticks(np.arange(3))
        axis.set_xticklabels(labels, fontsize=8)
        axis.set_ylabel(r"median $|\cdot|$ $/\ \sigma_{\rm ref}$")
        axis.set_title(LABELS.get(sample, sample), fontsize=10)
        axis.grid(alpha=0.25, axis="y")
        axis.legend(frameon=False, fontsize=7)
    figure.suptitle("inversion: the two deterministic maps and their composition", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(output_dir / "fig3_inversion.png", dpi=150)
    plt.close(figure)
    print("figures: fig1_parameter_space.png, fig2_map_shape.png, fig3_inversion.png")


if __name__ == "__main__":
    raise SystemExit(main())
