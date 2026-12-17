#!/usr/bin/env python
"""Plot the declared pT resolution law and validate it against CMS data at cell level.

The declared response law (plan-A calibrated kernel, `Run_A_inDomainCalib`) is

    sigma_logpT(eta, pT) = scale * (offset(eta) + slope(eta) * max(0, pT - 20 GeV))

with a 0.25 Student-t tail, sigma_cap 0.25 and pt_max 200 GeV. It is a *declared* shape, fitted on
J/psi+Z within-z width targets; W1 must verify it against data (reviewers will attack an unchecked
resolution law).

Validation design (two independent reads):

PRIMARY - robust cell test, same estimator on both sides.
    Use the historical data-driven cell measurements already retained in
    `outputs/cms_Joint/resolution_kernel/kernel_spec_recommended.json` (provenance.cell_table):
    per (|eta|, pT) cell, the data resolution proxy sigma_res_physical, measured with robust widths
    ((q84-q16)/2, robust to tails and background outliers).
    For the same cells decode the prior z_test events with the plan-A kernel and measure the model
    resolution the same way:
        J/psi: model = sqrt( robust(decoded)^2 - robust(prior)^2 )  (prior intrinsic width tiny)
        Z:     model = sqrt( robust(decoded)^2 - robust(prior)^2 )  (same quadrature convention as
               the data side, whose natural width is cancelled the same way).
    ratio = model / data per cell; a flat ratio versus pT means the declared pT dependence is right.

SECONDARY - variance slice test, the project's canonical estimator slice by slice.
    required = sqrt(var(x_slice) - var(z_slice)); delivered = sqrt(mean per-event decode variance).
    Reported with bootstrap CIs, but labelled as outlier-sensitive: the slice variance is dominated
    by a few high-mass events (and for J/psi by continuum background), so it is not the primary test.

Run::

    conda run --no-capture-output -n cms python scripts_joint/kernel_pt_law_validation.py --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import structured_width_ladder as ladder  # noqa: E402

REGIONS = ("z", "jpsi")
PT_EDGES = {
    "z": (25.0, 32.0, 40.0, 50.0, 62.0, 78.0, 100.0),
    "jpsi": (3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 45.0, 70.0, 100.0),
}
DRAWS = 32
BOOTSTRAP = 200
MIN_X = {"z": 800, "jpsi": 500}
MIN_Z = {"z": 120, "jpsi": 200}


def muon_kinematics(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    pt = np.stack([
        np.hypot(values[:, 0], values[:, 1]),
        np.hypot(values[:, 4], values[:, 5]),
    ], axis=1)
    pz = values[:, [2, 6]]
    eta = np.arcsinh(pz / np.maximum(pt, 1e-12))
    return pt, np.abs(eta)


def pair_kinematics(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pt, eta = muon_kinematics(values)
    return pt.mean(axis=1), eta.mean(axis=1), ladder.mass8(values)


def robust_half_width(values: np.ndarray) -> float:
    q16, q84 = np.quantile(values, [0.16, 0.84])
    return float((q84 - q16) / 2.0)


def bootstrap_ratio(values: np.ndarray, rng: np.random.Generator, statistic, n_boot: int = 80):
    draws = np.empty(n_boot)
    for index in range(n_boot):
        sample = values[rng.integers(0, len(values), len(values))]
        draws[index] = statistic(sample)
    point = float(statistic(values))
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def bootstrap_required(x_mass: np.ndarray, z_mass: np.ndarray, rng: np.random.Generator) -> tuple:
    point = float(np.sqrt(max(np.var(x_mass) - np.var(z_mass), 0.0)))
    draws = np.empty(BOOTSTRAP)
    for index in range(BOOTSTRAP):
        xb = x_mass[rng.integers(0, len(x_mass), len(x_mass))]
        zb = z_mass[rng.integers(0, len(z_mass), len(z_mass))]
        draws[index] = float(np.sqrt(max(np.var(xb) - np.var(zb), 0.0)))
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def bootstrap_rms(per_event_var: np.ndarray, rng: np.random.Generator) -> tuple:
    n = len(per_event_var)
    draws = np.empty(BOOTSTRAP)
    for index in range(BOOTSTRAP):
        sample = per_event_var[rng.integers(0, n, n)]
        draws[index] = np.sqrt(np.mean(sample))
    return float(np.sqrt(np.mean(per_event_var))), float(np.quantile(draws, 0.025)), float(
        np.quantile(draws, 0.975))


def sigma_law(spec: dict, eta_bin_index: int, pt: np.ndarray) -> np.ndarray:
    offset = float(spec["linear_offset"][eta_bin_index])
    slope = float(spec["linear_slope"][eta_bin_index])
    knee = float(spec["knee_pt_gev"])
    cap = float(spec["sigma_cap"])
    return np.minimum(offset + slope * np.maximum(0.0, pt - knee), cap)


def weighted_linear_fit(points: np.ndarray, values: np.ndarray, errors: np.ndarray) -> dict:
    weights = 1.0 / np.square(np.maximum(errors, 1e-9))
    design = np.stack([np.ones_like(points), points], axis=1)
    covariance = np.linalg.inv(design.T @ (design * weights[:, None]))
    coefficients = covariance @ (design.T @ (values * weights))
    residual = values - design @ coefficients
    dof = max(len(points) - 2, 1)
    chi2 = float(np.sum(residual**2 * weights))
    return {
        "intercept": float(coefficients[0]),
        "slope_per_gev": float(coefficients[1]),
        "slope_error_per_gev": float(np.sqrt(covariance[1, 1])),
        "slope_significance": float(abs(coefficients[1]) / max(np.sqrt(covariance[1, 1]), 1e-12)),
        "chi2": chi2,
        "dof": int(dof),
        "chi2_per_dof": chi2 / dof,
        "n_points": int(len(points)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_A_inDomainCalib")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "kernel_pt_law_validation")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    device = torch.device(args.device)
    model, _checkpoint, config = ladder.load_frozen_model(str(run_dir / "best_model.pt"), device)
    model.eval()
    resolved = ladder.resolve_joint_config(config)
    spec = dict(resolved["model"]["decoder_noise_overrides"]["core_sigma_floor_spec"])
    eta_edges = [float(value) for value in spec["eta_bins"]]
    arrays, _cache_info, _region_configs, _pairs = ladder.load_joint_regions(
        resolved, num_samples=None, use_cache=True, log=lambda message: None
    )
    rng = np.random.default_rng(args.seed)

    # ---------------------- loads and pooled canonical ratios -------------------
    pooled = {}
    for region in REGIONS:
        x_pt, x_eta, x_mass = pair_kinematics(arrays[region]["x_test"])
        z_pt, z_eta, z_mass = pair_kinematics(arrays[region]["z_test"])
        required, required_lo, required_hi = bootstrap_required(x_mass, z_mass, rng)
        matrix, _sigma = ladder.decode_with_sigma(
            model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
            draws=DRAWS, batch_size=8192, device=device, seed=args.seed,
        )
        per_event_var = matrix.var(axis=1, ddof=1)
        delivered, delivered_lo, delivered_hi = bootstrap_rms(per_event_var, rng)
        pooled[region] = {
            "required_std_gev": required,
            "required_ci_gev": [required_lo, required_hi],
            "delivered_rms_gev": delivered,
            "delivered_ci_gev": [delivered_lo, delivered_hi],
            "canonical_ratio": delivered / required,
            "n_x": int(len(x_mass)),
            "n_z": int(len(z_mass)),
        }
        print(f"pooled {region}: required {required * 1e3:.3f} MeV, delivered {delivered * 1e3:.3f} "
              f"MeV, ratio {delivered / required:.4f}")

    # ------------- PRIMARY: robust cell test against historical measurements ----
    historical_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "resolution_kernel" / "kernel_spec_recommended.json"
    historical = json.loads(historical_path.read_text(encoding="utf-8")) if historical_path.exists() else {}
    raw_cells = historical.get("provenance", {}).get("cell_table", [])
    cell_rows = []
    for raw in raw_cells:
        region = str(raw.get("region"))
        if region not in REGIONS:
            continue
        eta_low, eta_high = float(raw["eta_range"][0]), float(raw["eta_range"][1])
        pt_low, pt_high = float(raw["pt_range"][0]), float(raw["pt_range"][1])
        sigma_data = float(raw.get("sigma_res_physical", float("nan")))
        if not np.isfinite(sigma_data) or sigma_data <= 0:
            continue
        z_pt, z_eta, z_mass = pair_kinematics(arrays[region]["z_test"])
        z_values = np.asarray(arrays[region]["z_test"], dtype=np.float64)
        mask = (z_eta >= eta_low) & (z_eta < eta_high) & (z_pt >= pt_low) & (z_pt < pt_high)
        n_z = int(mask.sum())
        if n_z < 50:
            continue
        matrix, _sigma = ladder.decode_with_sigma(
            model, z_values[mask], draws=DRAWS, batch_size=4096, device=device,
            seed=args.seed + int(eta_low * 10) + int(pt_low),
        )
        decoded = matrix.reshape(-1)
        sigma_decoded = robust_half_width(decoded)
        prior_robust = robust_half_width(z_mass[mask])
        sigma_model = float(np.sqrt(max(sigma_decoded**2 - prior_robust**2, 0.0)))
        ratio = sigma_model / sigma_data

        mask_indices = np.flatnonzero(mask)

        def model_statistic(indices: np.ndarray) -> float:
            decoded_local = robust_half_width(matrix[indices].reshape(-1))
            prior_local = robust_half_width(z_mass[mask_indices[indices]])
            return float(np.sqrt(max(decoded_local**2 - prior_local**2, 0.0)))

        model_point, model_lo, model_hi = bootstrap_ratio(
            np.arange(len(matrix)), rng, model_statistic, n_boot=80)
        ratio_error = float(abs(ratio) * (model_hi - model_lo) / (2.0 * max(model_point, 1e-9)))
        cell_rows.append({
            "region": region,
            "eta_low": eta_low,
            "eta_high": eta_high,
            "pt_low": pt_low,
            "pt_high": pt_high,
            "mean_pt": float(raw.get("mean_pt", np.mean(z_pt[mask]))),
            "n_cms": int(raw.get("n_cms", 0)),
            "n_prior": int(raw.get("n_prior", n_z)),
            "n_prior_used": n_z,
            "sigma_data_gev": sigma_data,
            "sigma_model_gev": model_point,
            "sigma_model_ci_gev": [model_lo, model_hi],
            "ratio": ratio,
            "ratio_error": ratio_error,
            "model_over_data_minus_one_pct": 100.0 * (ratio - 1.0),
        })
        print(f"  cell {region} eta[{eta_low:.1f},{eta_high:.1f}] pT[{pt_low:.0f},{pt_high:.0f}]: "
              f"data {sigma_data * 1e3:.1f} MeV, model {model_point * 1e3:.1f} MeV, "
              f"ratio {ratio:.3f}")

    cell_trends = {}
    for region in REGIONS:
        rows = [row for row in cell_rows if row["region"] == region]
        if len(rows) < 3:
            continue
        cell_trends[region] = {
            "all_cells": weighted_linear_fit(
                np.array([row["mean_pt"] for row in rows]),
                np.array([row["ratio"] for row in rows]),
                np.array([row["ratio_error"] for row in rows]),
            )
        }
        for eta_index in range(len(eta_edges) - 1):
            eta_rows = [row for row in rows
                        if abs(row["eta_low"] - eta_edges[eta_index]) < 1e-9]
            if len(eta_rows) >= 3:
                cell_trends[region][f"{eta_edges[eta_index]:.1f}-{eta_edges[eta_index + 1]:.1f}"] = (
                    weighted_linear_fit(
                        np.array([row["mean_pt"] for row in eta_rows]),
                        np.array([row["ratio"] for row in eta_rows]),
                        np.array([row["ratio_error"] for row in eta_rows]),
                    )
                )

    # -------------------- SECONDARY: variance slice test ------------------------
    slices = []
    for region in REGIONS:
        x_pt, x_eta, x_mass = pair_kinematics(arrays[region]["x_test"])
        z_pt, z_eta, z_mass = pair_kinematics(arrays[region]["z_test"])
        z_values = np.asarray(arrays[region]["z_test"], dtype=np.float64)
        for eta_index in range(len(eta_edges) - 1):
            eta_low, eta_high = eta_edges[eta_index], eta_edges[eta_index + 1]
            for pt_low, pt_high in zip(PT_EDGES[region][:-1], PT_EDGES[region][1:]):
                x_mask = (x_eta >= eta_low) & (x_eta < eta_high) & (x_pt >= pt_low) & (x_pt < pt_high)
                z_mask = (z_eta >= eta_low) & (z_eta < eta_high) & (z_pt >= pt_low) & (z_pt < pt_high)
                n_x, n_z = int(x_mask.sum()), int(z_mask.sum())
                if n_x < MIN_X[region] or n_z < MIN_Z[region]:
                    continue
                required, required_lo, required_hi = bootstrap_required(
                    x_mass[x_mask], z_mass[z_mask], rng)
                if required <= 0:
                    continue
                matrix, _sigma = ladder.decode_with_sigma(
                    model, z_values[z_mask], draws=DRAWS, batch_size=4096,
                    device=device, seed=args.seed + eta_index * 100 + int(pt_low),
                )
                per_event_var = matrix.var(axis=1, ddof=1)
                delivered, delivered_lo, delivered_hi = bootstrap_rms(per_event_var, rng)
                ratio = delivered / required
                slices.append({
                    "region": region,
                    "eta_low": eta_low,
                    "eta_high": eta_high,
                    "pt_low": pt_low,
                    "pt_high": pt_high,
                    "pt_center": float(np.mean(z_pt[z_mask])),
                    "n_x": n_x,
                    "n_z": n_z,
                    "required_std_gev": required,
                    "required_ci_gev": [required_lo, required_hi],
                    "delivered_rms_gev": delivered,
                    "delivered_ci_gev": [delivered_lo, delivered_hi],
                    "ratio": ratio,
                    "ratio_normalized_to_pooled": ratio / pooled[region]["canonical_ratio"],
                })
    slice_trends = {}
    for region in REGIONS:
        rows = [block for block in slices if block["region"] == region]
        if len(rows) >= 4:
            errors = np.array([abs(block["ratio"]) * np.hypot(
                (block["delivered_ci_gev"][1] - block["delivered_ci_gev"][0])
                / (2.0 * block["delivered_rms_gev"]),
                (block["required_ci_gev"][1] - block["required_ci_gev"][0])
                / (2.0 * block["required_std_gev"]),
            ) for block in rows])
            slice_trends[region] = weighted_linear_fit(
                np.array([block["pt_center"] for block in rows]),
                np.array([block["ratio_normalized_to_pooled"] for block in rows]),
                errors,
            )

    payload = {
        "run_dir": str(run_dir),
        "kernel_spec": {key: spec[key] for key in (
            "eta_bins", "knee_pt_gev", "tail_ratio", "sigma_cap", "pt_max_gev",
            "linear_offset", "linear_slope",
        )},
        "primary_test": {
            "estimator": "robust half-width (q84-q16)/2, same estimator on data (historical "
                         "resolution_kernel cell_table sigma_res_physical) and on the decoded prior "
                         "cells; Z uses the same quadrature subtraction of the prior width",
            "cells": cell_rows,
            "trends": cell_trends,
        },
        "secondary_test": {
            "estimator": "canonical variance slice test (outlier-sensitive; secondary only)",
            "pt_edges": PT_EDGES,
            "pooled": pooled,
            "slices": slices,
            "trends": slice_trends,
        },
        "labels": "artifact-measured (retained CMS cached splits, historical resolution_kernel "
                  "cell_table + plan-A declared kernel); no training",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "caveats": [
            "the primary test compares the model to the retained historical data measurement, not "
            "to a fresh data re-fit; estimator and binning are matched but the historical data "
            "cells were themselves used to fit earlier kernel candidates, so treat the trend (not "
            "the absolute normalisation) as the validation statement",
            "the first-order impact-parameter approximation of the historical data points and the "
            "robust quadrature subtraction are inherited symmetrically on both sides",
            "the secondary variance slice test is outlier-dominated (a few high-mass events per "
            "slice) and is not the primary evidence",
        ],
    }
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )

    # ------------------------------- figure ------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(eta_edges) - 1))
    pt_grid = np.linspace(3.0, 100.0, 500)
    for eta_index in range(len(eta_edges) - 1):
        axes[0].plot(pt_grid, sigma_law(spec, eta_index, pt_grid), color=colors[eta_index], lw=1.8,
                     label=f"|η| {eta_edges[eta_index]:.1f}-{eta_edges[eta_index + 1]:.1f}")
    axes[0].axvline(float(spec["knee_pt_gev"]), color="k", ls=":", lw=1.0)
    axes[0].axhline(float(spec["sigma_cap"]), color="k", ls="--", lw=0.8)
    axes[0].set_xlabel("muon $p_T$ [GeV]")
    axes[0].set_ylabel("$\\sigma_{\\log p_T}$ per flow step")
    axes[0].set_title("(a) declared law $\\sigma(\\eta,p_T)$ (plan-A kernel)", fontsize=10)
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=6.5, loc="upper left")

    for panel, region, label in ((1, "z", "(b) Z: model / data resolution per cell"),
                                 (2, "jpsi", "(c) J/ψ: model / data resolution per cell")):
        rows = [row for row in cell_rows if row["region"] == region]
        for eta_index in range(len(eta_edges) - 1):
            eta_rows = [row for row in rows if abs(row["eta_low"] - eta_edges[eta_index]) < 1e-9]
            if not eta_rows:
                continue
            axes[panel].errorbar(
                [row["mean_pt"] for row in eta_rows],
                [row["ratio"] for row in eta_rows],
                yerr=[row["ratio_error"] for row in eta_rows],
                marker="o", ms=4, lw=1.0, capsize=2, color=colors[eta_index],
                label=f"|η| {eta_edges[eta_index]:.1f}-{eta_edges[eta_index + 1]:.1f}",
            )
        axes[panel].axhline(1.0, color="k", lw=1.2)
        axes[panel].set_xlabel("mean muon $p_T$ of the cell [GeV]")
        axes[panel].set_ylabel("model / data resolution")
        axes[panel].set_title(label, fontsize=10)
        axes[panel].set_ylim(0.5, 2.2)
        axes[panel].grid(alpha=0.25)
        axes[panel].legend(fontsize=6.5, ncol=2)
        fit = cell_trends.get(region, {}).get("all_cells")
        if fit:
            axes[panel].text(
                0.02, 0.03,
                f"slope {fit['slope_per_gev'] * 100:+.2f} ± {fit['slope_error_per_gev'] * 100:.2f} "
                f"%/GeV ({fit['slope_significance']:.1f}σ), χ²/dof={fit['chi2_per_dof']:.1f}",
                transform=axes[panel].transAxes, fontsize=7, color="0.2",
            )
    figure.suptitle("CMS 2012 dimuon response: declared pT law and its data validation "
                    "(plan-A calibrated kernel)", fontsize=11)
    figure.tight_layout()
    figure_path = output_dir / "fig14_kernel_pt_law_validation.png"
    try:
        figure.savefig(figure_path, dpi=160)
    except OSError:
        figure.savefig(figure_path, dpi=140)
    figure.savefig(figure_path.with_suffix(".pdf"))
    plt.close(figure)
    print(f"wrote {figure_path}")

    # ------------------------------- RESULTS.md --------------------------------
    lines = [
        "# Declared pT resolution law and its data validation",
        "",
        f"*created {payload['created_utc']}; plan-A declared kernel (`{run_dir.name}`); 32 draws; "
        f"primary test uses the retained historical resolution_kernel cell measurements; nothing "
        f"trained.*",
        "",
        "## The assumption",
        "",
        "```",
        "sigma_logpT(eta, pT) = scale * (offset(eta) + slope(eta) * max(0, pT - 20 GeV))",
        "```",
        "",
        "Per flow step, with a 0.25 Student-t tail, `sigma_cap = 0.25`, `pt_max = 200 GeV`; the "
        "plan-A kernel tables are the shipped kneeStd tables x s\\* = 0.7406. Delivered noise "
        "combines the two flow steps in quadrature. It is a declared shape, fitted on J/psi+Z "
        "within-z width targets - not a learned quantity - so it needs this data check.",
        "",
        "![pT law and validation](fig14_kernel_pt_law_validation.png)",
        "",
        "## Primary test: model resolution / data resolution per cell",
        "",
        "Data side: `outputs/cms_Joint/resolution_kernel/kernel_spec_recommended.json` "
        "(provenance.cell_table), robust-width per-cell resolution, artifact-measured. Model side: "
        "the same robust-width estimator on the decoded prior cells with the plan-A kernel; Z uses "
        "the same quadrature subtraction of the prior width as the data side.",
        "",
        "| region | |eta| range | pT range [GeV] | mean pT | n CMS/prior | data sigma [MeV] | "
        "model sigma [MeV] | model/data |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(cell_rows, key=lambda item: (item["region"], item["mean_pt"])):
        lines.append(
            f"| {row['region']} | {row['eta_low']:.1f}-{row['eta_high']:.1f} | "
            f"{row['pt_low']:.0f}-{row['pt_high']:.0f} | {row['mean_pt']:.1f} | "
            f"{row['n_cms']}/{row['n_prior']} | {row['sigma_data_gev'] * 1e3:.1f} | "
            f"{row['sigma_model_gev'] * 1e3:.1f} | {row['ratio']:.3f} |"
        )
    lines += ["", "### pT trend of model/data per |eta| row", "",
              "| region | |eta| row | slope [%/GeV] | significance | chi2/dof | cells |",
              "|---|---|---|---|---|---|"]
    for region in REGIONS:
        for key, fit in cell_trends.get(region, {}).items():
            lines.append(
                f"| {region} | {key} | {fit['slope_per_gev'] * 100:+.2f} | "
                f"{fit['slope_significance']:.1f}σ | {fit['chi2_per_dof']:.2f} | {fit['n_points']} |"
            )
    lines += [
        "",
        "## Secondary test: canonical variance slices (outlier-dominated, for reference)",
        "",
        "| region | |eta| range | pT range [GeV] | n CMS/prior | required [MeV] | delivered [MeV] | "
        "ratio | normalised |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for block in slices:
        lines.append(
            f"| {block['region']} | {block['eta_low']:.1f}-{block['eta_high']:.1f} | "
            f"{block['pt_low']:.0f}-{block['pt_high']:.0f} | {block['n_x']}/{block['n_z']} | "
            f"{block['required_std_gev'] * 1e3:.2f} | {block['delivered_rms_gev'] * 1e3:.2f} | "
            f"{block['ratio']:.3f} | {block['ratio_normalized_to_pooled']:.3f} |"
        )
    lines += [
        "",
        "## How to read this",
        "",
        "The primary test asks whether the model's resolution *shape* follows the data across pT. A "
        "flat model/data ratio (slope consistent with zero, χ²/dof near 1) validates the declared "
        "pT dependence; a significant slope or high-pT upturn falsifies it (and, since the "
        "canonical width is a variance, that error would propagate into s\\* and the Upsilon "
        "prediction). The absolute normalisation carries an estimator/calibration offset that is "
        "not the test.",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
