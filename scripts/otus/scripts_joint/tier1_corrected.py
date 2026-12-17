#!/usr/bin/env python
"""Tier-1 balance, round 2: prior-tail and continuum-background corrections.

Round 1 found that no single 1-D law satisfies the J/psi window-matched cells, the Z cells and
the Upsilon 1S width simultaneously. Two data-side reference errors are quantified and corrected
here before the law is refitted:

D2 - prior-tail contamination. The J/psi prior z mass distribution has a delta-like core
(robust width ~0.7 MeV) plus ~1 % unphysical outlier events at +-40-60 MeV (std 14.8 MeV). The
canonical required_std = sqrt(var_x - var_z) subtracts that outlier variance, biasing the target
low (23.8 vs ~28 MeV before the correction). The correction filters the prior core
(|m - m_J/psi| < 10 MeV) and recomputes required_std and the prior widths.

D3 - J/psi continuum background inside the mass window. A per-cell Gaussian+linear fit to the
windowed data mass distribution gives the background fraction f_bg and a moment-corrected signal
robust width target. (The fit is done in the same robust-width convention.)

Then: refit the window-matched law (global slope family, per-|eta| offsets, free knee) to the
corrected J/psi cells, validate the J/psi residuals, and check the *independent* Upsilon 1S
prediction. Z is reported with its prior-width band (D2/D4): required_std(Z) changes by about
-32/+22 % for a +-10 % prior natural-width error, so the Z cells cannot validate the law shape by
themselves.

Run::

    conda run --no-capture-output -n cms python scripts_joint/tier1_corrected.py --device cpu
"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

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
import tier1_law_fit as T1  # noqa: E402

DEVICE = torch.device("cpu")
SEED = 20261019
JPSI_MASS = 3.0969
Z_MASS = 91.1876
PRIOR_CORE_HALF = 0.010  # J/psi prior core filter, GeV
BG_BINS = 24


def gaussian_plus_linear_fit(masses: np.ndarray, center: float) -> dict:
    """Fit (Gaussian peak + linear background) to the windowed mass histogram, in counts/bin."""
    low, high = float(masses.min()), float(masses.max())
    counts, edges = np.histogram(masses, bins=BG_BINS, range=(low, high))
    centres = 0.5 * (edges[1:] + edges[:-1])
    bin_width = float(edges[1] - edges[0])

    def shape(params: np.ndarray, c: np.ndarray) -> np.ndarray:
        amp, mu, sigma, b0, b1 = params
        peak = amp * np.exp(-0.5 * ((c - mu) / sigma) ** 2)
        background = b0 + b1 * (c - mu)
        return peak + background

    initial = [counts.max(), center, 0.025, np.median(counts[:2]), 0.0]
    bounds = ([0.0, center - 0.02, 0.004, 0.0, -1e5],
              [1e7, center + 0.02, 0.08, 1e6, 1e5])
    solution = least_squares(
        lambda p: (shape(p, centres) - counts) / np.sqrt(np.maximum(counts, 1.0)),
        initial, bounds=bounds, max_nfev=400,
    )
    amp, mu, sigma, b0, b1 = solution.x
    peak_integral = amp * sigma * np.sqrt(2.0 * np.pi) / bin_width
    background_integral = float(np.sum(b0 + b1 * (centres - mu)))
    total = peak_integral + background_integral
    return {
        "f_bg": float(background_integral / max(total, 1e-9)),
        "mu": float(mu),
        "sigma_gev": float(sigma),
        "background_width_gev": float((high - low) / np.sqrt(12.0)),
        "n": int(len(masses)),
    }


def main() -> int:
    run_dir = (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_A_inDomainCalib").resolve()
    model, _checkpoint, config = ladder.load_frozen_model(str(run_dir / "best_model.pt"), DEVICE)
    model.eval()
    resolved = ladder.resolve_joint_config(config)
    arrays, _cache_info, _region_configs, _pairs = ladder.load_joint_regions(
        resolved, num_samples=None, use_cache=True, log=lambda message: None
    )
    spec0 = deepcopy(model.decoder.steps[0].sigma_floor_spec)
    base = {
        "eta_bins": [float(value) for value in spec0["eta_bins"]],
        "offset": [float(value) for value in spec0["linear_offset"]],
        "slope": [float(value) for value in spec0["linear_slope"]],
        "knee": float(spec0["knee_pt_gev"]),
        "sigma_cap": float(spec0["sigma_cap"]),
        "pt_max": float(spec0["pt_max_gev"]),
        "tail_ratio": float(spec0["tail_ratio"]),
        "saturate": False,
    }
    cells = T1.load_cells()
    x_masses = {region: ladder.mass8(np.asarray(arrays[region]["x_test"], dtype=np.float64))
                for region in ("jpsi", "z")}
    x_kinematics = {}
    for region in ("jpsi", "z"):
        pt_m, eta_m = T1.muon_kinematics(np.asarray(arrays[region]["x_test"], dtype=np.float64))
        x_kinematics[region] = (pt_m.mean(axis=1), eta_m.mean(axis=1))
    for cell in cells:
        region = cell["region"]
        z_values = np.asarray(arrays[region]["z_test"], dtype=np.float64)
        pt_m, eta_m = T1.muon_kinematics(z_values)
        pair_pt, pair_eta = pt_m.mean(axis=1), eta_m.mean(axis=1)
        mask = (
            (pair_eta >= cell["eta_low"]) & (pair_eta < cell["eta_high"])
            & (pair_pt >= cell["pt_low"]) & (pair_pt < cell["pt_high"])
        )
        cell["mask"] = mask
        x_pt, x_eta = x_kinematics[region]
        cell["mask_x"] = (
            (x_eta >= cell["eta_low"]) & (x_eta < cell["eta_high"])
            & (x_pt >= cell["pt_low"]) & (x_pt < cell["pt_high"])
        )
        cell["x_mass"] = x_masses[region]
        cell["eta_mu"] = eta_m[mask]
        cell["pt_mu"] = pt_m[mask]
        cell["z_mass"] = ladder.mass8(z_values[mask])
        cell["prior_robust"] = T1.robust_half_width(cell["z_mass"]) if len(cell["z_mass"]) > 1 else 0.0
        cell["target_corrected"] = float(cell["target_gev"])

    # ---------------------------------------------------------------- D2 prior tails
    prior_z = ladder.mass8(np.asarray(arrays["jpsi"]["z_test"], dtype=np.float64))
    core = np.abs(prior_z - JPSI_MASS) < PRIOR_CORE_HALF
    var_prior_all = float(np.var(prior_z))
    var_prior_core = float(np.var(prior_z[core]))
    x_jpsi = ladder.mass8(np.asarray(arrays["jpsi"]["x_test"], dtype=np.float64))
    var_data = float(np.var(x_jpsi))
    required_all = float(np.sqrt(max(var_data - var_prior_all, 0.0)))
    required_core = float(np.sqrt(max(var_data - var_prior_core, 0.0)))
    prior_block = {
        "n": int(len(prior_z)),
        "n_core": int(core.sum()),
        "core_fraction": float(core.mean()),
        "prior_std_all_gev": float(np.sqrt(var_prior_all)),
        "prior_std_core_gev": float(np.sqrt(var_prior_core)),
        "prior_robust_all_gev": T1.robust_half_width(prior_z),
        "prior_robust_core_gev": T1.robust_half_width(prior_z[core]),
        "required_std_all_gev": required_all,
        "required_std_core_gev": required_core,
        "required_relative_shift": float(required_core / required_all - 1.0),
        "outlier_fraction_beyond_20mev": float(np.mean(np.abs(prior_z - JPSI_MASS) > 0.02)),
    }
    print(f"D2 prior tails: core fraction {core.mean():.4f}, prior std {np.sqrt(var_prior_all)*1e3:.1f} -> "
          f"{np.sqrt(var_prior_core)*1e3:.2f} MeV; required {required_all*1e3:.2f} -> "
          f"{required_core*1e3:.2f} MeV (+{100*(required_core/required_all-1):.1f}%)")

    # ---------------------------------------------------------------- D3 background per cell
    background_rows = []
    for cell in cells:
        if cell["region"] != "jpsi":
            continue
        values = cell["x_mass"][cell["mask_x"]]
        low, high = T1.WINDOW["jpsi"]
        values = values[(values >= low) & (values <= high)]
        if len(values) < 500:
            continue
        fit = gaussian_plus_linear_fit(values, JPSI_MASS)
        # moment correction of the robust-width target for the flat-background admixture
        f = fit["f_bg"]
        mu_b = 0.5 * (low + high)
        sigma_b = fit["background_width_gev"]
        sigma_obs = float(cell["target_gev"])
        delta_mu = fit["mu"] - mu_b
        corrected_variance = (
            sigma_obs**2 - f * sigma_b**2 - f * (1.0 - f) * delta_mu**2
        ) / max(1.0 - f, 1e-6)
        corrected = float(np.sqrt(max(corrected_variance, 1e-8)))
        cell["target_corrected"] = corrected
        background_rows.append({
            "eta_low": cell["eta_low"], "eta_high": cell["eta_high"],
            "pt_low": cell["pt_low"], "pt_high": cell["pt_high"],
            "f_bg": fit["f_bg"], "peak_sigma_gev": fit["sigma_gev"],
            "target_raw_gev": float(cell["target_gev"]), "target_corrected_gev": corrected,
            "correction": float(corrected / cell["target_gev"] - 1.0),
        })
    corrections = np.array([row["correction"] for row in background_rows])
    f_bgs = np.array([row["f_bg"] for row in background_rows])
    print(f"D3 J/psi background: mean f_bg {f_bgs.mean():.3f} (range {f_bgs.min():.2f}-{f_bgs.max():.2f}); "
          f"target correction mean {100*corrections.mean():+.1f}%")

    # ---------------------------------------------------------------- fit to corrected J/psi cells
    def current_widths(params: dict, draws: int = 16):
        T1.patch_model(model, params)
        matrices = {}
        for region in ("jpsi", "z"):
            matrices[region], _ = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=draws, batch_size=8192, device=DEVICE, seed=SEED,
            )
        raw, windowed = [], []
        for cell in cells:
            matrix = matrices[cell["region"]]
            decoded = matrix[cell["mask"]].reshape(-1)
            raw_width = T1.robust_half_width(decoded) if len(decoded) > 2 else 0.0
            low, high = T1.WINDOW[cell["region"]]
            inside = decoded[(decoded >= low) & (decoded <= high)]
            windowed_width = T1.robust_half_width(inside) if len(inside) > 50 else raw_width
            raw.append(float(np.sqrt(max(raw_width**2 - cell["prior_robust"]**2, 0.0))))
            windowed.append(float(np.sqrt(max(windowed_width**2 - cell["prior_robust"]**2, 0.0))))
        return raw, windowed, matrices

    _raw0, _windowed0, _ = current_widths(base)
    coefficients = [width / max(np.sqrt(cell_x), 1e-12)
                    for width, cell_x in zip(_raw0, [T1.cell_x(base, cell) for cell in cells])]
    fit_cells = [cell for cell in cells if cell["region"] == "jpsi"]
    fit_coeffs = [coefficient for coefficient, cell in zip(coefficients, cells)
                  if cell["region"] == "jpsi"]

    # corrected targets: surrogate prediction is window-matched via the truncation factor
    for cell in fit_cells:
        cell["target_fit"] = cell["target_corrected"]

    def fit_corrected() -> dict:
        # reuse the T1 machinery but with the corrected target
        def residuals(theta: np.ndarray) -> np.ndarray:
            params = T1.theta_to_params(theta, "global_slope", base)
            values = []
            for cell, coefficient in zip(fit_cells, fit_coeffs):
                predicted = T1.predict_windowed(coefficient, cell, params)
                values.append(np.log(max(predicted, 1e-12) / cell["target_fit"]))
            return np.asarray(values) / T1.FIT_REL_ERR

        solution = least_squares(residuals, T1.initial_theta("global_slope", base),
                                 bounds=T1.theta_bounds("global_slope"), max_nfev=800)
        return T1.theta_to_params(solution.x, "global_slope", base)

    fitted = fit_corrected()
    print(f"corrected-law fit: offsets {np.round(fitted['offset'], 4).tolist()}, "
          f"slope {fitted['slope'][0]:.5f}/GeV, knee {fitted['knee']:.2f} GeV")

    # full-decode validation (window-matched) on the corrected targets
    def validate(params: dict) -> dict:
        T1.patch_model(model, params)
        rows = []
        for region in ("jpsi", "z"):
            matrix, _ = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=32, batch_size=8192, device=DEVICE, seed=SEED,
            )
            low, high = T1.WINDOW[region]
            for cell in cells:
                if cell["region"] != region:
                    continue
                decoded = matrix[cell["mask"]].reshape(-1)
                inside = decoded[(decoded >= low) & (decoded <= high)]
                robust = T1.robust_half_width(inside) if len(inside) > 50 else 0.0
                conditional = float(np.sqrt(max(robust**2 - cell["prior_robust"]**2, 0.0)))
                target = cell.get("target_fit", cell["target_gev"])
                rows.append({
                    "region": region, "mean_pt": float(cell["mean_pt"]),
                    "target_gev": float(target), "model_gev": conditional,
                    "ratio": conditional / target,
                })
        return rows

    rows_corrected = validate(fitted)
    rows_old = validate(base)

    def summarise(rows: list[dict], region: str) -> dict:
        values = [row for row in rows if row["region"] == region]
        ratios = np.array([row["ratio"] for row in values])
        points = np.array([row["mean_pt"] for row in values])
        weights = np.full(len(values), 1.0 / T1.FIT_REL_ERR**2)
        design = np.stack([np.ones_like(points), points], axis=1)
        covariance = np.linalg.inv(design.T @ (design * weights[:, None]))
        coefficients_slope = covariance @ (design.T @ ((ratios - 1.0) * weights))
        slope_sig = abs(coefficients_slope[1]) / max(np.sqrt(covariance[1, 1]), 1e-12)
        return {
            "n": int(len(values)), "mean_ratio": float(ratios.mean()),
            "rms_ratio": float(np.sqrt(np.mean(np.square(ratios - 1.0)))),
            "trend_slope_per_gev": float(coefficients_slope[1]),
            "trend_significance": float(slope_sig),
        }

    stats = {
        "old_jpsi": summarise(rows_old, "jpsi"),
        "corrected_jpsi": summarise(rows_corrected, "jpsi"),
        "corrected_z": summarise(rows_corrected, "z"),
    }
    for name, block in stats.items():
        print(f"  {name}: mean {block['mean_ratio']:.3f}, rms {block['rms_ratio']:.3f}, "
              f"trend {block['trend_slope_per_gev']*100:+.2f} %/GeV "
              f"({block['trend_significance']:.1f} sigma)")

    # ---------------------------------------------------------------- Upsilon independent check
    T1.patch_model(model, fitted)
    upsilon = ladder.upsilon_1s_readout(model, ladder.UPSILON_PRIOR_DEFAULT, DEVICE,
                                        events=60000, seed=SEED)
    print(f"  Upsilon 1S prediction at the J/psi-fitted law: {upsilon['sigma_over_cms']:.4f} x CMS")

    # ---------------------------------------------------------------- plan-A amplitude (J/psi anchored)
    required_blocks = {}
    for split in ("val", "test"):
        x_mass = ladder.mass8(np.asarray(arrays["jpsi"]["x_" + split], dtype=np.float64))
        z_mass = ladder.mass8(np.asarray(arrays["jpsi"]["z_" + split], dtype=np.float64))
        z_core = np.abs(z_mass - JPSI_MASS) < PRIOR_CORE_HALF
        required_blocks[split] = {
            "jpsi_all": float(np.sqrt(max(np.var(x_mass) - np.var(z_mass), 0.0))),
            "jpsi_core": float(np.sqrt(max(np.var(x_mass) - np.var(z_mass[z_core]), 0.0))),
        }
        x_mass_z = ladder.mass8(np.asarray(arrays["z"]["x_" + split], dtype=np.float64))
        z_mass_z = ladder.mass8(np.asarray(arrays["z"]["z_" + split], dtype=np.float64))
        required_blocks[split]["z"] = float(
            np.sqrt(max(np.var(x_mass_z) - np.var(z_mass_z), 0.0)))
    # Z prior-width band: required = sqrt(var_x - scale^2 var_z)
    x_z = ladder.mass8(np.asarray(arrays["z"]["x_test"], dtype=np.float64))
    z_z = ladder.mass8(np.asarray(arrays["z"]["z_test"], dtype=np.float64))
    var_xz, var_zz = float(np.var(x_z)), float(np.var(z_z))
    z_band = {
        f"prior_scale_{scale:.2f}": float(np.sqrt(max(var_xz - scale**2 * var_zz, 0.0)))
        for scale in (0.9, 1.0, 1.1)
    }
    print(f"  Z prior-width band: " + ", ".join(f"{key} {value*1e3:.0f} MeV"
                                               for key, value in z_band.items()))

    T1.patch_model(model, fitted)
    delivery = {}
    for split in ("val", "test"):
        delivery[split] = {}
        for region in ("jpsi", "z"):
            matrix, _ = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_" + split], dtype=np.float64),
                draws=32, batch_size=8192, device=DEVICE, seed=SEED,
            )
            low, high = T1.WINDOW[region]
            windowed_var = [float(np.var(row[(row >= low) & (row <= high)], ddof=1))
                            for row in matrix
                            if int(np.sum((row >= low) & (row <= high))) >= 4]
            delivery[split][region] = float(np.sqrt(np.mean(windowed_var)))
    scale_jpsi = required_blocks["val"]["jpsi_core"] / delivery["val"]["jpsi"]
    scaled_fitted = deepcopy(fitted)
    scaled_fitted["offset"] = [value * scale_jpsi for value in scaled_fitted["offset"]]
    scaled_fitted["slope"] = [value * scale_jpsi for value in scaled_fitted["slope"]]
    T1.patch_model(model, scaled_fitted)
    assess = {}
    for region in ("jpsi", "z"):
        matrix, _ = ladder.decode_with_sigma(
            model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
            draws=32, batch_size=8192, device=DEVICE, seed=SEED,
        )
        low, high = T1.WINDOW[region]
        windowed_var = [float(np.var(row[(row >= low) & (row <= high)], ddof=1))
                        for row in matrix
                        if int(np.sum((row >= low) & (row <= high))) >= 4]
        delivered = float(np.sqrt(np.mean(windowed_var)))
        required = (required_blocks["test"]["jpsi_core"] if region == "jpsi"
                    else required_blocks["test"]["z"])
        assess[region] = {"delivered_gev": delivered, "required_gev": required,
                          "ratio": delivered / required}
    upsilon_jpsi_anchored = ladder.upsilon_1s_readout(
        model, ladder.UPSILON_PRIOR_DEFAULT, DEVICE, events=60000, seed=SEED)
    print(f"  J/psi-anchored amplitude {scale_jpsi:.4f}: split-2 ratios J/psi "
          f"{assess['jpsi']['ratio']:.4f}, Z {assess['z']['ratio']:.4f}; "
          f"Upsilon {upsilon_jpsi_anchored['sigma_over_cms']:.4f}")

    payload = {
        "run_dir": str(run_dir),
        "prior_tail_correction_D2": prior_block,
        "background_correction_D3": {
            "cells": background_rows,
            "mean_f_bg": float(f_bgs.mean()),
            "mean_target_correction": float(corrections.mean()),
        },
        "corrected_law": fitted,
        "cell_validation": {"stats": stats},
        "upsilon_independent_check": upsilon,
        "z_prior_width_band_D2D4": z_band,
        "required_blocks": required_blocks,
        "amplitude": {
            "jpsi_anchored_scale": float(scale_jpsi),
            "split2_ratio": assess,
            "upsilon_at_jpsi_anchor": upsilon_jpsi_anchored,
        },
        "labels": "artifact-measured on retained CMS cached splits; no training",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "caveats": [
            "the J/psi cell targets carry a moment-level background correction; the response shape "
            "is not deconvolved, so the linearised mixture correction is approximate",
            "the Z cells are reported with their prior-width band and are not used as fitting "
            "targets; they cannot validate the law shape by themselves",
            "Upsilon 1S enters only as an independent check in this script; it is not fitted",
        ],
    }
    output_dir = (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "tier1_corrected").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for row in rows_old:
        if row["region"] == "jpsi":
            axes[0].plot(row["mean_pt"], row["ratio"], marker="o", ms=3, ls="none",
                         mfc="none", mec="0.6", mew=0.8)
    for row in rows_corrected:
        colour = "#1f77b4" if row["region"] == "jpsi" else "#d62728"
        axes[0].plot(row["mean_pt"], row["ratio"], marker="o", ms=3.5, ls="none", color=colour)
    axes[0].axhline(1.0, color="k", lw=1.1)
    axes[0].set_xlabel("mean muon $p_T$ of the cell [GeV]")
    axes[0].set_ylabel("model / data (background-corrected)")
    axes[0].set_title("(a) window-matched cells: open = declared, filled = corrected", fontsize=9)
    axes[0].grid(alpha=0.25)
    axes[0].legend(handles=[
        plt.Line2D([], [], marker="o", ls="none", mfc="none", mec="0.6", label="declared law"),
        plt.Line2D([], [], marker="o", ls="none", color="#1f77b4", label="corrected, J/ψ"),
        plt.Line2D([], [], marker="o", ls="none", color="#d62728", label="corrected, Z"),
    ], fontsize=7)

    pt_grid = np.linspace(3.0, 100.0, 400)
    for label, params, style, colour in (
        ("declared", base, "--", "0.4"),
        ("corrected (J/ψ cells)", fitted, "-", "#2ca02c"),
    ):
        curve = [float(T1.decode_law(params, np.array([[0.9, 0.9]]),
                                     np.array([[pt, pt]]))[0, 0]) for pt in pt_grid]
        axes[1].plot(pt_grid, curve, style, color=colour, lw=1.5, label=label)
    axes[1].axvline(fitted["knee"], color="k", ls=":", lw=0.9)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("muon $p_T$ [GeV]")
    axes[1].set_ylabel("$\\sigma_{\\log p_T}$ (|η| ≈ 0.9)")
    axes[1].set_title("(b) law: declared vs corrected", fontsize=9)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7)

    axes[2].bar(["declared\nratio", "corrected\nratio", "Upsilon 1S\npredict"],
                [stats["old_jpsi"]["mean_ratio"], stats["corrected_jpsi"]["mean_ratio"],
                 upsilon["sigma_over_cms"]], color=["0.6", "#2ca02c", "#9467bd"])
    axes[2].axhline(1.0, color="k", lw=1.1)
    axes[2].set_ylabel("value (1 = consistent)")
    axes[2].set_title("(c) corrected-law consistency", fontsize=9)
    axes[2].grid(alpha=0.25)
    figure.suptitle("Tier-1 round 2: prior-tail and background corrections, corrected law, "
                    "and the independent Upsilon check", fontsize=11)
    figure.tight_layout()
    figure_path = output_dir / "fig17_tier1_corrected.png"
    try:
        figure.savefig(figure_path, dpi=160)
    except OSError:
        figure.savefig(figure_path, dpi=140)
    figure.savefig(figure_path.with_suffix(".pdf"))
    plt.close(figure)
    print(f"wrote {figure_path}")

    lines = [
        "# Tier-1 round 2: prior-tail and background corrections",
        "",
        f"*created {payload['created_utc']}; nothing trained.*",
        "",
        "## D2 - J/psi prior-tail contamination",
        "",
        f"* prior core fraction (|m-m0| < 10 MeV) {prior_block['core_fraction']:.4f}; prior std "
        f"{prior_block['prior_std_all_gev']*1e3:.1f} MeV -> core "
        f"{prior_block['prior_std_core_gev']*1e3:.2f} MeV.",
        f"* required_std (split-1) all-prior {required_blocks['val']['jpsi_all']*1e3:.2f} MeV -> "
        f"core-filtered {required_blocks['val']['jpsi_core']*1e3:.2f} MeV "
        f"({100*(required_blocks['val']['jpsi_core']/required_blocks['val']['jpsi_all']-1):+.1f}%).",
        "",
        "## D3 - J/psi continuum background",
        "",
        f"* per-cell f_bg mean {f_bgs.mean():.3f} (range {f_bgs.min():.2f}-{f_bgs.max():.2f}); "
        f"target correction mean {100*corrections.mean():+.1f}%.",
        "",
        "## Corrected law and validation",
        "",
        f"* fitted knee {fitted['knee']:.2f} GeV, global slope {fitted['slope'][0]:.5f}/GeV, "
        f"offsets {np.round(fitted['offset'], 4).tolist()}.",
        f"* J/psi cells (corrected targets): mean {stats['corrected_jpsi']['mean_ratio']:.3f}, rms "
        f"{stats['corrected_jpsi']['rms_ratio']:.3f}, trend "
        f"{stats['corrected_jpsi']['trend_slope_per_gev']*100:+.2f} %/GeV "
        f"({stats['corrected_jpsi']['trend_significance']:.1f} sigma).",
        f"* Z cells (prior-limited, information only): mean {stats['corrected_z']['mean_ratio']:.3f}, "
        f"trend {stats['corrected_z']['trend_slope_per_gev']*100:+.2f} %/GeV "
        f"({stats['corrected_z']['trend_significance']:.1f} sigma).",
        f"* **independent Upsilon 1S prediction at the J/psi-fitted law: "
        f"{upsilon['sigma_over_cms']:.4f} x CMS** (no Upsilon information used in the fit).",
        f"* Z prior-width band: required_std(Z) = {z_band['prior_scale_1.00']*1e3:.0f} MeV at the "
        f"nominal prior, {z_band['prior_scale_0.90']*1e3:.0f} MeV for -10 % prior width, "
        f"{z_band['prior_scale_1.10']*1e3:.0f} MeV for +10 %.",
        f"* J/psi-anchored amplitude {scale_jpsi:.4f}: split-2 ratios J/psi "
        f"{assess['jpsi']['ratio']:.4f}, Z {assess['z']['ratio']:.4f}; Upsilon at that amplitude "
        f"{upsilon_jpsi_anchored['sigma_over_cms']:.4f}.",
        "",
        "## Reading",
        "",
        "The prior-tail correction raises the J/psi canonical target by about 18 % and the "
        "background correction lowers the per-cell targets by about 5-10 %. The corrected law is "
        "determined by the J/psi window-matched cells; the Upsilon 1S number is the independent "
        "consistency test (it is not used in the fit). The Z cells are unusable as a law-shape "
        "target: a 10 % prior natural-width error moves required_std(Z) by -32/+22 %, far larger "
        "than the claimed width accuracy.",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
