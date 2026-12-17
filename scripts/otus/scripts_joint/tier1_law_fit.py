#!/usr/bin/env python
"""Tier-1 balance pass, part 1: refit the response pT law to the data cells.

The declared pT law failed the matched-estimator cell test (docs/kernel_pt_law_validation_2026-10-19.md):
the model/data resolution ratio rose with pT (J/psi 0.62-0.74 -> 1.67-2.01). This script:

1. builds the retained data-driven per-cell resolution targets
   (`outputs/cms_Joint/resolution_kernel/kernel_spec_recommended.json`, provenance.cell_table);
2. fits a corrected linear-knee law to the **J/psi cells** (resolution-dominated and clean; the Z
   cells are prior/background-limited and are used as an independent consistency check, not as
   fitting data): per-|eta| offset, per-|eta| (and a global-slope variant) slope, free knee;
3. fits through the exact forward model by an iterate-decode/refit loop (a per-cell linearised
   surrogate `width = C_cell * sqrt(E[(core1^2+core2^2)/2])` is calibrated from full decodes);
4. validates the corrected law with the full decode (per-cell model/data ratios, pT trend, chi2),
   leave-one-cell-out cross-validation, and the independent Z check;
5. recalibrates the amplitude on split-1 with the canonical variance-consistent RMS estimator,
   assesses split-2, and re-reads Upsilon 1S;
6. runs the Tier-1 sensitivities R5 (sigma_cap) and R6 (pt_max) and reports the s*/Upsilon bands.

Nothing is trained. Run::

    conda run --no-capture-output -n cms python scripts_joint/tier1_law_fit.py --device cpu
"""

from __future__ import annotations

import argparse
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

DRAWS = 32
BOOTSTRAP = 200
CELL_TABLE = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "resolution_kernel" / "kernel_spec_recommended.json"
FIT_REGION = "jpsi"
CHECK_REGION = "z"
FIT_REL_ERR = 0.08
# The CMS samples are mass-window selected. The model comparison must apply the SAME selection
# to the decoded events: the response is evaluated on the observable (selected) population.
WINDOW = {"jpsi": (3.0369, 3.1569), "z": (70.0, 110.0)}
_TRUNC_GRID = None


def truncation_robust_factor(half_window: float, width: float) -> float:
    """Robust half-width of N(0, width) truncated to +-half_window, divided by width.

    A decoded event is "observed" only if its mass falls inside the data selection window; the
    window therefore shrinks the measured robust width by this factor. `1.0` when the window is
    wide compared with the response.
    """
    global _TRUNC_GRID
    if width <= 0.0 or not np.isfinite(width):
        return 1.0
    if _TRUNC_GRID is None:
        rng = np.random.default_rng(12345)
        sample = np.sort(rng.standard_normal(400_000))
        grid = np.exp(np.linspace(np.log(0.05), np.log(12.0), 160))
        factors = []
        for a in grid:
            inside = sample[np.abs(sample) <= a]
            if len(inside) < 50:
                factors.append(1.0)
            else:
                q16, q84 = np.quantile(inside, [0.16, 0.84])
                factors.append(float((q84 - q16) / 2.0))
        _TRUNC_GRID = (grid, np.asarray(factors))
    grid, factors = _TRUNC_GRID
    return float(np.interp(half_window / width, grid, factors, left=1.0, right=1.0))


# --------------------------------------------------------------------------- io
def muon_kinematics(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    pt = np.stack([np.hypot(values[:, 0], values[:, 1]), np.hypot(values[:, 4], values[:, 5])], axis=1)
    pz = values[:, [2, 6]]
    eta = np.arcsinh(pz / np.maximum(pt, 1e-12))
    return pt, np.abs(eta)


def pair_kinematics(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pt, eta = muon_kinematics(values)
    return pt.mean(axis=1), eta.mean(axis=1), ladder.mass8(values)


def robust_half_width(values: np.ndarray) -> float:
    q16, q84 = np.quantile(values, [0.16, 0.84])
    return float((q84 - q16) / 2.0)


def predict_windowed(coefficient: float, cell: dict, params: dict) -> float:
    """Predicted window-matched robust resolution for a data cell."""
    raw = coefficient * np.sqrt(max(cell_x(params, cell), 0.0))
    low, high = WINDOW[cell["region"]]
    return raw * truncation_robust_factor(0.5 * (high - low), raw)


def load_cells() -> list[dict]:
    data = json.loads(CELL_TABLE.read_text(encoding="utf-8"))
    cells = []
    for raw in data.get("provenance", {}).get("cell_table", []):
        sigma = float(raw.get("sigma_res_physical", float("nan")))
        if not np.isfinite(sigma) or sigma <= 0.0:
            continue
        cells.append({
            "region": str(raw["region"]),
            "eta_low": float(raw["eta_range"][0]),
            "eta_high": float(raw["eta_range"][1]),
            "pt_low": float(raw["pt_range"][0]),
            "pt_high": float(raw["pt_range"][1]),
            "mean_pt": float(raw["mean_pt"]),
            "target_gev": sigma,
            "n_cms": int(raw.get("n_cms", 0)),
            "n_prior": int(raw.get("n_prior", 0)),
        })
    return cells


# ------------------------------------------------------------------- the law
def decode_law(params: dict, eta_m: np.ndarray, pt_m: np.ndarray) -> np.ndarray:
    """Per-muon sigma_logpT for the law family in `params` (shape (N, 2))."""
    edges = np.asarray(params["eta_bins"], dtype=np.float64)
    index = np.clip(np.searchsorted(edges, eta_m, side="right") - 1, 0, len(params["offset"]) - 1)
    knee = float(params["knee"])
    base = np.asarray(params["offset"])[index] + np.asarray(params["slope"])[index] * np.maximum(
        0.0, pt_m - knee
    )
    if params.get("saturate", False):
        kappa = np.asarray(params["kappa"])[index]
        pT0 = float(params["pt0"])
        base = np.asarray(params["offset"])[index] * (
            1.0 + kappa * (1.0 - np.exp(-np.maximum(0.0, pt_m - knee) / pT0))
        )
    return np.clip(base, 0.0, float(params["sigma_cap"]))


def cell_x(params: dict, cell: dict) -> float:
    core = decode_law(params, cell["eta_mu"], cell["pt_mu"])
    return float(np.mean(0.5 * (core[:, 0] ** 2 + core[:, 1] ** 2)))


def patch_model(model, params: dict) -> None:
    spec = {
        key: deepcopy(value)
        for key, value in model.decoder.steps[0].sigma_floor_spec.items()
    }
    spec["linear_offset"] = [float(value) for value in params["offset"]]
    spec["linear_slope"] = [float(value) for value in params["slope"]]
    spec["knee_pt_gev"] = float(params["knee"])
    spec["sigma_cap"] = float(params["sigma_cap"])
    spec["pt_max_gev"] = float(params["pt_max"])
    spec["tail_ratio"] = float(params.get("tail_ratio", spec["tail_ratio"]))
    for step in model.decoder.steps:
        step.sigma_floor_spec = deepcopy(spec)


def decode_matrix(model, z: np.ndarray, device, seed: int) -> np.ndarray:
    matrix, _sigma = ladder.decode_with_sigma(
        model, z, draws=DRAWS, batch_size=8192, device=device, seed=seed
    )
    return matrix


def conditional_rms(matrix: np.ndarray) -> tuple[float, np.ndarray]:
    per_event_var = matrix.var(axis=1, ddof=1)
    return float(np.sqrt(np.mean(per_event_var))), per_event_var


def bootstrap_rms(per_event_var: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    n = len(per_event_var)
    draws = np.empty(BOOTSTRAP)
    for index in range(BOOTSTRAP):
        sample = per_event_var[rng.integers(0, n, n)]
        draws[index] = np.sqrt(np.mean(sample))
    return float(np.sqrt(np.mean(per_event_var))), float(np.quantile(draws, 0.025)), float(
        np.quantile(draws, 0.975))


def required_std(x_mass: np.ndarray, z_mass: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    point = float(np.sqrt(max(np.var(x_mass) - np.var(z_mass), 0.0)))
    draws = np.empty(BOOTSTRAP)
    for index in range(BOOTSTRAP):
        xb = x_mass[rng.integers(0, len(x_mass), len(x_mass))]
        zb = z_mass[rng.integers(0, len(z_mass), len(z_mass))]
        draws[index] = float(np.sqrt(max(np.var(xb) - np.var(zb), 0.0)))
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


# ------------------------------------------------------------------- fitting
def theta_to_params(theta: np.ndarray, family: str, base: dict) -> dict:
    params = deepcopy(base)
    if family == "per_eta":
        params["offset"] = theta[:6].tolist()
        params["slope"] = theta[6:12].tolist()
        params["knee"] = float(theta[12])
    elif family == "global_slope":
        params["offset"] = theta[:6].tolist()
        params["slope"] = [float(theta[6])] * 6
        params["knee"] = float(theta[7])
    elif family == "knee_fixed":
        params["offset"] = theta[:6].tolist()
        params["slope"] = theta[6:12].tolist()
        params["knee"] = float(base["knee"])
    else:
        raise ValueError(family)
    return params


def initial_theta(family: str, base: dict) -> np.ndarray:
    if family == "per_eta":
        return np.array(base["offset"] + base["slope"] + [base["knee"]])
    if family == "global_slope":
        return np.array(base["offset"] + [float(np.mean(base["slope"]))] + [base["knee"]])
    if family == "knee_fixed":
        return np.array(base["offset"] + base["slope"])
    raise ValueError(family)


def theta_bounds(family: str) -> tuple[list, list]:
    low = [5e-4] * 6 + [0.0] * 6 + [10.0]
    high = [0.05] * 6 + [0.005] * 6 + [40.0]
    if family == "per_eta":
        return low, high
    if family == "global_slope":
        return [5e-4] * 6 + [0.0, 10.0], [0.05] * 6 + [0.005, 40.0]
    if family == "knee_fixed":
        return [5e-4] * 6 + [0.0] * 6, [0.05] * 6 + [0.005] * 6
    raise ValueError(family)


def fit_surrogate(cells: list[dict], base: dict, family: str, coefficients: list[float]) -> dict:
    def residuals(theta: np.ndarray) -> np.ndarray:
        params = theta_to_params(theta, family, base)
        values = []
        for cell, coefficient in zip(cells, coefficients):
            predicted = predict_windowed(coefficient, cell, params)
            values.append(np.log(max(predicted, 1e-12) / cell["target_gev"]))
        return np.asarray(values) / FIT_REL_ERR

    solution = least_squares(
        residuals, initial_theta(family, base), bounds=theta_bounds(family),
        xtol=1e-10, ftol=1e-10, max_nfev=800,
    )
    return {
        "family": family,
        "theta": solution.x.tolist(),
        "params": theta_to_params(solution.x, family, base),
        "cost": float(np.sum(solution.fun**2)),
        "n_residuals": int(len(solution.fun)),
    }


def evaluate_surrogate(cells: list[dict], coefficients: list[float], params: dict, rel_err: float = FIT_REL_ERR) -> dict:
    ratios = []
    for cell, coefficient in zip(cells, coefficients):
        predicted = predict_windowed(coefficient, cell, params)
        ratios.append(predicted / cell["target_gev"])
    ratios = np.asarray(ratios)
    log_dev = np.log(ratios)
    weights = 1.0 / rel_err**2
    chi2 = float(np.sum(log_dev**2) * weights)
    dof = max(len(ratios) - len(np.atleast_1d(params["offset"])) - 2, 1)
    mean_pt = np.array([cell["mean_pt"] for cell in cells])
    weights_lin = 1.0 / np.square(np.full(len(ratios), rel_err))
    design = np.stack([np.ones_like(mean_pt), mean_pt], axis=1)
    covariance = np.linalg.inv(design.T @ (design * weights_lin[:, None]))
    coefficients_slope = covariance @ (design.T @ ((ratios - 1.0) * weights_lin))
    slope_sig = abs(coefficients_slope[1]) / max(np.sqrt(covariance[1, 1]), 1e-12)
    return {
        "ratios": ratios.tolist(),
        "mean_ratio": float(ratios.mean()),
        "rms_log_dev": float(np.sqrt(np.mean(log_dev**2))),
        "chi2": chi2,
        "dof": int(dof),
        "chi2_per_dof": chi2 / dof,
        "trend_slope_per_gev": float(coefficients_slope[1]),
        "trend_significance": float(slope_sig),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_A_inDomainCalib")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "tier1_balance")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    device = torch.device(args.device)
    model, _checkpoint, config = ladder.load_frozen_model(str(run_dir / "best_model.pt"), device)
    model.eval()
    resolved = ladder.resolve_joint_config(config)
    arrays, _cache_info, _region_configs, _pairs = ladder.load_joint_regions(
        resolved, num_samples=None, use_cache=True, log=lambda message: None
    )
    rng = np.random.default_rng(args.seed)
    spec0 = deepcopy(model.decoder.steps[0].sigma_floor_spec)
    eta_edges = [float(value) for value in spec0["eta_bins"]]
    base = {
        "eta_bins": eta_edges,
        "offset": [float(value) for value in spec0["linear_offset"]],
        "slope": [float(value) for value in spec0["linear_slope"]],
        "knee": float(spec0["knee_pt_gev"]),
        "sigma_cap": float(spec0["sigma_cap"]),
        "pt_max": float(spec0["pt_max_gev"]),
        "tail_ratio": float(spec0["tail_ratio"]),
        "saturate": False,
    }
    cells = load_cells()
    for cell in cells:
        z_values = np.asarray(arrays[cell["region"]]["z_test"], dtype=np.float64)
        pt_m, eta_m = muon_kinematics(z_values)
        pair_pt, pair_eta = pt_m.mean(axis=1), eta_m.mean(axis=1)
        mask = (
            (pair_eta >= cell["eta_low"]) & (pair_eta < cell["eta_high"])
            & (pair_pt >= cell["pt_low"]) & (pair_pt < cell["pt_high"])
        )
        cell["mask"] = mask
        cell["n_used"] = int(mask.sum())
        cell["eta_mu"] = eta_m[mask]
        cell["pt_mu"] = pt_m[mask]
        cell["z_mass"] = ladder.mass8(z_values[mask])
        cell["prior_robust"] = robust_half_width(cell["z_mass"]) if len(cell["z_mass"]) > 1 else 0.0
    print(f"cells: {len(cells)} "
          f"(jpsi {sum(c['region']=='jpsi' for c in cells)}, z {sum(c['region']=='z' for c in cells)})")

    # ------------------- current full decode: calibrate the surrogate -------
    def current_widths(params: dict, draws: int = 16):
        patch_model(model, params)
        out = {}
        for region in ("jpsi", "z"):
            matrix, _sigma = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=draws, batch_size=8192, device=device, seed=args.seed,
            )
            out[region] = matrix
        raw_widths, windowed_widths = [], []
        for cell in cells:
            matrix = out[cell["region"]]
            decoded = matrix[cell["mask"]].reshape(-1)
            raw = robust_half_width(decoded) if len(decoded) > 2 else 0.0
            low, high = WINDOW[cell["region"]]
            inside = decoded[(decoded >= low) & (decoded <= high)]
            windowed = robust_half_width(inside) if len(inside) > 50 else raw
            raw_widths.append(float(np.sqrt(max(raw**2 - cell["prior_robust"]**2, 0.0))))
            windowed_widths.append(
                float(np.sqrt(max(windowed**2 - cell["prior_robust"]**2, 0.0)))
            )
        return raw_widths, windowed_widths, out

    widths0, windowed0, _ = current_widths(base)
    coefficients = [width / max(np.sqrt(cell_x(base, cell)), 1e-12)
                    for width, cell in zip(widths0, cells)]

    fit_cells = [cell for cell in cells if cell["region"] == FIT_REGION]
    fit_coeffs = [coefficient for coefficient, cell in zip(coefficients, cells) if cell["region"] == FIT_REGION]
    print(f"fitting on {len(fit_cells)} {FIT_REGION} cells")

    fits = {}
    for family in ("global_slope", "per_eta", "knee_fixed"):
        result = fit_surrogate(fit_cells, base, family, fit_coeffs)
        fits[family] = result
        evaluation = evaluate_surrogate(fit_cells, fit_coeffs, result["params"])
        print(f"  {family:12s}: chi2/dof {evaluation['chi2_per_dof']:.2f}, "
              f"rms_log {evaluation['rms_log_dev']:.4f}, slope {evaluation['trend_slope_per_gev']*100:+.2f} %/GeV "
              f"({evaluation['trend_significance']:.1f} sigma), theta={np.round(result['theta'], 5).tolist()}")
        # one full-decode re-calibration of the surrogate, then refit
        widths_new, windowed_new, _ = current_widths(result["params"])
        coeffs_new = []
        for width, cell in zip(widths_new, cells):
            coeffs_new.append(width / max(np.sqrt(cell_x(result["params"], cell)), 1e-12))
        fit_coeffs_new = [coefficient for coefficient, cell in zip(coeffs_new, cells)
                          if cell["region"] == FIT_REGION]
        result = fit_surrogate(fit_cells, base, family, fit_coeffs_new)
        result["refit"] = True
        result["coefficients"] = fit_coeffs_new
        fits[family] = result
        evaluation = evaluate_surrogate(fit_cells, fit_coeffs_new, result["params"])
        print(f"    refit     : chi2/dof {evaluation['chi2_per_dof']:.2f}, "
              f"rms_log {evaluation['rms_log_dev']:.4f}, theta={np.round(result['theta'], 5).tolist()}")

    # leave-one-cell-out CV on the surrogate for each family (refit C fixed)
    cv = {}
    for family, result in fits.items():
        errors = []
        coefficients_family = fits[family]["coefficients"]
        for index in range(len(fit_cells)):
            train = [cell for j, cell in enumerate(fit_cells) if j != index]
            train_coeffs = [coefficient for j, coefficient in enumerate(coefficients_family) if j != index]
            sub = fit_surrogate(train, base, family, train_coeffs)
            held = fit_cells[index]
            coefficient = coefficients_family[index]
            predicted = coefficient * np.sqrt(max(cell_x(sub["params"], held), 0.0))
            errors.append(np.log(predicted / held["target_gev"]))
        cv[family] = {"cv_rms_log": float(np.sqrt(np.mean(np.square(errors))))}
        print(f"  CV {family:12s}: rms_log {cv[family]['cv_rms_log']:.4f}")

    # choose: smallest CV (parsimony tie-break by fewer parameters)
    n_params = {"global_slope": 8, "per_eta": 13, "knee_fixed": 12}
    best_family = min(fits, key=lambda name: cv[name]["cv_rms_log"] + 0.005 * n_params[name])
    best = fits[best_family]
    print(f"selected family: {best_family}")

    # ------------------- full-decode validation of the corrected law --------
    def validate(params: dict) -> dict:
        patch_model(model, params)
        rows = []
        for region in ("jpsi", "z"):
            matrix = decode_matrix(model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                                   device, args.seed)
            low, high = WINDOW[region]
            for cell in cells:
                if cell["region"] != region:
                    continue
                decoded = matrix[cell["mask"]].reshape(-1)
                inside = decoded[(decoded >= low) & (decoded <= high)]
                robust = robust_half_width(inside) if len(inside) > 50 else 0.0
                cond = float(np.sqrt(max(robust**2 - cell["prior_robust"]**2, 0.0)))
                rows.append({**{key: cell[key] for key in (
                    "region", "eta_low", "eta_high", "pt_low", "pt_high", "mean_pt",
                    "target_gev", "n_used")},
                    "model_gev": cond, "ratio": cond / cell["target_gev"]})
        return rows

    rows_old = validate(base)
    rows_new = validate(best["params"])

    def summarise(rows: list[dict], region: str) -> dict:
        values = [row for row in rows if row["region"] == region]
        if not values:
            return {}
        ratios = np.array([row["ratio"] for row in values])
        points = np.array([row["mean_pt"] for row in values])
        weights = np.full(len(values), 1.0 / FIT_REL_ERR**2)
        design = np.stack([np.ones_like(points), points], axis=1)
        covariance = np.linalg.inv(design.T @ (design * weights[:, None]))
        coefficients = covariance @ (design.T @ ((ratios - 1.0) * weights))
        slope_sig = abs(coefficients[1]) / max(np.sqrt(covariance[1, 1]), 1e-12)
        chi2 = float(np.sum(np.square(np.log(ratios)) / FIT_REL_ERR**2))
        return {
            "n_cells": int(len(values)),
            "mean_ratio": float(ratios.mean()),
            "rms_ratio": float(np.sqrt(np.mean(np.square(ratios - 1.0)))),
            "min_ratio": float(ratios.min()),
            "max_ratio": float(ratios.max()),
            "trend_slope_per_gev": float(coefficients[1]),
            "trend_significance": float(slope_sig),
            "chi2": chi2,
            "chi2_per_dof": chi2 / max(len(values) - 2, 1),
        }

    stats = {
        "old": {region: summarise(rows_old, region) for region in ("jpsi", "z")},
        "corrected": {region: summarise(rows_new, region) for region in ("jpsi", "z")},
    }
    for stage in ("old", "corrected"):
        for region in ("jpsi", "z"):
            block = stats[stage][region]
            print(f"{stage:9s} {region:5s}: mean ratio {block['mean_ratio']:.3f}, "
                  f"rms {block['rms_ratio']:.3f}, range [{block['min_ratio']:.2f},{block['max_ratio']:.2f}], "
                  f"trend {block['trend_slope_per_gev']*100:+.2f} %/GeV ({block['trend_significance']:.1f} sigma), "
                  f"chi2/dof {block['chi2_per_dof']:.1f}")

    # ------------------- amplitude recalibration (split-1 -> split-2) --------
    # required widths do not depend on the response: compute them once.
    required = {}
    for split in ("val", "test"):
        required[split] = {}
        for region in ("jpsi", "z"):
            x_mass = ladder.mass8(np.asarray(arrays[region]["x_" + split], dtype=np.float64))
            z_mass = ladder.mass8(np.asarray(arrays[region]["z_" + split], dtype=np.float64))
            required[split][region] = required_std(x_mass, z_mass, rng)

    def canonical_readout(params: dict, draws: int = 32) -> dict:
        patch_model(model, params)
        result = {}
        for split in ("val", "test"):
            result[split] = {}
            for region in ("jpsi", "z"):
                z_values = np.asarray(arrays[region]["z_" + split], dtype=np.float64)
                matrix, _sigma = ladder.decode_with_sigma(
                    model, z_values, draws=draws, batch_size=8192, device=device,
                    seed=args.seed + (0 if split == "val" else 1),
                )
                per_event_var = matrix.var(axis=1, ddof=1)
                delivered, delivered_lo, delivered_hi = bootstrap_rms(per_event_var, rng)
                # selection-matched delivered statistic: only draws whose mass is inside the
                # same window as the data x sample (the observable population)
                low, high = WINDOW[region]
                windowed_var = []
                for row in matrix:
                    inside = row[(row >= low) & (row <= high)]
                    if len(inside) >= 4:
                        windowed_var.append(float(np.var(inside, ddof=1)))
                windowed_var = np.asarray(windowed_var)
                if len(windowed_var) > 100:
                    delivered_w, delivered_w_lo, delivered_w_hi = bootstrap_rms(windowed_var, rng)
                    selection_fraction = float(len(windowed_var) / len(matrix))
                else:
                    delivered_w, delivered_w_lo, delivered_w_hi = delivered, delivered_lo, delivered_hi
                    selection_fraction = 1.0
                required_value, required_lo, required_hi = required[split][region]
                result[split][region] = {
                    "required_gev": required_value,
                    "required_ci": [required_lo, required_hi],
                    "delivered_gev": delivered,
                    "delivered_ci": [delivered_lo, delivered_hi],
                    "ratio": delivered / required_value,
                    "ratio_ci": [delivered_lo / required_value, delivered_hi / required_value],
                    "delivered_windowed_gev": delivered_w,
                    "delivered_windowed_ci": [delivered_w_lo, delivered_w_hi],
                    "ratio_windowed": delivered_w / required_value,
                    "ratio_windowed_ci": [delivered_w_lo / required_value,
                                          delivered_w_hi / required_value],
                    "selection_fraction": selection_fraction,
                }
        return result

    raw = canonical_readout(best["params"], draws=32)
    # canonical ensemble amendment (selection-matched): the delivered statistic is evaluated on
    # the draws that pass the same mass-window selection as the data. The unwindowed amplitude is
    # kept as the pre-amendment comparison.
    scale = 0.5 * (
        raw["val"]["jpsi"]["required_gev"] / raw["val"]["jpsi"]["delivered_windowed_gev"]
        + raw["val"]["z"]["required_gev"] / raw["val"]["z"]["delivered_windowed_gev"]
    )
    scale_unwindowed = 0.5 * (
        raw["val"]["jpsi"]["required_gev"] / raw["val"]["jpsi"]["delivered_gev"]
        + raw["val"]["z"]["required_gev"] / raw["val"]["z"]["delivered_gev"]
    )
    scaled = deepcopy(best["params"])
    scaled["offset"] = [value * scale for value in scaled["offset"]]
    scaled["slope"] = [value * scale for value in scaled["slope"]]
    assessment = canonical_readout(scaled, draws=32)
    upsilon = ladder.upsilon_1s_readout(model, ladder.UPSILON_PRIOR_DEFAULT, device,
                                        events=60000, seed=args.seed)
    print(f"amplitude scale (split-1, selection-matched) = {scale:.4f} "
          f"(unwindowed comparison {scale_unwindowed:.4f}); split-2 canonical ratios: "
          f"jpsi {assessment['test']['jpsi']['ratio_windowed']:.4f}, "
          f"z {assessment['test']['z']['ratio_windowed']:.4f}; "
          f"Upsilon 1S = {upsilon['sigma_over_cms']:.4f}")

    # ------------------- R5/R6 sensitivities ---------------------------------
    variants = []
    for tail in (0.0, 0.1, 0.25, 0.4):
        variants.append(("tail", tail, {"tail_ratio": tail}))
    for cap in (0.10, 0.25, 0.50):
        variants.append(("cap", cap, {"sigma_cap": cap}))
    for ptmax in (100.0, 200.0):
        variants.append(("pt_max", ptmax, {"pt_max": ptmax}))
    sensitivity = []
    for name, value, override in variants:
        params = deepcopy(best["params"])
        params.update(override)
        raw_variant = canonical_readout(params, draws=8)
        scale_variant = 0.5 * (
            raw_variant["val"]["jpsi"]["required_gev"]
            / raw_variant["val"]["jpsi"]["delivered_windowed_gev"]
            + raw_variant["val"]["z"]["required_gev"]
            / raw_variant["val"]["z"]["delivered_windowed_gev"]
        )
        scaled_variant = deepcopy(params)
        scaled_variant["offset"] = [value2 * scale_variant for value2 in scaled_variant["offset"]]
        scaled_variant["slope"] = [value2 * scale_variant for value2 in scaled_variant["slope"]]
        patch_model(model, scaled_variant)
        test = {}
        for region in ("jpsi", "z"):
            matrix, _sigma = ladder.decode_with_sigma(
                model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
                draws=8, batch_size=8192, device=device, seed=args.seed + 20,
            )
            low, high = WINDOW[region]
            windowed_var = [float(np.var(row[(row >= low) & (row <= high)], ddof=1))
                            for row in matrix
                            if int(np.sum((row >= low) & (row <= high))) >= 4]
            delivered = float(np.sqrt(np.mean(windowed_var))) if len(windowed_var) > 100 else float(
                np.sqrt(np.mean(matrix.var(axis=1, ddof=1))))
            required_value = required["test"][region][0]
            test[region] = {"delivered_gev": delivered, "required_gev": required_value,
                            "ratio": delivered / required_value}
        upsilon_variant = ladder.upsilon_1s_readout(model, ladder.UPSILON_PRIOR_DEFAULT, device,
                                                    events=60000, seed=args.seed)
        sensitivity.append({
            "parameter": name, "value": value, "amplitude_scale": float(scale_variant),
            "test_jpsi_ratio": test["jpsi"]["ratio"], "test_z_ratio": test["z"]["ratio"],
            "upsilon_1s_over_cms": upsilon_variant["sigma_over_cms"],
        })
        print(f"  sensitivity {name}={value}: s_amp {scale_variant:.4f}, "
              f"test jpsi {test['jpsi']['ratio']:.3f}, z {test['z']['ratio']:.3f}, "
              f"Upsilon {upsilon_variant['sigma_over_cms']:.4f}")

    # ------------------- figure ------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    colours = {"jpsi": "#1f77b4", "z": "#d62728"}
    for row in rows_old:
        axes[0].plot(row["mean_pt"], row["ratio"], marker="o", ms=3, ls="none",
                     mfc="none", mec="0.6", mew=0.8)
    for row in rows_new:
        axes[0].plot(row["mean_pt"], row["ratio"], marker="o", ms=3.5, ls="none",
                     color=colours[row["region"]], alpha=0.9)
    axes[0].axhline(1.0, color="k", lw=1.1)
    axes[0].set_xlabel("mean muon $p_T$ of the cell [GeV]")
    axes[0].set_ylabel("model / data robust resolution")
    axes[0].set_title("(a) cells: open = declared law, filled = corrected law", fontsize=9)
    axes[0].grid(alpha=0.25)
    axes[0].legend(handles=[
        plt.Line2D([], [], marker="o", ls="none", mfc="none", mec="0.6", label="declared law"),
        plt.Line2D([], [], marker="o", ls="none", color=colours["jpsi"], label="corrected, J/ψ"),
        plt.Line2D([], [], marker="o", ls="none", color=colours["z"], label="corrected, Z"),
    ], fontsize=7)

    pt_grid = np.linspace(3.0, 100.0, 400)
    eta_centres = [0.5 * (eta_edges[i] + eta_edges[i + 1]) for i in range(len(eta_edges) - 1)]
    for label, params, style in (("declared", base, "--"), ("corrected", scaled, "-")):
        curve = []
        for pt in pt_grid:
            eta_m = np.array([[0.9, 0.9]])
            pt_m = np.array([[pt, pt]])
            curve.append(float(decode_law(params, eta_m, pt_m)[0, 0]))
        axes[1].plot(pt_grid, curve, style, color="k" if label == "declared" else "#2ca02c",
                     lw=1.4, label=label)
    axes[1].axvline(base["knee"], color="k", ls=":", lw=0.9)
    axes[1].set_xlabel("muon $p_T$ [GeV]")
    axes[1].set_ylabel("$\\sigma_{\\log p_T}$ (|η| ≈ 0.9)")
    axes[1].set_yscale("log")
    axes[1].set_title("(b) law: declared vs corrected", fontsize=9)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7)

    labels = [f"{row['parameter']}={row['value']:g}" for row in sensitivity]
    values = [row["upsilon_1s_over_cms"] for row in sensitivity]
    axes[2].plot(range(len(values)), values, marker="o", ms=4, color="#9467bd")
    axes[2].axhline(upsilon["sigma_over_cms"], color="#2ca02c", lw=1.0,
                    label=f"corrected law: {upsilon['sigma_over_cms']:.3f}")
    axes[2].axhline(0.6693, color="0.4", ls="--", lw=1.0, label="old law: 0.669")
    axes[2].set_xticks(range(len(labels)))
    axes[2].set_xticklabels(labels, rotation=45, ha="right", fontsize=6.5)
    axes[2].set_ylabel("Upsilon 1S / CMS")
    axes[2].set_title("(c) Tier-1 sensitivity: Upsilon prediction", fontsize=9)
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7)
    figure.suptitle("Tier-1 balance: corrected response law, data-cell validation, and sensitivities", fontsize=11)
    figure.tight_layout()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "fig15_tier1_balance.png"
    try:
        figure.savefig(figure_path, dpi=160)
    except OSError:
        figure.savefig(figure_path, dpi=140)
    figure.savefig(figure_path.with_suffix(".pdf"))
    plt.close(figure)
    print(f"wrote {figure_path}")

    payload = {
        "run_dir": str(run_dir),
        "input_law": base,
        "corrected_law": {**best["params"], "family": best_family},
        "corrected_law_scaled": scaled,
        "amplitude_scale_split1": float(scale),
        "amplitude_scale_split1_unwindowed_comparison": float(scale_unwindowed),
        "canonical_ensemble_amendment": "delivered statistic is selection-matched: evaluated on "
                                        "decoded draws inside the same mass window as the data x "
                                        "sample; the unwindowed amplitude is kept for comparison",
        "fits": {name: {"family": value["family"], "theta": value["theta"],
                        "chi2": value["cost"]} for name, value in fits.items()},
        "cross_validation": cv,
        "cell_validation": {"rows_old": rows_old, "rows_new": rows_new, "stats": stats},
        "canonical": {"raw": raw, "assessment_split2": assessment,
                      "upsilon_1s_over_cms": upsilon["sigma_over_cms"]},
        "sensitivity": sensitivity,
        "labels": "artifact-measured on retained CMS cached splits + data-driven resolution cells; "
                  "no training",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "caveats": [
            "the law is fitted to the J/psi cells (resolution-dominated); the Z cells are a "
            "consistency check only and are prior/background-limited",
            "the fitted law is validated in the pT range covered by the fit; the high-pT branch "
            "is bounded by the Z-cell systematic, not independently validated",
            "the R4 tail-ratio test is a separate script (tier1_tail_test.py)",
        ],
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )

    # RESULTS.md
    lines = [
        "# Tier-1 balance, part 1: corrected response law",
        "",
        f"*created {payload['created_utc']}; input law = plan-A declared kernel; nothing trained.*",
        "",
        "## Result",
        "",
        f"* fit region: **{len(fit_cells)} J/psi cells** (resolution-dominated); independent check: "
        f"Z cells.",
        f"* selected family: **{best_family}** (cross-validation rms_log "
        f"{cv[best_family]['cv_rms_log']:.4f}); fitted knee = "
        f"{best['params']['knee']:.2f} GeV.",
        f"* J/psi cells before: mean ratio {stats['old']['jpsi']['mean_ratio']:.3f}, "
        f"trend {stats['old']['jpsi']['trend_slope_per_gev']*100:+.2f} %/GeV "
        f"({stats['old']['jpsi']['trend_significance']:.1f} sigma), "
        f"chi2/dof {stats['old']['jpsi']['chi2_per_dof']:.1f}.",
        f"* J/psi cells after: mean ratio {stats['corrected']['jpsi']['mean_ratio']:.3f}, "
        f"trend {stats['corrected']['jpsi']['trend_slope_per_gev']*100:+.2f} %/GeV "
        f"({stats['corrected']['jpsi']['trend_significance']:.1f} sigma), "
        f"chi2/dof {stats['corrected']['jpsi']['chi2_per_dof']:.1f}.",
        f"* Z cells after (independent check): mean ratio {stats['corrected']['z']['mean_ratio']:.3f}, "
        f"trend {stats['corrected']['z']['trend_slope_per_gev']*100:+.2f} %/GeV "
        f"({stats['corrected']['z']['trend_significance']:.1f} sigma) - the Z cells are "
        f"prior/background-limited and are reported, not used as targets.",
        "",
        "## Amplitude and Upsilon",
        "",
        f"* amplitude scale from split-1 canonical RMS (selection-matched): {scale:.4f} "
        f"(unwindowed comparison {scale_unwindowed:.4f})",
        f"* split-2 canonical ratios (selection-matched): J/psi "
        f"{assessment['test']['jpsi']['ratio_windowed']:.4f}, "
        f"Z {assessment['test']['z']['ratio_windowed']:.4f}",
        f"* Upsilon 1S: {upsilon['sigma_over_cms']:.4f} x CMS "
        f"(old law at s*: 0.6693)",
        "",
        "## R5/R6 sensitivities",
        "",
        "| parameter | value | amplitude scale | split-2 J/psi ratio | split-2 Z ratio | Upsilon 1S / CMS |",
        "|---|---|---|---|---|---|",
    ]
    for row in sensitivity:
        lines.append(
            f"| {row['parameter']} | {row['value']:g} | {row['amplitude_scale']:.4f} | "
            f"{row['test_jpsi_ratio']:.4f} | {row['test_z_ratio']:.4f} | "
            f"{row['upsilon_1s_over_cms']:.4f} |"
        )
    lines += [
        "",
        "## Handling",
        "",
        "The corrected law is the first Tier-1 reference that is *fitted to the data cells through "
        "the exact forward model* rather than tuned to the two global width targets. The Z cells "
        "cannot serve as fitting targets: their absolute scale is prior/background-limited (D2/D4 "
        "in the assumption ledger), which is exactly why the old law was distorted. The high-pT "
        "branch is therefore bounded by the Z-cell systematic and quoted as a band, not as a "
        "validated shape.",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
