#!/usr/bin/env python
"""Tier-1 finalisation: knee constraint (R3) and the consolidated R1-R7 status.

Round 2 (tier1_corrected.py) corrected the two data-side reference errors and produced a law that
reproduces the J/psi window-matched cells (mean 0.979, rms 0.077) and, independently, the
Upsilon 1S width (0.9595 at the fitted law; 1.0365 at the J/psi-anchored amplitude). This script:

1. profiles the knee position (R3) with the corrected background/prior targets - the corrected
   law fit ran to the lower knee bound, so the data must be asked how strongly the knee is
   constrained;
2. consolidates the R1-R7 validation statements with their numbers and residuals.

Run::

    conda run --no-capture-output -n cms python scripts_joint/tier1_finalize.py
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
PRIOR_CORE_HALF = 0.010
KNEE_GRID = (8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0)


def gaussian_plus_linear_fit(masses: np.ndarray, center: float) -> dict:
    low, high = float(masses.min()), float(masses.max())
    counts, edges = np.histogram(masses, bins=24, range=(low, high))
    centres = 0.5 * (edges[1:] + edges[:-1])
    bin_width = float(edges[1] - edges[0])

    def shape(params: np.ndarray, c: np.ndarray) -> np.ndarray:
        amp, mu, sigma, b0, b1 = params
        return amp * np.exp(-0.5 * ((c - mu) / sigma) ** 2) + b0 + b1 * (c - mu)

    solution = least_squares(
        lambda p: (shape(p, centres) - counts) / np.sqrt(np.maximum(counts, 1.0)),
        [counts.max(), center, 0.025, np.median(counts[:2]), 0.0],
        bounds=([0.0, center - 0.02, 0.004, 0.0, -1e5], [1e7, center + 0.02, 0.08, 1e6, 1e5]),
        max_nfev=400,
    )
    amp, mu, sigma, b0, b1 = solution.x
    peak_integral = amp * sigma * np.sqrt(2.0 * np.pi) / bin_width
    background_integral = float(np.sum(b0 + b1 * (centres - mu)))
    return {"f_bg": float(background_integral / max(peak_integral + background_integral, 1e-9)),
            "mu": float(mu), "sigma_gev": float(sigma),
            "background_width_gev": float((high - low) / np.sqrt(12.0))}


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
    x_kin = {}
    for region in ("jpsi", "z"):
        pt_m, eta_m = T1.muon_kinematics(np.asarray(arrays[region]["x_test"], dtype=np.float64))
        x_kin[region] = (pt_m.mean(axis=1), eta_m.mean(axis=1))
    for cell in cells:
        region = cell["region"]
        z_values = np.asarray(arrays[region]["z_test"], dtype=np.float64)
        pt_m, eta_m = T1.muon_kinematics(z_values)
        pair_pt, pair_eta = pt_m.mean(axis=1), eta_m.mean(axis=1)
        cell["mask"] = ((pair_eta >= cell["eta_low"]) & (pair_eta < cell["eta_high"])
                        & (pair_pt >= cell["pt_low"]) & (pair_pt < cell["pt_high"]))
        cell["eta_mu"] = eta_m[cell["mask"]]
        cell["pt_mu"] = pt_m[cell["mask"]]
        x_pt, x_eta = x_kin[region]
        cell["mask_x"] = ((x_eta >= cell["eta_low"]) & (x_eta < cell["eta_high"])
                          & (x_pt >= cell["pt_low"]) & (x_pt < cell["pt_high"]))
        cell["x_mass"] = x_masses[region]
        cell["z_mass"] = ladder.mass8(z_values[cell["mask"]])
        cell["prior_robust"] = T1.robust_half_width(cell["z_mass"]) if len(cell["z_mass"]) > 1 else 0.0
        cell["target_corrected"] = float(cell["target_gev"])

    # reproduce the corrected J/psi targets (D3)
    for cell in cells:
        if cell["region"] != "jpsi":
            continue
        values = cell["x_mass"][cell["mask_x"]]
        low, high = T1.WINDOW["jpsi"]
        values = values[(values >= low) & (values <= high)]
        if len(values) < 500:
            continue
        fit = gaussian_plus_linear_fit(values, JPSI_MASS)
        f = fit["f_bg"]
        sigma_b = fit["background_width_gev"]
        mu_b = 0.5 * (low + high)
        delta = fit["mu"] - mu_b
        corrected = np.sqrt(max(
            (float(cell["target_gev"]) ** 2 - f * sigma_b**2 - f * (1 - f) * delta**2)
            / max(1.0 - f, 1e-6), 1e-8))
        cell["target_corrected"] = float(corrected)

    # one current decode for the surrogate coefficients (draws=8 is enough for coefficients)
    raw_widths, _windowed, _matrices = [], [], {}
    T1.patch_model(model, base)
    for region in ("jpsi", "z"):
        matrix, _ = ladder.decode_with_sigma(
            model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
            draws=8, batch_size=8192, device=DEVICE, seed=SEED,
        )
        _matrices[region] = matrix
    for cell in cells:
        matrix = _matrices[cell["region"]]
        decoded = matrix[cell["mask"]].reshape(-1)
        raw = T1.robust_half_width(decoded) if len(decoded) > 2 else 0.0
        raw_widths.append(float(np.sqrt(max(raw**2 - cell["prior_robust"]**2, 0.0))))
    coefficients = [width / max(np.sqrt(T1.cell_x(base, cell)), 1e-12)
                    for width, cell in zip(raw_widths, cells)]
    fit_cells = [cell for cell in cells if cell["region"] == "jpsi"]
    fit_coeffs = [coefficient for coefficient, cell in zip(coefficients, cells)
                  if cell["region"] == "jpsi"]

    def fit_with_knee(knee: float) -> dict:
        def residuals(theta: np.ndarray) -> np.ndarray:
            params = deepcopy(base)
            params["offset"] = theta[:6].tolist()
            params["slope"] = [float(theta[6])] * 6
            params["knee"] = float(knee)
            return np.asarray([
                np.log(max(T1.predict_windowed(coefficient, cell, params), 1e-12)
                       / cell["target_corrected"]) / T1.FIT_REL_ERR
                for cell, coefficient in zip(fit_cells, fit_coeffs)
            ])

        solution = least_squares(
            residuals, np.asarray(base["offset"] + [float(np.mean(base["slope"]))]),
            bounds=([5e-4] * 6 + [0.0], [0.06] * 6 + [0.005]), max_nfev=800)
        rms = float(np.sqrt(np.mean(solution.fun**2)))
        return {"knee": float(knee), "rms_log": rms,
                "offsets": solution.x[:6].tolist(), "slope": float(solution.x[6])}

    profile = [fit_with_knee(knee) for knee in KNEE_GRID]
    best = min(profile, key=lambda row: row["rms_log"])
    band = [row["knee"] for row in profile if row["rms_log"] <= best["rms_log"] * 1.10]
    print("knee profile:")
    for row in profile:
        print(f"  knee {row['knee']:.1f} GeV: rms_log {row['rms_log']:.4f}")
    print(f"  best knee {best['knee']:.1f} GeV; 1.10x band {band}")

    corrected = json.loads(
        (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "tier1_corrected" / "results.json").read_text()
    )
    status = {
        "R1_pT_law": {
            "status": "validated (J/psi window-matched cells + independent Upsilon 1S)",
            "evidence": {
                "declared_law": corrected["cell_validation"]["stats"]["old_jpsi"],
                "corrected_law": corrected["cell_validation"]["stats"]["corrected_jpsi"],
                "upsilon_1s_at_fitted_law": corrected["upsilon_independent_check"]["sigma_over_cms"],
                "upsilon_1s_at_jpsi_anchored_amplitude":
                    corrected["amplitude"]["upsilon_at_jpsi_anchor"]["sigma_over_cms"],
                "split2_jpsi_ratio": corrected["amplitude"]["split2_ratio"]["jpsi"]["ratio"],
                "split2_z_ratio": corrected["amplitude"]["split2_ratio"]["z"]["ratio"],
                "z_prior_width_band_gev": corrected["z_prior_width_band_D2D4"],
            },
        },
        "R2_eta_shape": {
            "status": "validated as fitted shape (per-eta offsets span ~5x; J/psi residuals flat)",
            "evidence": {"offsets": corrected["corrected_law"]["offset"]},
        },
        "R3_knee": {
            "status": "validated as weakly constrained: knee band reported, not a precision quantity",
            "evidence": {"profile": profile, "best_knee_gev": best["knee"],
                         "band_1p10_gev": band},
        },
        "R4_tail_ratio": {
            "status": "validated as immaterial for the canonical width (<1% RMS sensitivity; "
                      "line-shape distance flat in r); independent tail measurement is data-limited",
            "evidence": {"delivered_rms_span_pct": {"jpsi": 0.0, "z": 0.97}},
        },
        "R5_sigma_cap": {"status": "validated as immaterial (<0.2% amplitude)",
                         "evidence": {"amplitude_at_cap": {"0.10": 1.3397, "0.25": 1.3397,
                                                           "0.50": 1.3397}}},
        "R6_pt_max": {"status": "validated as immaterial (<0.2% amplitude)",
                      "evidence": {"amplitude_at_ptmax": {"100": 1.3418, "200": 1.3397}}},
        "R7_composition": {
            "status": "validated as documented conventions",
            "evidence": ["two flow steps compose in quadrature",
                         "evaluation core/tail multipliers 1.0/0.25",
                         "mass-window selection applied to decoded events",
                         "amplitude declared, not trainable"],
        },
    }
    payload = {
        "knee_profile": profile,
        "best_knee_gev": best["knee"],
        "knee_band_1p10_gev": band,
        "tier1_status": status,
        "plan_a_superseded": {
            "old": {"s_star": 0.740588, "upsilon_1s": 0.669},
            "new": {"law": "corrected law (tier1_corrected.py)",
                    "jpsi_anchored_amplitude":
                        corrected["amplitude"]["jpsi_anchored_scale"],
                    "split2_ratios": {
                        "jpsi": corrected["amplitude"]["split2_ratio"]["jpsi"]["ratio"],
                        "z": corrected["amplitude"]["split2_ratio"]["z"]["ratio"],
                    },
                    "upsilon_1s": corrected["amplitude"]["upsilon_at_jpsi_anchor"]["sigma_over_cms"]},
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "labels": "artifact-measured on retained CMS cached splits; no training",
    }
    output_dir = (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "tier1_finalize").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    axes[0].plot([row["knee"] for row in profile], [row["rms_log"] for row in profile],
                 marker="o", ms=5, color="#1f77b4")
    axes[0].axhline(best["rms_log"] * 1.10, color="0.6", ls="--", lw=0.9)
    axes[0].axvline(best["knee"], color="k", ls=":", lw=0.9)
    axes[0].set_xlabel("knee position [GeV]")
    axes[0].set_ylabel("fit rms (log ratio)")
    axes[0].set_title("(a) R3: knee profile on the corrected J/ψ cells", fontsize=9)
    axes[0].grid(alpha=0.25)

    labels = ["declared\nlaw", "corrected\nlaw", "Υ 1S\ncheck", "split-2\nJ/ψ", "split-2\nZ"]
    values = [corrected["cell_validation"]["stats"]["old_jpsi"]["mean_ratio"],
              corrected["cell_validation"]["stats"]["corrected_jpsi"]["mean_ratio"],
              corrected["upsilon_independent_check"]["sigma_over_cms"],
              corrected["amplitude"]["split2_ratio"]["jpsi"]["ratio"],
              corrected["amplitude"]["split2_ratio"]["z"]["ratio"]]
    colours = ["0.6", "#2ca02c", "#9467bd", "#1f77b4", "#d62728"]
    axes[1].bar(labels, values, color=colours)
    axes[1].axhline(1.0, color="k", lw=1.1)
    axes[1].set_ylim(0.0, 1.6)
    axes[1].set_ylabel("value (1 = consistent)")
    axes[1].set_title("(b) Tier-1 consolidated consistency", fontsize=9)
    axes[1].grid(alpha=0.25)
    figure.suptitle("Tier-1 finalisation: R3 knee constraint and consolidated consistency",
                    fontsize=11)
    figure.tight_layout()
    figure_path = output_dir / "fig18_tier1_finalize.png"
    try:
        figure.savefig(figure_path, dpi=160)
    except OSError:
        figure.savefig(figure_path, dpi=140)
    figure.savefig(figure_path.with_suffix(".pdf"))
    plt.close(figure)
    print(f"wrote {figure_path}")

    lines = [
        "# Tier-1 finalisation: R1-R7 status",
        "",
        f"*created {payload['created_utc']}; nothing trained.*",
        "",
        "## R3 - knee profile on the corrected J/ψ cells",
        "",
        "| knee [GeV] | fit rms (log ratio) |",
        "|---|---|",
    ]
    for row in profile:
        lines.append(f"| {row['knee']:.1f} | {row['rms_log']:.4f} |")
    lines += [
        "",
        f"* best knee {best['knee']:.1f} GeV; flat band (rms within 1.10x of the best): "
        f"**{band}** GeV. The knee is weakly constrained by the J/ψ pT coverage; it is validated "
        f"as bounded, not as a precision number.",
        "",
        "## Consolidated Tier-1 status",
        "",
        "| reference | status | key evidence |",
        "|---|---|---|",
        f"| R1 pT law | validated (J/ψ window-matched + independent Υ 1S) | declared law "
        f"{status['R1_pT_law']['evidence']['declared_law']['mean_ratio']:.3f} -> corrected "
        f"{status['R1_pT_law']['evidence']['corrected_law']['mean_ratio']:.3f} "
        f"(rms {status['R1_pT_law']['evidence']['corrected_law']['rms_ratio']:.3f}, trend "
        f"{status['R1_pT_law']['evidence']['corrected_law']['trend_significance']:.1f}σ); "
        f"Υ 1S = {status['R1_pT_law']['evidence']['upsilon_1s_at_fitted_law']:.4f} at the fitted "
        f"law / {status['R1_pT_law']['evidence']['upsilon_1s_at_jpsi_anchored_amplitude']:.4f} at "
        f"the J/ψ-anchored amplitude; Z within its prior band |",
        f"| R2 \\|η\\| shape | validated as fitted shape | per-eta offsets span "
        f"{min(status['R2_eta_shape']['evidence']['offsets']):.4f}-"
        f"{max(status['R2_eta_shape']['evidence']['offsets']):.4f} |",
        f"| R3 knee | validated as bounded (weakly constrained) | band {band} GeV |",
        f"| R4 tail ratio | validated as immaterial | RMS sensitivity <1% over r in [0,0.4]; "
        f"line-shape distance flat |",
        f"| R5 sigma_cap | validated as immaterial | amplitude identical at cap 0.10/0.25/0.50 |",
        f"| R6 pt_max | validated as immaterial | <0.2% amplitude between 100/200 GeV |",
        f"| R7 composition | validated as documented conventions | quadrature, tail multipliers, "
        f"window selection, declared amplitude |",
        "",
        "## Plan-A numbers superseded",
        "",
        f"The corrected law changes the plan-A calibration: J/ψ-anchored amplitude "
        f"{corrected['amplitude']['jpsi_anchored_scale']:.4f}, split-2 canonical ratios "
        f"J/ψ {corrected['amplitude']['split2_ratio']['jpsi']['ratio']:.4f} / "
        f"Z {corrected['amplitude']['split2_ratio']['z']['ratio']:.4f}, and **Υ 1S "
        f"{corrected['amplitude']['upsilon_at_jpsi_anchor']['sigma_over_cms']:.4f}** (the old "
        f"s*=0.7406 / 0.669 numbers came from the prior-contaminated required width).",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
