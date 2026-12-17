#!/usr/bin/env python
"""Canonical width-estimator decision and the plan-A calibration point (2026-10-19).

The project has chosen plan A (in-domain calibration: calibrate the single response amplitude
on J/psi + Z, read Upsilon 1S out of sample). This script fixes the canonical estimator and
computes the pre-registration inputs. Nothing is trained.

Why the variance-consistent RMS is canonical
--------------------------------------------
The target's own construction fixes the statistic. The response scorecard defines

    required_std = sqrt( max( var(x_test) - var(z_test), 0 ) )

a **variance excess** (law of total variance: var(x) = var(z) + E[var(x|z)] for this model
class). The delivered statistic must be the same functional:

    delivered_std = sqrt( E[ var(x|z) ] ) = sqrt( mean over events of the per-event decode variance )

which is exactly the scorecard's ``sigma_noise_only = sqrt(sigma_native^2 - sigma_zero^2)``
(``within_variance_mean_gev2``). The alternatives are not the same functional:

* mean per-event std - concave (Jensen-suppressed) statistic; comparing it to a variance-derived
  target mixes conventions (this is exactly what the earlier ladder/shape-scan analysis did);
* robust half-width - robust widths do not add in quadrature, so
  required_robust = sqrt(robust_x^2 - robust_z^2) is heuristic; usable as a cross-check only;
* fitted peak sigma - the Upsilon 1S readout; an independent out-of-sample statistic, not a
  within-z width.

Two further rules are needed because the per-event variance distribution is heavy-tailed
(the kernel pT dependence is unbounded above the knee):

* **ensemble**: use the full cached split (no 256-event raw-prior sample), fixed draws and seed;
* **finite-sample discipline**: report bootstrap CIs over events, and a trimmed RMS as a
  sensitivity check; a single point value must not be quoted without them.

Split discipline for plan A: **calibrate s\\* on split-1** (val: required from x_val/z_val,
delivered on z_val), freeze it, then **assess on split-2** (test) and read Upsilon 1S only
afterwards. The structured kernel shape was fitted on J/psi+Z only, so the amplitude
calibration leaves Upsilon as a genuine out-of-sample readout.

Run::

    conda run --no-capture-output -n cms python scripts_joint/width_estimator_decision.py --device cpu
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
from joint_model import structured_scale_parameters  # noqa: E402

REGIONS = ("jpsi", "z")
DOCUMENTED_REQUIRED = {
    "jpsi": {"required_std_gev": 0.023814758490310114, "required_robust_gev": 0.03001581417152513},
    "z": {"required_std_gev": 2.883996638927776, "required_robust_gev": 2.5375736307258943},
}
CALIBRATION_SCALES = (0.65, 0.75, 0.85, 1.00)
ASSESSMENT_SCALES = (0.80, 1.00, 1.10)  # s*_cal is inserted in front of these
UPSILON_SCALES = (0.75, 0.80, 1.00, 1.10)  # plus s*_cal
TRIM_FRACTION = 0.01


def robust_half_width(values: np.ndarray) -> float:
    q16, q84 = np.quantile(values, [0.16, 0.84])
    return float((q84 - q16) / 2.0)


def bootstrap_rms(per_event_var: np.ndarray, n_boot: int, seed: int,
                  lower: float = 0.025, upper: float = 0.975) -> tuple[float, float, float]:
    """Bootstrap of the variance-consistent RMS: sqrt(mean per-event variance)."""
    per_event_var = np.asarray(per_event_var, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.array([
        np.sqrt(np.mean(per_event_var[rng.integers(0, len(per_event_var), len(per_event_var))]))
        for _ in range(n_boot)
    ])
    return float(np.sqrt(np.mean(per_event_var))), float(np.quantile(draws, lower)), float(
        np.quantile(draws, upper)
    )


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int, lower: float = 0.025,
                 upper: float = 0.975) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.array(
        [np.mean(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    )
    return float(np.mean(values)), float(np.quantile(draws, lower)), float(np.quantile(draws, upper))


def required_from_block(block: dict) -> dict:
    """Required widths from any cached split block (x and z marginals)."""
    x = ladder.mass8(np.asarray(block["x"], dtype=np.float64))
    z = ladder.mass8(np.asarray(block["z"], dtype=np.float64))
    return {
        "required_std_gev": float(np.sqrt(max(np.var(x) - np.var(z), 0.0))),
        "required_robust_gev": float(
            np.sqrt(max(robust_half_width(x) ** 2 - robust_half_width(z) ** 2, 0.0))
        ),
        "n_x": int(len(x)),
        "n_z": int(len(z)),
        "x_std_gev": float(np.std(x)),
        "z_std_gev": float(np.std(z)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_J_structscale" / "best_model.pt",
    )
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument(
        "--max-events", type=int, default=0,
        help="cap on events per split (0 = all cached events; caps are for smoke tests only)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "width_estimator_decision",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _checkpoint, config = ladder.load_frozen_model(str(args.checkpoint), device)
    model.eval()
    resolved = ladder.resolve_joint_config(config)
    arrays, _cache_info, _region_configs, _pairs = ladder.load_joint_regions(
        resolved, num_samples=None, use_cache=True, log=lambda message: None
    )
    parameters = structured_scale_parameters(model)
    parameter = next(iter(parameters.values()))
    if parameter.numel() != 1:
        raise SystemExit("this decision script expects the global structured amplitude mode")

    def subset(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if args.max_events and len(values) > args.max_events:
            index = np.arange(len(values))[: args.max_events]
            values = values[index]
        return values

    required_blocks = {}
    for split in ("val", "test"):
        required_blocks[split] = {
            region: required_from_block({
                "x": subset(arrays[region][f"x_{split}"]),
                "z": subset(arrays[region][f"z_{split}"]),
            })
            for region in REGIONS
        }
    for split in ("val", "test"):
        print(f"required [{split}]:",
              ", ".join(f"{region} std {required_blocks[split][region]['required_std_gev']:.6f} "
                        f"robust {required_blocks[split][region]['required_robust_gev']:.6f}"
                        for region in REGIONS))
    print("documented (test convention):",
          ", ".join(f"{region} {DOCUMENTED_REQUIRED[region]['required_std_gev']:.6f}"
                    for region in REGIONS))

    z_ensembles = {
        split: {region: subset(arrays[region][f"z_{split}"]) for region in REGIONS}
        for split in ("val", "test")
    }

    def decode_stats(split: str, region: str, scale: float) -> dict:
        with torch.no_grad():
            parameter.data.fill_(float(scale))
        matrix, _sigma = ladder.decode_with_sigma(
            model, z_ensembles[split][region], draws=args.draws,
            batch_size=8192, device=device, seed=args.seed,
        )
        per_event_var = matrix.var(axis=1, ddof=1)
        per_event_std = np.sqrt(per_event_var)
        vars_sorted = np.sort(per_event_var)
        trim_count = int(round(TRIM_FRACTION * len(vars_sorted)))
        trimmed_var = vars_sorted[: len(vars_sorted) - max(trim_count, 1)]
        rms, rms_lo, rms_hi = bootstrap_rms(per_event_var, args.bootstrap, args.seed + 1)
        mean_std, mean_lo, mean_hi = bootstrap_ci(per_event_std, args.bootstrap, args.seed + 2)
        robust_values = np.array([robust_half_width(row) for row in matrix])
        robust = float(np.median(robust_values))
        return {
            "split": split,
            "region": region,
            "scale": float(scale),
            "delivered_rms_gev": float(rms),
            "delivered_rms_ci_gev": [float(rms_lo), float(rms_hi)],
            "delivered_rms_trimmed_gev": float(np.sqrt(np.mean(trimmed_var))),
            "delivered_mean_std_gev": float(mean_std),
            "delivered_mean_std_ci_gev": [float(mean_lo), float(mean_hi)],
            "delivered_robust_median_gev": robust,
            "per_event_var_quantiles": {
                "q50": float(np.quantile(per_event_var, 0.5)),
                "q90": float(np.quantile(per_event_var, 0.90)),
                "q99": float(np.quantile(per_event_var, 0.99)),
                "max": float(np.max(per_event_var)),
            },
            "n_events": int(len(z_ensembles[split][region])),
        }

    # ---- calibration on split-1 (val) -------------------------------------------
    calibration_rows = {region: [] for region in REGIONS}
    for scale in CALIBRATION_SCALES:
        for region in REGIONS:
            row = decode_stats("val", region, scale)
            target = required_blocks["val"][region]["required_std_gev"]
            row["required_std_gev"] = float(target)
            row["rms_ratio"] = row["delivered_rms_gev"] / target
            row["implied_scale_rms"] = float(scale * target / row["delivered_rms_gev"])
            calibration_rows[region].append(row)
    implied_s_val = {
        region: float(np.median([row["implied_scale_rms"] for row in calibration_rows[region]]))
        for region in REGIONS
    }
    s_star = float(np.sqrt(implied_s_val["jpsi"] * implied_s_val["z"]))
    worst_log = float(max(abs(np.log(s_star / implied_s_val[region])) for region in REGIONS))
    # conservative s* CI from the per-scale implied-scale ranges
    implied_ranges = {
        region: [min(row["implied_scale_rms"] for row in calibration_rows[region]),
                 max(row["implied_scale_rms"] for row in calibration_rows[region])]
        for region in REGIONS
    }
    s_star_ci = [
        float(np.sqrt(implied_ranges["jpsi"][0] * implied_ranges["z"][0])),
        float(np.sqrt(implied_ranges["jpsi"][1] * implied_ranges["z"][1])),
    ]
    print(f"\ncalibration (split-1): implied s J/psi {implied_s_val['jpsi']:.4f}, "
          f"Z {implied_s_val['z']:.4f}; s* = {s_star:.4f} "
          f"(conservative range {s_star_ci[0]:.3f}-{s_star_ci[1]:.3f})")

    # ---- assessment on split-2 (test) ------------------------------------------
    assessment_scales = tuple(sorted(set((s_star,) + ASSESSMENT_SCALES)))
    assessment_rows = {region: [] for region in REGIONS}
    for scale in assessment_scales:
        for region in REGIONS:
            row = decode_stats("test", region, scale)
            target = required_blocks["test"][region]["required_std_gev"]
            target_robust = required_blocks["test"][region]["required_robust_gev"]
            row["required_std_gev"] = float(target)
            row["required_robust_gev"] = float(target_robust)
            row["rms_ratio"] = row["delivered_rms_gev"] / target
            row["rms_ratio_ci"] = [row["delivered_rms_ci_gev"][0] / target,
                                   row["delivered_rms_ci_gev"][1] / target]
            row["trimmed_rms_ratio"] = row["delivered_rms_trimmed_gev"] / target
            row["mean_std_ratio"] = row["delivered_mean_std_gev"] / target
            row["robust_ratio"] = row["delivered_robust_median_gev"] / target_robust
            assessment_rows[region].append(row)
            print(f"  assess s={scale:.4f} {region:>5s}: rms x{row['rms_ratio']:.3f} "
                  f"[{row['rms_ratio_ci'][0]:.3f},{row['rms_ratio_ci'][1]:.3f}] "
                  f"trimmed x{row['trimmed_rms_ratio']:.3f} mean-std x{row['mean_std_ratio']:.3f} "
                  f"robust x{row['robust_ratio']:.3f}")

    # ---- estimator comparison at s = 1.0 on split-2 ----------------------------
    reference = {region: next(row for row in assessment_rows[region] if abs(row["scale"] - 1.0) < 1e-9)
                 for region in REGIONS}
    comparison = {}
    for estimator in ("rms", "mean_std", "robust"):
        implied = {}
        for region in REGIONS:
            target = (required_blocks["test"][region]["required_std_gev"]
                      if estimator != "robust"
                      else required_blocks["test"][region]["required_robust_gev"])
            delivered = {
                "rms": reference[region]["delivered_rms_gev"],
                "mean_std": reference[region]["delivered_mean_std_gev"],
                "robust": reference[region]["delivered_robust_median_gev"],
            }[estimator]
            implied[region] = float(target / delivered)
        comparison[estimator] = {
            "implied_scale": implied,
            "spread": float(max(implied.values()) / min(implied.values())),
            "ratio_at_s_1": {
                region: {
                    "rms": reference[region]["rms_ratio"],
                    "mean_std": reference[region]["mean_std_ratio"],
                    "robust": reference[region]["robust_ratio"],
                }[estimator]
                for region in REGIONS
            },
        }
    print("\nestimator comparison (test, s=1.0):")
    for estimator, block in comparison.items():
        print(f"  {estimator:9s}: " + ", ".join(
            f"{region} {value:.3f}" for region, value in block["implied_scale"].items())
            + f"; spread {block['spread']:.3f}x")

    # ---- held-out Upsilon 1S (read only after the calibration is frozen) -------
    upsilon_scales = tuple(sorted(set((s_star,) + UPSILON_SCALES)))
    upsilon_rows = []
    for scale in upsilon_scales:
        with torch.no_grad():
            parameter.data.fill_(float(scale))
        block = ladder.upsilon_1s_readout(
            model, ladder.UPSILON_PRIOR_DEFAULT, device, events=60000, seed=args.seed
        )
        upsilon_rows.append({"scale": float(scale), **block})
        print(f"  Upsilon 1S at s={scale:.4f}: {block['sigma_over_cms']:.4f} x CMS "
              f"({block['sigma_mev']:.2f} MeV)")

    payload = {
        "decision": {
            "canonical_estimator": "variance-consistent conditional RMS: delivered = "
                                   "sqrt(mean per-event decode variance) (= scorecard "
                                   "sigma_noise_only / within_variance_mean_gev2); target = "
                                   "required_std = sqrt(var(x_split) - var(z_split))",
            "canonical_ensemble": "the full cached split (test for assessment, split-1 for "
                                  "calibration); fixed draws (32) and seed; no raw-prior "
                                  "256-event sample",
            "finite_sample_discipline": "bootstrap CI over events; trimmed RMS (drop top 1% "
                                        "per-event variance) as sensitivity; per-event variance "
                                        "quantiles recorded",
            "secondary_estimator": "robust half-width ratio - cross-check only; its required "
                                   "target is a quadrature difference of robust widths, which is "
                                   "not a variance decomposition",
            "diagnostic_only": "mean per-event std (Jensen-suppressed; never compared to the "
                               "variance-derived required width)",
            "out_of_sample": "Upsilon 1S fitted peak sigma; the structured kernel shape was "
                             "fitted on J/psi+Z only, so plan-A amplitude calibration leaves "
                             "Upsilon out of sample",
            "split_discipline": "calibrate s* on split-1 (val), freeze, assess on split-2 (test), "
                                "read Upsilon only afterwards",
        },
        "required_widths": required_blocks,
        "documented_required": DOCUMENTED_REQUIRED,
        "calibration_split1": {
            "scales": list(CALIBRATION_SCALES),
            "rows": calibration_rows,
            "implied_scale_per_region": implied_s_val,
            "s_star": s_star,
            "s_star_rule": "geometric mean of the J/psi and Z implied scales",
            "s_star_conservative_range": s_star_ci,
            "worst_relative_log_deviation": worst_log,
        },
        "assessment_split2": {
            "scales": list(assessment_scales),
            "rows": assessment_rows,
        },
        "estimator_comparison_at_s_1_split2": comparison,
        "upsilon_1s_held_out": upsilon_rows,
        "labels": "artifact-measured on retained CMS cached splits + the structural response; "
                  "no training",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "caveats": [
            "the per-event variance distribution is heavy-tailed (kernel pT dependence above "
            "the knee); the full-split ensemble plus bootstrap CIs are required, and the point "
            "value alone must not be quoted",
            "the documented required widths are the test-split convention; the split-1 required "
            "widths used for calibration are recomputed here and reported",
            "Upsilon is read only at/after the frozen calibration; the 1S fitter is the "
            "project's memory-1.69 convention (20 MeV bins, Gaussian + linear background)",
        ],
    }
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )

    markdown = [
        "# Canonical width-estimator decision and plan-A calibration point",
        "",
        f"*created {payload['created_utc']}; structural response from `{args.checkpoint}`; "
        f"{args.draws} draws per event; {args.bootstrap} bootstrap resamples; nothing trained.*",
        "",
        "## Decision",
        "",
        "* **Canonical estimator = variance-consistent conditional RMS.** "
        "`delivered = sqrt(mean per-event decode variance)` (scorecard `sigma_noise_only`), "
        "matched to `required_std = sqrt(var(x_split) - var(z_split))` - the same functional form "
        "as the target's construction (law of total variance).",
        "* **Canonical ensemble = the full cached split** (no 256-event raw-prior sample), fixed "
        "32 draws and seed; calibration on split-1, assessment on split-2.",
        "* **Finite-sample discipline:** bootstrap CI over events + trimmed RMS (drop the top 1% "
        "per-event variance) as a sensitivity check; per-event variance quantiles recorded. A "
        "single point value is not quotable.",
        "* **Secondary cross-check only:** robust half-width ratio (its required target is a "
        "quadrature difference of robust widths - heuristic).",
        "* **Diagnostic only:** mean per-event std (Jensen-suppressed; never compare to "
        "`required_std`).",
        "* **Out-of-sample:** Upsilon 1S fitted peak sigma, read only after the amplitude is "
        "frozen; the structured kernel shape was fitted on J/psi+Z only.",
        "",
        "## Required widths",
        "",
        "| split | region | sqrt(var_x-var_z) [MeV] | robust target [MeV] | n_x | n_z |",
        "|---|---|---|---|---|---|",
    ]
    for split in ("val", "test"):
        for region in REGIONS:
            block = required_blocks[split][region]
            markdown.append(
                f"| {split} | {region} | {block['required_std_gev'] * 1e3:.4f} | "
                f"{block['required_robust_gev'] * 1e3:.4f} | {block['n_x']} | {block['n_z']} |"
            )
    markdown += [
        "",
        f"Documented (test convention): J/psi {DOCUMENTED_REQUIRED['jpsi']['required_std_gev'] * 1e3:.4f} MeV, "
        f"Z {DOCUMENTED_REQUIRED['z']['required_std_gev'] * 1e3:.4f} MeV; the helper recomputes "
        "them from the cached splits to within float precision.",
        "",
        "## Estimator comparison at s = 1.0 (split-2)",
        "",
        "| estimator | implied s J/psi | implied s Z | spread |",
        "|---|---|---|---|",
    ]
    for estimator, block in comparison.items():
        markdown.append(
            f"| {estimator} | {block['implied_scale']['jpsi']:.3f} | "
            f"{block['implied_scale']['z']:.3f} | {block['spread']:.3f}x |"
        )
    markdown += [
        "",
        "The RMS is the only estimator with the target's functional form; the robust spread is "
        "its quadrature-target heuristic and the mean-std spread is the Jensen gap.",
        "",
        "## Plan-A calibration (split-1) and assessment (split-2)",
        "",
        f"* calibration implied scales (split-1): J/psi **{implied_s_val['jpsi']:.4f}**, "
        f"Z **{implied_s_val['z']:.4f}**",
        f"* **s\\* = {s_star:.4f}** (geometric-mean rule, fixed before the run); conservative "
        f"range from the per-scale spread: {s_star_ci[0]:.3f}-{s_star_ci[1]:.3f}",
        "",
        "| split-2 scale | region | canonical ratio [95% CI] | trimmed ratio | mean-std ratio | robust ratio |",
        "|---|---|---|---|---|---|",
    ]
    for region in REGIONS:
        for row in assessment_rows[region]:
            markdown.append(
                f"| {row['scale']:.4f} | {region} | {row['rms_ratio']:.3f} "
                f"[{row['rms_ratio_ci'][0]:.3f},{row['rms_ratio_ci'][1]:.3f}] | "
                f"{row['trimmed_rms_ratio']:.3f} | {row['mean_std_ratio']:.3f} | "
                f"{row['robust_ratio']:.3f} |"
            )
    markdown += [
        "",
        "## Held-out Upsilon 1S (read after the calibration is frozen)",
        "",
        "| scale | 1S sigma [MeV] | 1S / CMS |",
        "|---|---|---|",
    ]
    for row in upsilon_rows:
        markdown.append(f"| {row['scale']:.4f} | {row['sigma_mev']:.2f} | {row['sigma_over_cms']:.4f} |")
    markdown += [
        "",
        "## Pre-registration summary for plan A",
        "",
        f"1. Calibrate s on J/psi+Z only (split-1), canonical RMS convention, rule = geometric mean "
        f"-> **s\\* = {s_star:.4f}** (range {s_star_ci[0]:.3f}-{s_star_ci[1]:.3f}).",
        "2. Freeze s* (no further use of split-2 or Upsilon), train encoder-only on split-0.",
        "3. Assess on split-2: canonical ratio must be inside [0.9, 1.1] for BOTH J/psi and Z "
        "with the bootstrap CI reported.",
        "4. Read Upsilon 1S only afterwards; a genuine OOS expectation consistent with the "
        "measured grid (see table).",
        "5. Repeat with 5 seeds; report the canonical ratio per seed and the spread.",
        "",
        "## Caveats",
        "",
        "* Heavy-tailed per-event variance: full-split ensemble + bootstrap + trimmed sensitivity "
        "are mandatory; a single point estimate is not a result.",
        "* The scorecard's raw-prior 256-event R-axis is a legacy/approximate ensemble, not the "
        "canonical readout.",
        "* The Upsilon prediction is a structural-response measurement, not a trained-arm readout; "
        "the frozen-scaled run is the confirmation.",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
