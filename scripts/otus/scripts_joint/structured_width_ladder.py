#!/usr/bin/env python
"""CMS-side K ladder for the structured response channel (plan item (a), 2026-10-18).

The response the joint model now uses is fully structural: the decoder is
``x = z + scale * kernel_floor(eta, pT) * noise`` with a frozen kernel shape and one
calibrated amplitude scale. That means the delivered width at any scale is *measurable
without training* and the question "can a self-consistent width target exist?" reduces to
a calibration curve.

This script measures that curve on the CMS data-side ensembles:

for scale s in {grid}:
    decode the fixed-z prior sample ``draws`` times per event;
    measure the delivered within-z width (std and robust conventions);
    read the injected per-muon log-pT RMS from the decoder's own sigma.

Then it compares the delivered widths to the project's **required** widths
(``required_std_gev``/``required_robust_gev`` from the response scorecard, data-driven) and
reports the scale each requirement implies, i.e.

    s_required(region, convention) = s * required / delivered(s)

If the delivered width is linear in ``s`` (K constant) those are scale-independent. The
spread of ``s_required`` across regions is the feasibility measure: if it is small, a
single self-consistent target exists; if it is large, no single-scale target can satisfy
the requirement set and the shape/target definitions are the problem.

Two z ensembles are supported because they are not the same quantity:

* ``filtered`` (default) - the cached training ``z_test`` splits, the same ensembles the
  required widths were derived from (``compute_data_reference`` uses them);
* ``prior`` - the response scorecard's fixed-z convention: a seeded sample of the raw
  prior ``FDL/zData`` (no selection, no component filter).

Run::

    conda run --no-capture-output -n cms python scripts_joint/structured_width_ladder.py --device cpu
    conda run --no-capture-output -n cms python scripts_joint/structured_width_ladder.py --z-source prior --device cpu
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

from decode_prior import load_frozen_model  # noqa: E402
from fixed_z_noise_budget import (  # noqa: E402
    load_fixed_z,
    mass8,
    resolve_prior_path,
    robust_half_width,
)
from joint_data import load_joint_regions, resolve_joint_config  # noqa: E402
from joint_model import structured_scale_parameters  # noqa: E402

import upsilon_component_response_test as component_test  # noqa: E402

UPSILON_PRIOR_DEFAULT = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
UPSILON_EDGES = np.arange(9.00, 9.90 + 1e-9, 0.02)

REGIONS = ("jpsi", "z")
LOGPT_COLUMNS = (0, 3)
ETA_COLUMNS = (1, 4)


def load_z_ensemble(
    args,
    config: dict,
    arrays: dict | None,
) -> tuple[dict[str, np.ndarray], dict]:
    """The z ensemble per region: filtered training z_test or the raw-prior convention."""
    ensembles: dict[str, np.ndarray] = {}
    provenance: dict = {"source": args.z_source}
    if args.z_source == "filtered":
        arrays = arrays or {}
        for region in REGIONS:
            z = np.asarray(arrays[region]["z_test"], dtype=np.float64)
            if len(z) > args.events:
                index = np.random.default_rng(args.seed).choice(len(z), args.events, replace=False)
                index.sort()
                z = z[index]
            ensembles[region] = z
            provenance[region] = {"kind": "training z_test (cached split)", "n": int(len(z))}
        return ensembles, provenance
    for region in REGIONS:
        path, used, fallback = resolve_prior_path(config, region)
        z, info = load_fixed_z(path, events=args.events, seed=args.seed)
        ensembles[region] = np.asarray(z, dtype=np.float64)
        provenance[region] = {
            "kind": "raw prior FDL/zData (scorecard convention)",
            "n": int(len(z)),
            "prior_path": str(used),
            "fallback": bool(fallback),
            "available": info.get("available"),
        }
    return ensembles, provenance


def decode_with_sigma(
    model,
    z: np.ndarray,
    *,
    draws: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Decode each fixed z ``draws`` times; also record the injected per-muon sigma.

    Returns the (N, draws) mass matrix and the quadrature-combined injected log-pT RMS
    over the decoder steps (the quantity ``WidthAnchor`` compares to its target).
    """
    model.decoder.set_noise_multipliers(1.0, 0.25)
    torch.manual_seed(int(seed))
    steps = list(model.decoder.steps)
    n_events = len(z)
    indices = np.repeat(np.arange(n_events), draws)
    flat = np.empty(len(indices), dtype=np.float64)
    sigma_sq = np.zeros(len(steps), dtype=np.float64)
    counts = np.zeros(len(steps), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            block = indices[start : start + batch_size]
            values = torch.as_tensor(
                np.ascontiguousarray(z[block]), dtype=torch.float32, device=device
            )
            decoded = model.decode(values)
            flat[start : start + len(block)] = mass8(decoded.detach().cpu().numpy())
            for index, step in enumerate(steps):
                coordinates = getattr(step, "last_coordinates", None)
                if coordinates is None:
                    continue
                sigma = step._sigma_floor(coordinates).detach()
                selected = sigma[:, list(LOGPT_COLUMNS)]
                per_coordinate = torch.sqrt(torch.mean(selected * selected, dim=0))
                sigma_sq[index] += float((per_coordinate**2).sum().cpu()) * selected.shape[0]
                counts[index] += selected.shape[0]
    injected = {}
    for index in range(len(steps)):
        if counts[index] > 0:
            injected[f"step{index}"] = float(np.sqrt(sigma_sq[index] / counts[index]))
    combined = float(np.sqrt(sum(value**2 for value in injected.values()))) if injected else 0.0
    injected["combined"] = combined
    return flat.reshape(n_events, draws), injected


def within_z_stats(matrix: np.ndarray) -> dict[str, float]:
    """std/robust within-z statistics in the scorecard's conventions."""
    within_std = matrix.std(axis=1, ddof=0)
    within_robust = robust_half_width(matrix, axis=1)
    return {
        "n_events": int(matrix.shape[0]),
        "draws": int(matrix.shape[1]),
        "within_std_mean_gev": float(within_std.mean()),
        "within_std_median_gev": float(np.median(within_std)),
        "within_std_rms_gev": float(np.sqrt(np.mean(within_std**2))),
        "within_variance_mean_gev2": float(np.mean(within_std**2)),
        "within_robust_median_gev": float(np.median(within_robust)),
        "ensemble_std_gev": float(matrix.std(ddof=0)),
        "ensemble_robust_half_width_gev": float(robust_half_width(matrix.ravel())),
    }


def required_widths(scorecard_path: Path) -> dict[str, dict[str, float]]:
    data = json.loads(scorecard_path.read_text(encoding="utf-8"))
    reference = data["checkpoints"]["best_model"]["R"]
    return {
        region: {
            "required_std_gev": float(reference[region]["required_std_gev"]),
            "required_robust_gev": float(reference[region]["required_robust_gev"]),
        }
        for region in REGIONS
    }



def w1_and_ks(sample_a: np.ndarray, sample_b: np.ndarray) -> dict[str, float]:
    """W1 (CDF integral) and K-S distance between two one-dimensional samples."""
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return {"w1_gev": float("nan"), "ks": float("nan")}
    pooled = np.concatenate([a, b])
    edges = np.linspace(np.min(pooled), np.max(pooled), 401)
    count_a, _ = np.histogram(a, bins=edges)
    count_b, _ = np.histogram(b, bins=edges)
    cdf_a = np.cumsum(count_a) / max(count_a.sum(), 1)
    cdf_b = np.cumsum(count_b) / max(count_b.sum(), 1)
    width = np.diff(edges)
    return {
        "w1_gev": float(np.sum(np.abs(cdf_a - cdf_b) * width)),
        "ks": float(np.max(np.abs(cdf_a - cdf_b))),
    }


def split_half_floor(sample: np.ndarray, seed: int = 20261001) -> dict[str, float]:
    values = np.asarray(sample, dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(values))
    half = len(values) // 2
    return w1_and_ks(values[order[:half]], values[order[half: 2 * half]])


def parabolic_minimum(xs: np.ndarray, ys: np.ndarray) -> float:
    """Minimum of the sampled curve, refined with a parabola through three points."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    index = int(np.argmin(ys))
    if index == 0 or index == len(xs) - 1:
        return float(xs[index])
    x0, x1, x2 = xs[index - 1], xs[index], xs[index + 1]
    y0, y1, y2 = ys[index - 1], ys[index], ys[index + 1]
    denominator = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
    if abs(denominator) < 1e-15:
        return float(x1)
    offset = 0.5 * ((x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)) / denominator
    return float(x1 + offset)



def upsilon_1s_readout(model, prior_path: Path, device, *, events: int, seed: int) -> dict:
    """Held-out Upsilon 1S Gaussian-equivalent peak (memory 1.69 convention).

    Whole-prior decode, component 0 selected AFTER decoding, binned least-squares
    Gaussian + linear fit on the project's 20 MeV bins; Upsilon never enters training.
    """
    import h5py

    with h5py.File(prior_path, "r") as handle:
        data = handle["FDL/zData"][:].astype(np.float64)
        component = handle["FDL/component_id"][:]
    if events:
        data, component = data[:events], component[:events]
    data = data.reshape(-1, 2, 4)
    in_signal = component == 0
    torch.manual_seed(int(seed))
    decoded = component_test.decode(model, data, device)
    decoded_mass = component_test.mass_of(decoded)
    signal = decoded_mass[in_signal]
    counts, _ = np.histogram(signal, bins=UPSILON_EDGES)
    fit = component_test.fit_gaussian_plus_line(counts, UPSILON_EDGES)
    cms_sigma = float(component_test.CMS_FIT["1S"]["sigma"])
    return {
        "sigma_gev": float(fit["sigma_gev"]),
        "sigma_over_cms": float(fit["sigma_gev"] / cms_sigma),
        "sigma_mev": float(fit["sigma_gev"] * 1e3),
        "cms_sigma_mev": float(cms_sigma * 1e3),
        "n_signal_events": int(in_signal.sum()),
        "fit_mass_gev": float(fit.get("mass_gev", float("nan"))),
        "robust_half_width_mev": float(component_test.robust_half_width(signal) * 1e3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_J_structscale" / "best_model.pt",
        help="structured-scale run whose decoder supplies the response (any trained checkpoint of the arm)",
    )
    parser.add_argument(
        "--scorecard",
        type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs")
        / "cms_Joint"
        / "bench_information"
        / "run_j_readout"
        / "scorecard_kneeAmp"
        / "scorecard.json",
        help="scorecard that defines the required widths (data-driven)",
    )
    parser.add_argument("--scales", default="0.80,0.90,1.00,1.10,1.20")
    parser.add_argument("--events", type=int, default=2000, help="fixed-z events per region")
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--marginal-events", type=int, default=100000,
                        help="cap on CMS x_test events used in the marginal W1/KS scan")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--z-source", choices=("filtered", "prior"), default="filtered")
    parser.add_argument("--skip-upsilon", action="store_true",
                        help="skip the held-out Upsilon 1S readout phase")
    parser.add_argument("--upsilon-prior", type=Path, default=UPSILON_PRIOR_DEFAULT)
    parser.add_argument("--upsilon-events", type=int, default=100000,
                        help="cap on whole-prior events for the 1S readout")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="default outputs/cms_Joint/structured_width_ladder[_prior]",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    model, _checkpoint, config = load_frozen_model(args.checkpoint, device)
    model.eval()
    resolved = resolve_joint_config(config)
    arrays, _cache_info, _region_configs, _pairs = load_joint_regions(
        resolved, num_samples=None, use_cache=True, log=lambda message: None
    )
    ensembles, ensemble_provenance = load_z_ensemble(args, resolved, arrays)
    cms_masses: dict[str, np.ndarray] = {}
    identity: dict[str, dict[str, float]] = {}
    for region in REGIONS:
        x = np.asarray(arrays[region]["x_test"], dtype=np.float64)
        if len(x) > args.marginal_events:
            x = x[np.random.default_rng(args.seed + 7).choice(len(x), args.marginal_events, replace=False)]
        cms_masses[region] = mass8(x)
        identity[region] = w1_and_ks(mass8(np.asarray(ensembles[region])), cms_masses[region])
    print("[identity] raw z vs CMS x mass W1/KS: "
          + ", ".join(f"{region} {identity[region]['w1_gev'] * 1e3:.3f} MeV / {identity[region]['ks']:.3f}"
                      for region in REGIONS))
    required = required_widths(args.scorecard)
    scales = [float(value) for value in args.scales.split(",") if value.strip()]

    parameters = structured_scale_parameters(model)
    if len(parameters) != 1:
        raise SystemExit(
            f"expected exactly one structured amplitude parameter, found {sorted(parameters)}"
        )
    parameter = next(iter(parameters.values()))
    if parameter.numel() != 1:
        raise SystemExit("this ladder assumes the global (one-scalar) amplitude mode")
    print(f"model: {args.checkpoint}")
    print(f"z ensemble: {args.z_source}; events per region: "
          f"{ {region: len(ensembles[region]) for region in REGIONS} }")
    print(f"required widths: {json.dumps(required)}")

    rows: dict[str, list[dict]] = {region: [] for region in REGIONS}
    upsilon_rows: list[dict] = []
    for scale in scales:
        with torch.no_grad():
            parameter.data.fill_(float(scale))
        for region in REGIONS:
            matrix, injected = decode_with_sigma(
                model,
                ensembles[region],
                draws=args.draws,
                batch_size=args.batch_size,
                device=device,
                seed=args.seed,
            )
            stats = within_z_stats(matrix)
            target = required[region]
            record = {
                "scale": float(scale),
                **stats,
                "injected_logpt_rms": injected.get("combined"),
                "injected_logpt_rms_per_step": {
                    key: value for key, value in injected.items() if key != "combined"
                },
                "std_ratio": stats["within_std_mean_gev"] / target["required_std_gev"],
                "robust_ratio": stats["within_robust_median_gev"] / target["required_robust_gev"],
                "implied_scale_std": float(
                    scale * target["required_std_gev"] / stats["within_std_mean_gev"]
                ),
                "implied_scale_robust": float(
                    scale * target["required_robust_gev"] / stats["within_robust_median_gev"]
                ),
            }
            decoded_masses = matrix.ravel()
            marginal = w1_and_ks(decoded_masses, cms_masses[region])
            record["marginal_w1_gev"] = marginal["w1_gev"]
            record["marginal_ks"] = marginal["ks"]
            rows[region].append(record)
            print(
                f"  s={scale:.3f} {region:>5s}: std {stats['within_std_mean_gev'] * 1e3:8.3f} MeV "
                f"(x{record['std_ratio']:.3f}) robust {stats['within_robust_median_gev'] * 1e3:8.3f} MeV "
                f"(x{record['robust_ratio']:.3f}) implied s(std)={record['implied_scale_std']:.3f} "
                f"implied s(robust)={record['implied_scale_robust']:.3f}"
            )
        if not args.skip_upsilon:
            upsilon = upsilon_1s_readout(
                model,
                args.upsilon_prior,
                device,
                events=args.upsilon_events,
                seed=args.seed,
            )
            upsilon_rows.append({"scale": float(scale), **upsilon})
            print(
                f"  s={scale:.3f} upsilon1s: 1S sigma {upsilon['sigma_mev']:.2f} MeV = "
                f"{upsilon['sigma_over_cms']:.3f} x CMS"
            )

    # Linearity check: delivered width should be proportional to the scale (K constant).
    linearity: dict[str, dict] = {}
    for region in REGIONS:
        scale_values = np.asarray([row["scale"] for row in rows[region]])
        for field, label in (
            ("within_std_mean_gev", "std"),
            ("within_robust_median_gev", "robust"),
        ):
            delivered = np.asarray([row[field] for row in rows[region]])
            k = float(np.dot(scale_values, delivered) / np.dot(scale_values, scale_values))
            residual = delivered - k * scale_values
            linearity.setdefault(region, {})[label] = {
                "K_per_unit_scale_gev": k,
                "relative_rms_residual": float(np.sqrt(np.mean(residual**2)) / np.mean(delivered)),
            }

    data_driven: dict[str, dict] = {}
    for region in REGIONS:
        scale_values = np.asarray([row["scale"] for row in rows[region]])
        w1_values = np.asarray([row["marginal_w1_gev"] for row in rows[region]])
        ks_values = np.asarray([row["marginal_ks"] for row in rows[region]])
        data_driven[region] = {
            "marginal_w1_min_scale": parabolic_minimum(scale_values, w1_values),
            "marginal_ks_min_scale": parabolic_minimum(scale_values, ks_values),
            "w1_at_scales_gev": {
                f"{row['scale']:.3f}": row["marginal_w1_gev"] for row in rows[region]
            },
            "ks_at_scales": {f"{row['scale']:.3f}": row["marginal_ks"] for row in rows[region]},
            "cms_x_split_half_floor": split_half_floor(cms_masses[region]),
            "identity_z_vs_cms_x": identity[region],
        }
    upsilon_summary: dict = {}
    if upsilon_rows:
        upsilon_scales = np.asarray([row["scale"] for row in upsilon_rows])
        upsilon_ratios = np.asarray([row["sigma_over_cms"] for row in upsilon_rows])
        implied_upsilon = float(np.median(upsilon_scales / upsilon_ratios))
        ratio_coefficient = float(
            np.dot(upsilon_scales, upsilon_ratios) / np.dot(upsilon_scales, upsilon_scales)
        )
        residual = upsilon_ratios - ratio_coefficient * upsilon_scales
        upsilon_summary = {
            "rows": upsilon_rows,
            "implied_scale_1S_target": implied_upsilon,
            "one_s_over_cms_per_unit_scale": ratio_coefficient,
            "relative_rms_residual": float(
                np.sqrt(np.mean(residual**2)) / np.mean(upsilon_ratios)
            ),
            "cms_1s_sigma_mev": float(component_test.CMS_FIT["1S"]["sigma"] * 1e3),
            "caveat": "Upsilon is a held-out readout here: it is not used in any fit or scan, "
                      "and its value is measured at each scale with the project's 1.69 fitter",
        }
    summary = {}
    for region in REGIONS:
        summary[region] = {
            "implied_scale_std_values": sorted(
                round(row["implied_scale_std"], 5) for row in rows[region]
            ),
            "implied_scale_robust_values": sorted(
                round(row["implied_scale_robust"], 5) for row in rows[region]
            ),
        }
    implied_std = {region: np.median([row["implied_scale_std"] for row in rows[region]]) for region in REGIONS}
    implied_robust = {region: np.median([row["implied_scale_robust"] for row in rows[region]]) for region in REGIONS}
    spread_std = float(max(implied_std.values()) / min(implied_std.values()))
    spread_robust = float(max(implied_robust.values()) / min(implied_robust.values()))
    # Best single scale under each convention: minimise the worst relative deviation.
    def best_scale(implied: dict[str, float]) -> dict[str, float]:
        candidates = np.linspace(0.5, 2.0, 15001)
        worst = np.max(
            [np.abs(np.log(candidates / implied[region])) for region in REGIONS], axis=0
        )
        index = int(np.argmin(worst))
        chosen = float(candidates[index])
        return {
            "scale": chosen,
            "worst_relative_deviation": float(np.exp(worst[index]) - 1.0),
            "ratios": {
                region: float(chosen / implied[region]) for region in REGIONS
            },
        }
    best_single = {
        "std_convention": best_scale(implied_std),
        "robust_convention": best_scale(implied_robust),
    }
    if upsilon_summary:
        best_std_scale = best_single["std_convention"]["scale"]
        upsilon_scales = np.asarray([row["scale"] for row in upsilon_rows])
        upsilon_ratios = np.asarray([row["sigma_over_cms"] for row in upsilon_rows])
        ratios_at_best = float(
            np.interp(best_std_scale, upsilon_scales, upsilon_ratios,
                      left=upsilon_ratios[0], right=upsilon_ratios[-1])
        )
        upsilon_summary["one_s_at_in_domain_best_scale"] = {
            "scale": best_std_scale,
            "one_s_over_cms": ratios_at_best,
        }
        upsilon_summary["inconsistency_factor_1S_vs_in_domain"] = float(
            upsilon_summary["implied_scale_1S_target"] / best_std_scale
        )
        print(f"  upsilon 1S implied scale for 1S/CMS=1: {upsilon_summary['implied_scale_1S_target']:.4f}; "
              f"at the in-domain best scale {best_std_scale:.4f} the 1S reads {ratios_at_best:.3f} x CMS; "
              f"inconsistency factor {upsilon_summary['inconsistency_factor_1S_vs_in_domain']:.3f}x")
    payload = {
        "question": "does a single calibrated amplitude scale have a self-consistent width "
                    "target on the CMS marginal, and is the target convention or the shape the problem?",
        "checkpoint": str(args.checkpoint),
        "scorecard": str(args.scorecard),
        "z_ensemble": ensemble_provenance,
        "required_widths": required,
        "scales": scales,
        "rows": rows,
        "linearity": linearity,
        "implied_scale": {"std_convention": implied_std, "robust_convention": implied_robust},
        "data_driven_scale_from_cms_marginal": data_driven,
        "spread": {"std_convention": spread_std, "robust_convention": spread_robust},
        "best_single_scale": best_single,
        "upsilon_1s_held_out": upsilon_summary,
        "labels": "artifact-measured; the decoder is structural, so these are exact delivered "
                  "widths of the frozen response, not a training readout",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "caveats": [
            "required widths are the project's data-driven quadrature estimates "
            "(x_test vs z_test), documented in the scorecard",
            "the 'prior' z ensemble is the scorecard's raw-prior convention and is not the "
            "training ensemble; it is included to separate ensemble from convention effects",
            "Upsilon is not touched here (it is the held-out readout region)",
        ],
    }
    print("\nimplied single scale (median over grid):")
    for region in REGIONS:
        print(f"  {region}: std {implied_std[region]:.4f}  robust {implied_robust[region]:.4f}")
    print(f"  spread across regions: std {spread_std:.4f}x  robust {spread_robust:.4f}x")
    for region in REGIONS:
        print(f"  data-driven scale from CMS marginal, {region}: "
              f"W1-min {data_driven[region]['marginal_w1_min_scale']:.4f}  "
              f"KS-min {data_driven[region]['marginal_ks_min_scale']:.4f}  "
              f"(identity W1 {identity[region]['w1_gev'] * 1e3:.2f} MeV, "
              f"split-half floor {data_driven[region]['cms_x_split_half_floor']['w1_gev'] * 1e3:.2f} MeV)")
    print(f"  best single scale: std {payload['best_single_scale']['std_convention']['scale']:.4f} "
          f"(worst dev {payload['best_single_scale']['std_convention']['worst_relative_deviation']:.3f}), "
          f"robust {payload['best_single_scale']['robust_convention']['scale']:.4f} "
          f"(worst dev {payload['best_single_scale']['robust_convention']['worst_relative_deviation']:.3f})")

    output_dir = args.output_dir
    if output_dir is None:
        suffix = "" if args.z_source == "filtered" else "_prior"
        output_dir = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / f"structured_width_ladder{suffix}"
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )

    markdown = [
        "# CMS structured-width K ladder",
        "",
        f"*created {payload['created_utc']}; checkpoint `{args.checkpoint}`; "
        f"z ensemble **{args.z_source}**; {args.events} events x {args.draws} draws per region.*",
        "",
        "The response is structural (`x = z + s*kernel_floor*noise`), so these are exact delivered",
        "widths at each scale - no training is involved. Required widths are the project's",
        "data-driven values from the response scorecard.",
        "",
    ]
    for region in REGIONS:
        markdown += [
            f"## {region}",
            "",
            "| scale | within-z std [MeV] | std/required | within-z robust [MeV] | robust/required | implied s (std) | implied s (robust) |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in rows[region]:
            markdown.append(
                f"| {row['scale']:.3f} | {row['within_std_mean_gev'] * 1e3:.3f} | "
                f"{row['std_ratio']:.3f} | {row['within_robust_median_gev'] * 1e3:.3f} | "
                f"{row['robust_ratio']:.3f} | {row['implied_scale_std']:.3f} | "
                f"{row['implied_scale_robust']:.3f} |"
            )
        linear = linearity[region]
        markdown += [
            "",
            f"*linearity:* K_std = {linear['std']['K_per_unit_scale_gev'] * 1e3:.3f} MeV per unit scale "
            f"(rel. rms residual {linear['std']['relative_rms_residual'] * 100:.2f}%), "
            f"K_robust = {linear['robust']['K_per_unit_scale_gev'] * 1e3:.3f} MeV "
            f"({linear['robust']['relative_rms_residual'] * 100:.2f}%).",
            "",
        ]
    markdown += [
        "## Data-driven scale from the CMS marginal",
        "",
        "The CMS x_test mass marginal is the only data-side handle on the width (no truth partner).",
        "For each scale the decoded marginal D(z) is compared with it by W1 and K-S; the minimum",
        "over the scan is a data-driven estimate of the scale.",
        "",
        "| region | W1-min scale | KS-min scale | identity W1 [MeV] | CMS split-half floor W1 [MeV] |",
        "|---|---|---|---|---|",
    ]
    for region in REGIONS:
        block = data_driven[region]
        markdown.append(
            f"| {region} | {block['marginal_w1_min_scale']:.4f} | {block['marginal_ks_min_scale']:.4f} | "
            f"{identity[region]['w1_gev'] * 1e3:.3f} | {block['cms_x_split_half_floor']['w1_gev'] * 1e3:.3f} |"
        )
    if upsilon_summary:
        markdown += [
            "",
            "## Held-out Upsilon 1S readout (never used in any fit or scan)",
            "",
            "| scale | 1S sigma [MeV] | 1S / CMS |",
            "|---|---|---|",
        ]
        for row in upsilon_rows:
            markdown.append(
                f"| {row['scale']:.3f} | {row['sigma_mev']:.2f} | {row['sigma_over_cms']:.3f} |"
            )
        markdown += [
            "",
            f"*1S/CMS per unit scale:* {upsilon_summary['one_s_over_cms_per_unit_scale']:.4f} "
            f"(rel. rms residual {upsilon_summary['relative_rms_residual'] * 100:.2f}%); "
            f"implied scale for 1S/CMS=1: **{upsilon_summary['implied_scale_1S_target']:.4f}**.",
            "",
            f"At the in-domain best scale ({upsilon_summary['one_s_at_in_domain_best_scale']['scale']:.4f}) "
            f"the held-out 1S reads **{upsilon_summary['one_s_at_in_domain_best_scale']['one_s_over_cms']:.3f} x CMS**; "
            f"the inconsistency factor between the 1S target and the in-domain requirement set is "
            f"**{upsilon_summary['inconsistency_factor_1S_vs_in_domain']:.3f}x**.",
        ]
    markdown += [
        "",
        "## Read",
        "",
        f"- implied single scale, std convention: "
        + ", ".join(f"{region} {implied_std[region]:.4f}" for region in REGIONS)
        + f"; spread **{spread_std:.3f}x**",
        f"- implied single scale, robust convention: "
        + ", ".join(f"{region} {implied_robust[region]:.4f}" for region in REGIONS)
        + f"; spread **{spread_robust:.3f}x**",
        f"- best single scale: std "
        f"**{payload['best_single_scale']['std_convention']['scale']:.4f}** "
        f"(worst deviation {payload['best_single_scale']['std_convention']['worst_relative_deviation'] * 100:.1f}%), "
        f"robust **{payload['best_single_scale']['robust_convention']['scale']:.4f}** "
        f"(worst deviation {payload['best_single_scale']['robust_convention']['worst_relative_deviation'] * 100:.1f}%)",
        "",
        "A spread near 1 means one scale can satisfy the requirements in that convention; a large",
        "spread means the requirement set itself is inconsistent with one scale, and the shape or",
        "the convention (std vs robust, filtered vs raw-prior ensemble) is the thing to fix.",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
