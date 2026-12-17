#!/usr/bin/env python
"""Canonical width readout for a finished run (plan A and any structured-response arm).

Reads a run's best checkpoint and reports the canonical width numbers fixed in
``docs/width_estimator_decision_2026-10-19.md``:

* required widths recomputed from the cached test split;
* delivered variance-consistent conditional RMS on the full test split, bootstrap CI over events,
  trimmed RMS (top 1 % per-event variance dropped) as the tail sensitivity, plus the mean-std
  diagnostic and the robust cross-check;
* canonical ratio ``sigma_noise_only_over_required`` per region;
* the held-out Upsilon 1S fitted peak sigma (read only here, never in training).

The readout is exact for a structural decoder; for a trained structured-scale arm it verifies that
encoder training did not move the response (it cannot: the decoder's only parameter is the frozen
amplitude).

Run::

    conda run --no-capture-output -n cms python scripts_joint/canonical_width_readout.py --run-dir outputs/cms_Joint/Run_A_inDomainCalib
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
from joint_model import structured_scale_parameters, structured_scale_report  # noqa: E402

REGIONS = ("jpsi", "z")
DRAWS = 32
TRIM_FRACTION = 0.01
BOOTSTRAP = 300


def robust_half_width(values: np.ndarray) -> float:
    q16, q84 = np.quantile(values, [0.16, 0.84])
    return float((q84 - q16) / 2.0)


def bootstrap_rms(per_event_var: np.ndarray, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(per_event_var)
    draws = np.array([
        np.sqrt(np.mean(per_event_var[rng.integers(0, n, n)])) for _ in range(BOOTSTRAP)
    ])
    return (
        float(np.sqrt(np.mean(per_event_var))),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    checkpoint = run_dir / "best_model.pt"
    if not checkpoint.exists():
        candidates = sorted(run_dir.glob("best_*stage1*.pt"))
        if not candidates:
            raise SystemExit(f"no checkpoint in {run_dir}")
        checkpoint = candidates[0]
    device = torch.device(args.device)
    model, _checkpoint, config = ladder.load_frozen_model(str(checkpoint), device)
    model.eval()
    resolved = ladder.resolve_joint_config(config)
    arrays, _cache_info, _region_configs, _pairs = ladder.load_joint_regions(
        resolved, num_samples=None, use_cache=True, log=lambda message: None
    )
    scale_report = structured_scale_report(model)
    print(f"run: {run_dir.name}")
    print(f"structured amplitude: {json.dumps(scale_report)}")

    payload: dict = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "structured_amplitude": scale_report,
        "canonical_estimator": "variance-consistent conditional RMS "
                               "(sigma_noise_only) vs required_std; full test split; 32 draws; "
                               "bootstrap CI + trimmed sensitivity",
        "labels": "artifact-measured (retained run checkpoint + cached CMS splits)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "regions": {},
    }

    for region in REGIONS:
        x = ladder.mass8(np.asarray(arrays[region]["x_test"], dtype=np.float64))
        z = ladder.mass8(np.asarray(arrays[region]["z_test"], dtype=np.float64))
        required_std = float(np.sqrt(max(np.var(x) - np.var(z), 0.0)))
        required_robust = float(
            np.sqrt(max(robust_half_width(x) ** 2 - robust_half_width(z) ** 2, 0.0))
        )
        matrix, _sigma = ladder.decode_with_sigma(
            model, np.asarray(arrays[region]["z_test"], dtype=np.float64),
            draws=DRAWS, batch_size=8192, device=device, seed=args.seed,
        )
        per_event_var = matrix.var(axis=1, ddof=1)
        per_event_std = np.sqrt(per_event_var)
        trimmed = np.sort(per_event_var)[: len(per_event_var) - int(TRIM_FRACTION * len(per_event_var))]
        rms, rms_lo, rms_hi = bootstrap_rms(per_event_var, args.seed + 1)
        robust = float(np.median([robust_half_width(row) for row in matrix]))
        block = {
            "n_x_test": int(len(x)),
            "n_z_test": int(len(z)),
            "required_std_gev": required_std,
            "required_robust_gev": required_robust,
            "delivered_rms_gev": rms,
            "delivered_rms_ci_gev": [rms_lo, rms_hi],
            "canonical_ratio": rms / required_std,
            "canonical_ratio_ci": [rms_lo / required_std, rms_hi / required_std],
            "delivered_rms_trimmed_gev": float(np.sqrt(np.mean(trimmed))),
            "trimmed_ratio": float(np.sqrt(np.mean(trimmed)) / required_std),
            "mean_std_gev": float(per_event_std.mean()),
            "mean_std_ratio": float(per_event_std.mean() / required_std),
            "robust_median_gev": robust,
            "robust_ratio_cross_check": robust / required_robust,
            "per_event_var_quantiles": {
                "q50": float(np.quantile(per_event_var, 0.5)),
                "q90": float(np.quantile(per_event_var, 0.90)),
                "q99": float(np.quantile(per_event_var, 0.99)),
                "max": float(np.max(per_event_var)),
            },
        }
        payload["regions"][region] = block
        print(f"  {region}: canonical {block['canonical_ratio']:.4f} "
              f"[{block['canonical_ratio_ci'][0]:.4f},{block['canonical_ratio_ci'][1]:.4f}] "
              f"trimmed {block['trimmed_ratio']:.4f} mean-std {block['mean_std_ratio']:.4f} "
              f"robust {block['robust_ratio_cross_check']:.4f}")

    upsilon = ladder.upsilon_1s_readout(
        model, ladder.UPSILON_PRIOR_DEFAULT, device, events=60000, seed=args.seed
    )
    payload["upsilon_1s_held_out"] = upsilon
    print(f"  Upsilon 1S (held out): {upsilon['sigma_over_cms']:.4f} x CMS "
          f"({upsilon['sigma_mev']:.2f} MeV)")

    in_band = {
        region: bool(0.9 <= payload["regions"][region]["canonical_ratio"] <= 1.1)
        for region in REGIONS
    }
    payload["acceptance"] = {
        "band": [0.9, 1.1],
        "canonical_ratio_in_band": in_band,
        "all_regions_in_band": bool(all(in_band.values())),
        "tail_sensitivity_pp": {
            region: float(100.0 * (payload["regions"][region]["trimmed_ratio"]
                                   - payload["regions"][region]["canonical_ratio"]))
            for region in REGIONS
        },
        "statement": "canonical ratio inside [0.9,1.1] for both in-domain regions; the trimmed "
                     "sensitivity is reported separately as the tail systematic",
    }
    output_dir = args.output_dir or (run_dir / "canonical_readout")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    markdown = [
        f"# Canonical width readout - {run_dir.name}",
        "",
        f"*{payload['created_utc']}; checkpoint `{checkpoint.name}`; finite-sample discipline: "
        f"{DRAWS} draws, {BOOTSTRAP} bootstrap resamples, top 1 % trim.*",
        "",
        "| region | canonical ratio [95% CI] | trimmed | mean-std (diag) | robust (cross) | "
        "required [MeV] | delivered RMS [MeV] |",
        "|---|---|---|---|---|---|---|",
    ]
    for region in REGIONS:
        block = payload["regions"][region]
        markdown.append(
            f"| {region} | {block['canonical_ratio']:.4f} "
            f"[{block['canonical_ratio_ci'][0]:.4f},{block['canonical_ratio_ci'][1]:.4f}] | "
            f"{block['trimmed_ratio']:.4f} | {block['mean_std_ratio']:.4f} | "
            f"{block['robust_ratio_cross_check']:.4f} | {block['required_std_gev'] * 1e3:.3f} | "
            f"{block['delivered_rms_gev'] * 1e3:.3f} |"
        )
    markdown += [
        "",
        f"**Held-out Upsilon 1S:** {upsilon['sigma_over_cms']:.4f} x CMS "
        f"({upsilon['sigma_mev']:.2f} MeV).",
        "",
        f"**Acceptance:** canonical ratio in [0.9,1.1] on both in-domain regions: "
        f"{payload['acceptance']['all_regions_in_band']}; tail sensitivity "
        + ", ".join(f"{region} {value:+.2f} pp" for region, value in
                    payload["acceptance"]["tail_sensitivity_pp"].items())
        + ".",
    ]
    (output_dir / "RESULTS.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
