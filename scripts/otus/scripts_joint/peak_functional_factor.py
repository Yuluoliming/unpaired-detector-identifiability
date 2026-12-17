#!/usr/bin/env python
"""Measure the factor that turns a per-muon resolution into the OBSERVED peak width.

Why this replaces `G = 0.705`. Section 1.58 measured the anchor binding correctly
and producing a 1S peak 39 % too wide. The reason is a functional mismatch: the
anchor states its target as a per-muon log-pT resolution, linked to the measured
pair-mass width through `G = 0.705`, while the observable is a Gaussian-equivalent
PEAK width. Section 1.51 measured that the peak runs 1.25-1.4x the robust width of
the same response, so `G` links the wrong pair of functionals.

Cross-check on the arms already run, which is what this probe has to reproduce:

    the hand-calibrated kernel+10 % arm (Run_H_kneeAmp) injects a total per-muon
    resolution of 0.016141 at J/psi and delivers a CORRECT peak (0.995 x CMS);
    the anchor's derived target is 0.010898, i.e. 1.481x SMALLER.
    The anchor drove the per-muon resolution to its own target and the peak came
    out 1.39x CMS - the same factor, inverted.

So the quantity to measure is

    K = (Gaussian peak width of the detector response) / (per-muon log-pT sigma)

on the paired Delphes bench, using the SAME Gaussian-plus-line fitter that
`upsilon_component_response_test.py` applies to the CMS data. That makes `K` a
measured number equivalent to `G` in kind - one constant - while linking the
functionals that are actually compared.

How the two parts are isolated on a paired sample:
  * the per-muon sigma comes from `log(pT_reco / pT_truth)`;
  * the detector-only peak width comes from fitting the pair-mass distribution of
    `reco` AND of `truth` separately with the same fitter, then subtracting the
    two in quadrature. Fitting `reco` alone would fold in the resonance's own
    width and overstate the response.

Run::

    python scripts_joint/peak_functional_factor.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
                  Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from paired_pilot_audit import kinematics  # noqa: E402

PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
SAMPLES = {"jpsi": 3.0969, "upsilon1s": 9.4603}


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


def gaussian_plus_line(counts: np.ndarray, edges: np.ndarray) -> tuple[float, float, float]:
    """Same estimator `upsilon_component_response_test.py` uses on CMS.

    Returns (sigma, mu, chi2_per_dof). The width is scanned on a grid with the
    line solved linearly, which is the form the CMS-side fit uses.
    """
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    x, y = centres[keep], counts[keep].astype(np.float64)
    weight = 1.0 / np.sqrt(np.maximum(y, 1.0))
    centre_guess = float(x[np.argmax(y)])
    span = float(x[-1] - x[0])

    def solve(mu, sigma):
        columns = [np.exp(-0.5 * ((x - mu) / sigma) ** 2), np.ones_like(x), x - centre_guess]
        matrix = np.stack(columns, axis=1) * weight[:, None]
        coefficients, *_ = np.linalg.lstsq(matrix, y * weight, rcond=None)
        residual = matrix @ coefficients - y * weight
        return float(residual @ residual)

    best = None
    for mu in np.linspace(centre_guess - 0.10 * span, centre_guess + 0.10 * span, 41):
        for sigma in np.linspace(0.02 * span, 0.35 * span, 40):
            chi2 = solve(mu, sigma)
            if best is None or chi2 < best[0]:
                best = (chi2, mu, sigma)
    chi2, mu, sigma = best
    for mu2 in np.linspace(mu - 0.01 * span, mu + 0.01 * span, 9):
        for s2 in np.linspace(max(sigma - 0.01 * span, 1e-5), sigma + 0.01 * span, 9):
            value = solve(mu2, s2)
            if value < chi2:
                chi2, mu, sigma = value, mu2, s2
    dof = max(len(x) - 3, 1)
    return float(sigma), float(mu), float(chi2) / dof


def fit_width(values: np.ndarray, *, bin_mev: float, window: tuple[float, float],
              trim: float) -> tuple[float, float]:
    """Peak sigma of `values` on a window trimmed to `trim` in half-width."""
    centre = float(np.median(values))
    low, high = centre - trim, centre + trim
    selected = values[(values >= low) & (values <= high)]
    edges = np.arange(low, high + 1e-9, bin_mev / 1000.0)
    counts, _ = np.histogram(selected, bins=edges)
    sigma, mu, chi2 = gaussian_plus_line(counts, edges)
    return sigma, chi2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-mev", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "peak_functional_factor")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "bin_mev": args.bin_mev, "samples": {}}
    print(f"bin width {args.bin_mev} MeV; fitter = the Gaussian-plus-line form used on CMS")

    with h5py.File(PAIRS, "r") as handle:
        for sample, mass in SAMPLES.items():
            if sample not in handle:
                continue
            keep = np.flatnonzero(handle[sample]["match_status"][:] == 0)
            truth = handle[sample]["truth"][:][keep].astype(np.float64)
            reco = handle[sample]["reco"][:][keep].astype(np.float64)
            pt_t, _ = kinematics(truth)
            pt_r, _ = kinematics(reco)
            sigma_l = float(np.std(np.log(pt_r / pt_t)))

            # detector-only peak width: fit reco and truth, subtract in quadrature
            # trim proportional to the resonance (a few % of the mass)
            trim = mass * 0.04
            sigma_reco, chi2_reco = fit_width(mass_of(reco), bin_mev=args.bin_mev,
                                              window=(mass - trim, mass + trim), trim=trim)
            sigma_truth, chi2_truth = fit_width(mass_of(truth), bin_mev=args.bin_mev,
                                                window=(mass - trim, mass + trim), trim=trim)
            detector = math.sqrt(max(sigma_reco ** 2 - sigma_truth ** 2, 0.0))

            # the two candidate factors, for the record
            entry = {
                "mass_gev": mass,
                "n_pairs": int(len(truth)),
                "sigma_per_muon_logpt": sigma_l,
                "sigma_peak_reco_gev": sigma_reco,
                "sigma_peak_truth_gev": sigma_truth,
                "sigma_peak_detector_gev": detector,
                "chi2_per_dof_reco": chi2_reco,
                "chi2_per_dof_truth": chi2_truth,
                "K_peak_over_per_muon": detector / sigma_l if sigma_l > 0 else float("nan"),
                "required_sigma_l": detector / sigma_l if sigma_l > 0 else float("nan"),
                "relative_resolution": detector / mass,
            }
            # the number the anchor needs: required per-muon sigma = rel res / K
            entry["anchor_factor"] = entry["K_peak_over_per_muon"]
            report["samples"][sample] = entry
            print(f"\n{sample}: n={len(truth)}")
            print(f"   per-muon sigma            {sigma_l:.5f}")
            print(f"   peak sigma, reco          {sigma_reco*1000:8.2f} MeV (chi2/dof {chi2_reco:.2f})")
            print(f"   peak sigma, truth         {sigma_truth*1000:8.2f} MeV (chi2/dof {chi2_truth:.2f})")
            print(f"   peak sigma, detector      {detector*1000:8.2f} MeV")
            print(f"   relative resolution       {entry['relative_resolution']:.6f}")
            print(f"   K = peak / per-muon       {entry['K_peak_over_per_muon']:.4f}   "
                  f"(compare G = 0.705)")

    factors = [row["K_peak_over_per_muon"] for row in report["samples"].values()
               if np.isfinite(row["K_peak_over_per_muon"])]
    if factors:
        K = float(np.mean(factors))
        spread = (max(factors) / min(factors)) if len(factors) > 1 else 1.0
        report["K_mean"] = K
        report["K_spread"] = float(spread)
        report["G_current"] = 0.705
        report["ratio_K_over_G"] = K / 0.705
        print(f"\nK = {K:.4f} (spread {spread:.3f} across samples)")
        print(f"current G = 0.705 -> the anchor's per-muon target is "
              f"{K/0.705:.3f}x too small")
        print("\ncross-check: the hand-calibrated arm injects 0.016141 at J/psi and "
              "delivers a correct peak;")
        print(f"            the anchor's derived target was 0.010898, ratio "
              f"{0.016141/0.010898:.3f}")

    (output_dir / "peak_functional_factor.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
