#!/usr/bin/env python
"""Re-derive the J/psi resolution with the SAME chain used for the Upsilon(1S).

Why this exists. The kernel's hand calibration (memory 1.51) is a compromise
because the two CMS references disagree by 22 % in how the RELATIVE resolution
scales from 3.1 to 9.5 GeV:

    CMS requirements    sigma_m/m :  J/psi 0.007688, Upsilon 0.008923  -> ratio 1.161
    Delphes per-muon    log-pT    :  J/psi 0.01810,  Upsilon 0.01718   -> ratio 0.949

But the two references were not obtained the same way:

    Upsilon 84.42 +- 3.12 MeV   OUR OWN three-Gaussian fit to CMS record 5206
                                (experiments/cms_upsilon/plot_upsilon.py)
    J/psi   28.06 MeV           the STD of the CMS x-space mass distribution,
                                from noise_budget.json - a dispersion, not a peak fit
                                (docs/calibration_target_2026-10-04.md reading A,
                                 which itself notes "no J/psi fit exists here")

A std and a fitted Gaussian sigma are different functionals of the same
distribution (measured in section 1.51: the peak runs 1.25-1.4x the robust
width). So the 22 % could be an analysis artefact rather than physics.

What this does. Reads the same CMS Open Data file the Upsilon chain uses
(Run2012BC_DoubleMuParked_Muons.root), applies the SAME event selection
(nMuon == 2, opposite sign), and fits the J/psi peak with the SAME least-squares
machinery, so the two references become comparable. It also returns the J/psi
dispersion (std and robust) on the identical sample, which is the number the
existing 28.06 came from, so both readings are produced side by side.

The full mass spectrum is cached to NPZ so the fits can be redone without
re-reading 2.1 GB.

Run::

    python scripts_joint/jpsi_resolution_same_chain.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint")):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

ROOT_FILE = Path(r"D:\otus_program_data\otus\data") / "Run2012BC_DoubleMuParked_Muons.root"
# The Upsilon chain's own constants, reused rather than re-invented.
UPSILON_MASS_RANGE = (8.5, 11.2)
PDG_MASSES = {"jpsi": 3.0969, "psi2s": 3.6861, "upsilon1s": 9.4603}
UPSILON_REFERENCE_MEV = 84.416     # our fit, cms_upsilon_fit_results.csv
UPSILON_REFERENCE_ERR_MEV = 3.118
CACHED_SPECTRUM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "jpsi_resolution" / "cms_masses.npz"


def load_masses(step_size: str = "100 MB") -> np.ndarray:
    """Every opposite-sign, exactly-two-muon mass, no mass cut.

    Same event selection as the Upsilon chain, PLUS the project's own muon cuts
    (`muon_pt_min: 3`, `muon_abs_eta_max: 2.4` for the J/psi region), applied to
    both muons. The MASS window is deliberately NOT applied: measuring a width
    inside a 120 MeV window measures the window, which is exactly how the
    original 28.06 MeV arose.
    """
    import awkward as ak
    import uproot

    branches = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"]
    chunks: list[np.ndarray] = []
    for arrays in uproot.iterate(f"{ROOT_FILE}:Events", branches, step_size=step_size,
                                 library="ak"):
        arrays = arrays[arrays["nMuon"] == 2]
        arrays = arrays[arrays["Muon_charge"][:, 0] != arrays["Muon_charge"][:, 1]]
        pt, eta, phi = arrays["Muon_pt"], arrays["Muon_eta"], arrays["Muon_phi"]
        # both muons above the pT floor and inside the tracker acceptance
        keep = (pt[:, 0] >= 3.0) & (pt[:, 1] >= 3.0) & (abs(eta[:, 0]) <= 2.4) & (
            abs(eta[:, 1]) <= 2.4)
        arrays, pt, eta, phi = arrays[keep], pt[keep], eta[keep], phi[keep]
        mass = arrays["Muon_mass"]
        px, py = pt * np.cos(phi), pt * np.sin(phi)
        pz = pt * np.sinh(eta)
        energy = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
        e0, e1 = (ak.to_numpy(energy[:, i]) for i in (0, 1))
        x0, x1 = (ak.to_numpy(px[:, i]) for i in (0, 1))
        y0, y1 = (ak.to_numpy(py[:, i]) for i in (0, 1))
        z0, z1 = (ak.to_numpy(pz[:, i]) for i in (0, 1))
        total_e, total_x, total_y, total_z = e0 + e1, x0 + x1, y0 + y1, z0 + z1
        squared = total_e**2 - total_x**2 - total_y**2 - total_z**2
        chunks.append(np.sqrt(np.clip(squared, 0.0, None)))
    return np.concatenate(chunks)


def fit_peak(counts: np.ndarray, edges: np.ndarray, *, peak_index: int,
             n_peaks: int, ref_mass: float, background: str) -> dict:
    """Least-squares Gaussians + straight-line background.

    The parameter vector is always ``[mean_1..mean_K, sigma_1..sigma_K, slope,
    intercept]`` of length ``2K + 2``; the two background columns are solved
    linearly for whatever the means and widths are, so the search is over
    ``2K`` non-linear parameters only. ``peak_index`` selects which Gaussian's
    sigma is reported. Same form as the Upsilon chain so the two scales are
    comparable.
    """
    del background  # only the straight-line form is used here
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    x, y = centres[keep], counts[keep].astype(np.float64)
    weight = 1.0 / np.sqrt(np.maximum(y, 1.0))

    def chi2_of(means: np.ndarray, sigmas: np.ndarray) -> tuple[float, np.ndarray]:
        if np.any(sigmas <= 1e-5):
            return math.inf, np.zeros(2)
        columns = [np.exp(-0.5 * ((x - mu) / sig) ** 2)
                   for mu, sig in zip(means, sigmas)]
        columns.append(x - ref_mass)
        columns.append(np.ones_like(x))
        matrix = np.stack(columns, axis=1) * weight[:, None]
        coefficients, *_ = np.linalg.lstsq(matrix, y * weight, rcond=None)
        residual = matrix @ coefficients - y * weight
        return float(residual @ residual), coefficients

    # seed the means on PDG-like spacing, then scan the shared starting width
    means = np.array([ref_mass * (1.19 ** index) for index in range(n_peaks)])
    best = None
    for width in np.linspace(15.0, 90.0, 76):
        sigmas = np.full(n_peaks, width / 1000.0)
        value, _ = chi2_of(means, sigmas)
        if best is None or value < best[0]:
            best = (value, means.copy(), sigmas.copy())
    value, means, sigmas = best

    # coordinate descent on each mean and each width
    for _ in range(6):
        improved = False
        for index in range(n_peaks):
            for target in (means, sigmas):
                span = abs(target[index]) * 0.01
                for direction in (+1.0, -1.0):
                    trial = target.copy()
                    trial[index] = abs(trial[index] + direction * span)
                    candidate, _ = chi2_of(means if target is sigmas else trial,
                                           trial if target is sigmas else sigmas)
                    if candidate < value - 1e-12:
                        value = candidate
                        if target is sigmas:
                            sigmas = trial
                        else:
                            means = trial
                        improved = True
        if not improved:
            break

    value, coefficients = chi2_of(means, sigmas)
    dof = max(len(x) - (2 * n_peaks + 2), 1)
    return {"sigma_mev": float(sigmas[peak_index]) * 1000.0,
            "mu_gev": float(means[peak_index]),
            "chi2": float(value), "dof": int(dof),
            "chi2_per_dof": float(value) / dof,
            "all_sigmas_mev": [float(v) * 1000.0 for v in sigmas],
            "all_mus_gev": [float(v) for v in means]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "jpsi_resolution")
    parser.add_argument("--bin-mev", type=float, default=10.0)
    parser.add_argument("--refresh", action="store_true",
                        help="re-read the ROOT file instead of the cached spectrum")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if CACHED_SPECTRUM.exists() and not args.refresh:
        masses = np.load(CACHED_SPECTRUM)["masses"]
        print(f"loaded cached spectrum: {len(masses):,} opposite-sign dimuons")
    else:
        if not ROOT_FILE.exists():
            raise FileNotFoundError(
                f"{ROOT_FILE} not found; the J/psi re-derivation needs the CMS Open "
                "Data file (CERN Open Data record 5206, Run2012BC_DoubleMuParked_Muons)"
            )
        print(f"reading {ROOT_FILE.name} (2.1 GB, this takes a few minutes)...")
        masses = load_masses()
        np.savez_compressed(CACHED_SPECTRUM, masses=masses)
        print(f"cached {len(masses):,} opposite-sign dimuons -> {CACHED_SPECTRUM}")

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "root_file": str(ROOT_FILE.name),
                    "selection": "nMuon == 2 and opposite sign (identical to the "
                                 "Upsilon chain in experiments/cms_upsilon/plot_upsilon.py)",
                    "n_opposite_sign_dimuons": int(len(masses)),
                    "upsilon_reference_mev": UPSILON_REFERENCE_MEV,
                    "upsilon_reference_err_mev": UPSILON_REFERENCE_ERR_MEV}

    # ---- reading A: the dispersion, which is where 28.06 came from
    print("\n== the dispersion reading (the origin of 28.06 MeV)")
    report["dispersion"] = {}
    for name, (low, high) in (
        # the project's own J/psi region window, verbatim from the config
        ("jpsi_project_window", (3.0369, 3.1569)),
        # a wide window, for comparison: if the two disagree the number is a
        # window artefact rather than a resolution
        ("jpsi_wide_window", (2.9, 3.3)),
        ("psi2s", (3.5, 3.9)),
        ("upsilon1s", UPSILON_MASS_RANGE),
    ):
        window = masses[(masses >= low) & (masses <= high)]
        if len(window) < 100:
            continue
        report["dispersion"][name] = {
            "window_gev": [low, high], "n": int(len(window)),
            "std_mev": float(window.std(ddof=1) * 1000.0),
            "robust_mev": float(np.subtract(*np.percentile(window, [84, 16])) / 2 * 1000.0),
            "mean_gev": float(window.mean()),
        }
        entry = report["dispersion"][name]
        print(f"  {name:20s} n {entry['n']:8d} | std {entry['std_mev']:8.2f} MeV | "
              f"robust {entry['robust_mev']:8.2f} MeV")

    # ---- reading G: the fitted peak, done with the same fitter for both scales
    print("\n== the fitted-peak reading (the origin of 84.42 MeV)")
    report["fitted_peak"] = {}
    for name, (low, high), n_peaks, ref in (
        ("jpsi", (2.80, 3.45), 1, PDG_MASSES["jpsi"]),
        ("jpsi_psi2s", (2.80, 3.90), 2, PDG_MASSES["jpsi"]),
        ("upsilon1s", (8.5, 11.2), 3, PDG_MASSES["upsilon1s"]),
    ):
        window = masses[(masses >= low) & (masses <= high)]
        if len(window) < 500:
            print(f"  {name:11s} skipped, only {len(window)} events")
            continue
        edges = np.arange(low, high + 1e-9, args.bin_mev / 1000.0)
        counts, _ = np.histogram(window, bins=edges)
        fit = fit_peak(counts, edges, peak_index=0, n_peaks=n_peaks, ref_mass=ref,
                       background="line")
        fit["n"] = int(len(window))
        fit["window_gev"] = [low, high]
        report["fitted_peak"][name] = fit
        print(f"  {name:11s} n {fit['n']:8d} | peak sigma {fit['sigma_mev']:7.2f} MeV "
              f"(mu {fit['mu_gev']:.4f}) | chi2/dof {fit['chi2_per_dof']:.2f}"
              + (f" | other peaks {[round(v,1) for v in fit['all_sigmas_mev'][1:]]}"
                 if n_peaks > 1 else ""))

    # ---- the comparison the whole exercise is for
    jpsi_fit = report["fitted_peak"].get("jpsi")
    ups_fit = report["fitted_peak"].get("upsilon1s")
    if jpsi_fit and ups_fit:
        jpsi_rel = jpsi_fit["sigma_mev"] / 1000.0 / PDG_MASSES["jpsi"]
        ups_rel = ups_fit["sigma_mev"] / 1000.0 / PDG_MASSES["upsilon1s"]
        comparison = {
            "jpsi_sigma_mev": jpsi_fit["sigma_mev"],
            "upsilon_sigma_mev": ups_fit["sigma_mev"],
            "jpsi_relative": jpsi_rel,
            "upsilon_relative": ups_rel,
            "relative_ratio_upsilon_over_jpsi": ups_rel / jpsi_rel,
        }
        report["comparison"] = comparison
        print("\n== the comparison")
        print(f"  J/psi   fitted {jpsi_fit['sigma_mev']:.2f} MeV -> relative {jpsi_rel:.6f}")
        print(f"  Upsilon fitted {ups_fit['sigma_mev']:.2f} MeV -> relative {ups_rel:.6f}")
        print(f"  ratio Upsilon/J/psi = {comparison['relative_ratio_upsilon_over_jpsi']:.4f}")
        print(f"  the PREVIOUS J/psi reference was 28.06 MeV (a STD), giving ratio "
              f"{(UPSILON_REFERENCE_MEV/1000.0/PDG_MASSES['upsilon1s'])/(28.06/1000.0/PDG_MASSES['jpsi']):.4f}")
        print("  Delphes says the per-muon ratio is 0.9492")

    (output_dir / "jpsi_resolution.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
