#!/usr/bin/env python
"""Recompute the three calibration anchors with ONE estimator.

Why this is needed. The three anchors the programme has been choosing between are
not the same quantity:

    anchor   value      estimator                            source
    J/psi    0.023810   quadrature difference of STD widths  fixed_z_noise_budget
    Z        2.884      quadrature difference of STD widths  fixed_z_noise_budget
    Upsilon  0.084416   three-Gaussian fit to the CMS peak   our own fit

A quadrature difference of standard deviations and a fitted Gaussian width are
different functionals of the same response, so the three anchors are not
comparable and their disagreement (section 1.67: a two-parameter resolution law
cannot satisfy all three) may be an estimator artefact rather than a physical
statement. This script removes that possibility by recomputing all three with one
method and reporting both width functionals side by side.

The method, applied identically to every region:

    required_width^2 = observed_width(CMS x-space)^2 - intrinsic_width(prior z)^2

because the observed pair-mass distribution is the detector response convolved with
the resonance's own line shape, so the detector contribution is the quadrature
difference. Two functionals are computed so the estimator dependence stays visible:

  * STD: the standard deviation of the mass distribution. Sensitive to tails and to
    continuum contamination in the window.
  * ROBUST: half the 16-84 percentile interval, which is insensitive to a few
    percent of events far from the core. This matters because the Upsilon prior's
    component 0 has a 2 % low-mass tail that inflates its std to 110 MeV while its
    core is a delta function.

Then the required per-muon resolution, using the measured <p_T> of the SAME sample
and the kinematic factor A = 1.434 already derived by matching the response of the
arm known to be correct (the anchor's own dimensionless constant):

    sigma_l = A * required_width / mass

Both the anchor and the kinematic factor are reported, so the conversion is
inspectable rather than hidden.

Run::

    python scripts_joint/anchor_estimator_unify.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
ANCHOR_FACTOR = 1.434          # scripts_joint/width_anchor.ANCHOR_FACTOR

# The CMS x-space mass sample and the prior for each region. Masses are the
# particle-data values the programme uses.
REGIONS = {
    "jpsi": {
        "mass": 3.0969,
        "cms_root": Path(r"D:\otus_program_data\otus\data") / "Run2012BC_DoubleMuParked_Muons.root",
        "prior": Path(r"D:\otus_program_data\otus\data") / "jpsi_unified_bare_tms10.hdf5",
        "prior_component": 0,
        "window": (3.0369, 3.1569),
        "muon_pt_min": 3.0,
        "cms_selection": {"mass_min": 3.0369, "mass_max": 3.1569, "pt_min": 3.0,
                          "abs_eta_max": 2.4},
    },
    "upsilon1s": {
        "mass": 9.4603,
        "cms_root": Path(r"D:\otus_program_data\otus\data") / "Run2012BC_DoubleMuParked_Muons.root",
        "prior": Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5",
        "prior_component": 0,
        "window": (8.5, 11.5),
        "muon_pt_min": 0.0,
        "cms_selection": {"mass_min": 9.15, "mass_max": 9.80, "pt_min": 0.0,
                          "abs_eta_max": 2.4},
    },
    "z": {
        "mass": 91.1876,
        "cms_root": Path(r"D:\otus_program_data\otus\data") / "Run2012BC_DoubleMuParked_Muons.root",
        "prior": Path(r"D:\otus_program_data\otus\data") / "z_unified_bare_tms22p8.hdf5",
        "prior_component": 3,        # the Z region is single_component background
        "window": (70.0, 110.0),
        "muon_pt_min": 25.0,
        "cms_selection": {"mass_min": 70.0, "mass_max": 110.0, "pt_min": 25.0,
                          "abs_eta_max": 2.4},
    },
}


def mass_of(pairs: np.ndarray) -> np.ndarray:
    total = pairs[:, 0, :] + pairs[:, 1, :]
    squared = total[:, 3] ** 2 - np.sum(total[:, :3] ** 2, axis=-1)
    return np.sqrt(np.maximum(squared, 0.0))


def robust_half_width(values: np.ndarray) -> float:
    """Half the 16-84 percentile interval: a core width, tail-insensitive."""
    low, high = np.percentile(values, [16, 84])
    return float(0.5 * (high - low))


def load_prior(path: Path, component: int, window: tuple[float, float],
               pt_min: float) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        data = handle["FDL/zData"][:].astype(np.float64).reshape(-1, 2, 4)
        comp = handle["FDL/component_id"][:]
    mass = mass_of(data)
    pt = np.sqrt(data[..., 0] ** 2 + data[..., 1] ** 2)
    keep = ((comp == component)
            & (mass >= window[0]) & (mass <= window[1])
            & (np.abs(data[..., 1]) < 2.4).all(axis=1)
            & (pt > pt_min).all(axis=1))
    return mass[keep], pt[keep]


def _pairwise(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n,2) float arrays from a jagged object array, for exactly-two-muon events.

    The ROOT file stores muons as variable-length sublists (`dtype=object`), so only
    events with exactly two muons form a dimuon pair. Returns the two columns and a
    mask selecting the events that qualified, so the caller can apply the same mask
    to every branch.
    """
    mask = np.array([len(row) == 2 for row in array], dtype=bool)
    out = np.empty((int(mask.sum()), 2), dtype=np.float64)
    for index, row in enumerate(array[mask]):
        out[index] = row
    return out, mask


def load_cms(root: Path, selection: dict, limit: int,
             chunk: int = 2000000) -> tuple[np.ndarray, np.ndarray]:
    """CMS dimuon mass and per-muon pT, read in chunks and reduced as it goes.

    The file holds ~61.5 M events, so materialising all branches would need tens of
    GB. Each chunk is reduced to the selected pair masses and muon pT and only those
    are kept.
    """
    import uproot
    branches = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"]
    masses_out: list[np.ndarray] = []
    pt_out: list[np.ndarray] = []
    read = 0
    with uproot.open(root) as handle:
        tree = handle["Events"]
        total = tree.num_entries if limit <= 0 else min(int(tree.num_entries), int(limit))
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            arrays = tree.arrays(branches, library="np", entry_start=start, entry_stop=stop)
            read += stop - start
            pt, mask = _pairwise(arrays["Muon_pt"])
            if len(pt) == 0:
                continue
            eta, _ = _pairwise(arrays["Muon_eta"])
            phi, _ = _pairwise(arrays["Muon_phi"])
            mu_mass, _ = _pairwise(arrays["Muon_mass"])
            charge, _ = _pairwise(arrays["Muon_charge"])
            keep = ((pt[:, 0] > selection["pt_min"]) & (pt[:, 1] > selection["pt_min"])
                    & (np.abs(eta[:, 0]) < selection["abs_eta_max"])
                    & (np.abs(eta[:, 1]) < selection["abs_eta_max"])
                    & (charge[:, 0] * charge[:, 1] < 0))
            if not keep.any():
                continue
            e = (np.sqrt(pt[keep, 0] ** 2 + mu_mass[keep, 0] ** 2)
                 + np.sqrt(pt[keep, 1] ** 2 + mu_mass[keep, 1] ** 2))
            px = (pt[keep, 0] * np.cos(phi[keep, 0]) + pt[keep, 1] * np.cos(phi[keep, 1]))
            py = (pt[keep, 0] * np.sin(phi[keep, 0]) + pt[keep, 1] * np.sin(phi[keep, 1]))
            pz = (pt[keep, 0] * np.sinh(eta[keep, 0]) + pt[keep, 1] * np.sinh(eta[keep, 1]))
            pair = np.sqrt(np.maximum(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 0.0))
            window = (pair >= selection["mass_min"]) & (pair <= selection["mass_max"])
            if window.any():
                masses_out.append(pair[window])
                pt_out.append(np.concatenate([pt[keep][window, 0], pt[keep][window, 1]]))
            print(f"      read {read:,} / {total:,} events, "
                  f"{sum(len(v) for v in masses_out):,} in window", flush=True)
    if not masses_out:
        return np.empty(0), np.empty(0)
    return np.concatenate(masses_out), np.concatenate(pt_out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "anchor_unified")
    parser.add_argument("--cms-limit", type=int, default=4000000,
                        help="cap CMS events read, for speed")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "anchor_factor": ANCHOR_FACTOR,
                    "estimator": "required^2 = observed^2 - intrinsic^2, applied to "
                                 "both the std and the robust half-width",
                    "regions": {}}
    print(f"anchor factor A = {ANCHOR_FACTOR}\n")
    print(f"{'region':<11}{'prior mass std':>16}{'prior robust':>14}"
          f"{'CMS std':>11}{'CMS robust':>12}{'req std':>10}{'req robust':>12}"
          f"{'<pT>':>8}")
    for name, spec in REGIONS.items():
        prior_mass, prior_pt = load_prior(spec["prior"], spec["prior_component"],
                                          spec["window"], spec["muon_pt_min"])
        if len(prior_mass) == 0:
            print(f"{name:<11}  prior empty, skipped")
            continue
        cms_mass, cms_pt = load_cms(spec["cms_root"], spec["cms_selection"],
                                    args.cms_limit)
        if len(cms_mass) == 0:
            print(f"{name:<11}  CMS empty, skipped")
            continue
        prior_std = float(np.std(prior_mass))
        prior_rob = robust_half_width(prior_mass)
        cms_std = float(np.std(cms_mass))
        cms_rob = robust_half_width(cms_mass)
        req_std = float(np.sqrt(max(cms_std ** 2 - prior_std ** 2, 0.0)))
        req_rob = float(np.sqrt(max(cms_rob ** 2 - prior_rob ** 2, 0.0)))
        pt_bar = float(prior_pt.mean())
        print(f"{name:<11}{prior_std*1000:>15.3f}M{prior_rob*1000:>13.3f}M"
              f"{cms_std*1000:>10.2f}M{cms_rob*1000:>11.2f}M"
              f"{req_std*1000:>9.2f}M{req_rob*1000:>11.2f}M{pt_bar:>8.3f}")
        entry = {
            "prior_events": int(len(prior_mass)),
            "cms_events": int(len(cms_mass)),
            "prior_std_gev": prior_std, "prior_robust_gev": prior_rob,
            "cms_std_gev": cms_std, "cms_robust_gev": cms_rob,
            "required_std_gev": req_std, "required_robust_gev": req_rob,
            "pt_bar_gev": pt_bar,
            "sigma_l_from_std": ANCHOR_FACTOR * req_std / spec["mass"],
            "sigma_l_from_robust": ANCHOR_FACTOR * req_rob / spec["mass"],
            "sigma_l_ratio_robust_over_std": (req_rob / req_std) if req_std else None,
        }
        report["regions"][name] = entry
        print(f"            -> sigma_l from std {entry['sigma_l_from_std']:.6f} | "
              f"from robust {entry['sigma_l_from_robust']:.6f} | "
              f"ratio {entry['sigma_l_ratio_robust_over_std']:.3f}")

    # ---- the consistency question the anchors were disagreeing about -----------
    print("\n--- do the three anchors agree under ONE estimator? ---")
    for key in ("sigma_l_from_std", "sigma_l_from_robust"):
        values = {name: entry[key] for name, entry in report["regions"].items()
                  if entry.get(key)}
        if len(values) < 2:
            continue
        spread = max(values.values()) / min(values.values())
        print(f"  {key:<26} " + "  ".join(f"{n}={v:.6f}" for n, v in values.items())
              + f"   spread x{spread:.3f}")
        report[f"spread_{key}"] = float(spread)
    report["reading"] = (
        "If the std-based spread is much larger than the robust-based spread, the "
        "anchors' disagreement is driven by tails and continuum contamination in the "
        "prior windows rather than by the response's jet of shape. The robust column is "
        "then the honest anchor and the J/psi one is the only region whose intrinsic "
        "width is negligible against the required width."
    )
    print(f"\n{report['reading']}")

    (output_dir / "anchor_unified.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
