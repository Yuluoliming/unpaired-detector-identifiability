#!/usr/bin/env python
"""Pair-pT occupancy of the training priors versus the held-out Upsilon prior.

Read-only. Answers the question that the I6 / tail-stratification measurements
raise: is the failing high-pair-pT region of the Upsilon sample an *unseen*
region of pair-pT? Measured 2026-10-06: no. The training priors are denser at
high pair-pT (J/psi 96.4% above 7.5 GeV, Z 65.9%) than the Upsilon prior (15.2%),
so the failure at high pair-pT cannot be pair-pT extrapolation - it is the
high-boost x unexplored-mass combination (see memory.md, 2026-10-06).

Reports, per prior: n, median pair-pT, the 16-84% range, the maximum, and the
fraction above the boundary used by `upsilon_1s_tail_pt_test.py` (7.51 GeV, the
lower edge of the failing sextile); component breakdown where `component_id`
exists.

    python scripts_joint/prior_pair_pt_occupancy.py
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_GEV = 7.51

FILES = [
    ("jpsi prior (training)", REPO_ROOT / "data" / "jpsi_unified_bare_tms10.hdf5"),
    ("z prior (training)", REPO_ROOT / "data" / "z_unified_bare_tms22p8.hdf5"),
    ("upsilon prior (held out)", REPO_ROOT / "data" / "upsilon_prior_continuumReweighted.hdf5"),
]


def pair_pt(z: np.ndarray) -> np.ndarray:
    values = np.asarray(z, dtype=np.float64)
    return np.hypot(values[:, 0] + values[:, 4], values[:, 1] + values[:, 5])


def main() -> int:
    for label, path in FILES:
        if not path.exists():
            print(f"[skip] {label}: {path} not found")
            continue
        with h5py.File(path, "r") as handle:
            z = np.asarray(handle["FDL/zData"][:])
            component = (np.asarray(handle["FDL/component_id"][:])
                         if "FDL/component_id" in handle else None)
        pt = pair_pt(z)
        print(f"=== {label}  ({path.relative_to(REPO_ROOT)})")
        print("    n=%s  median %.2f GeV  q16-q84 %.2f-%.2f  max %.1f  "
              "fraction >%.2f GeV = %.4f"
              % (f"{pt.size:,}", np.median(pt), np.quantile(pt, 0.16), np.quantile(pt, 0.84),
                 pt.max(), BOUNDARY_GEV, float(np.mean(pt > BOUNDARY_GEV))))
        if component is not None:
            for identifier in np.unique(component):
                subset = pt[component == identifier]
                print("      component %d: n=%7d  median %6.2f GeV  frac>%.2f = %.4f"
                      % (identifier, subset.size, np.median(subset), BOUNDARY_GEV,
                         float(np.mean(subset > BOUNDARY_GEV))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
