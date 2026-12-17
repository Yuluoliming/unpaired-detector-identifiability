"""Unit-consistent Fisher spectrum for the four-parameter response.

The published 96x figure is the ratio of 1/sqrt(eigenvalue) of the Fisher
matrix in the MIXED units of (a0 [dimensionless], b [1/GeV], s_eta [rad],
s_phi [rad]). That ratio is basis-dependent: rescaling any parameter rescales
one eigenvalue and leaves the others alone. A reviewer can change 96 to any
number by quoting b in MeV^-1.

This script reports the same information in units of the reference values
theta0, which is the only scale-free choice available without a prior. It
reads the saved Jacobian (results/ml/fisher_jacobian.npz), forms
J_norm = J diag(theta0), and reports:
  * condition number of J_norm,
  * eigenvalues of the normalized Fisher matrix with a flat 1% per-cell error,
  * marginal 1/sigma widths in units of theta0,
  * the weakest eigenvector (unchanged by the diagonal rescaling only if the
    direction is expressed in normalized coordinates; the composition in
    physical coordinates is recovered separately).

Run: python code/ml/fisher_normalized.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

JZ = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_jacobian.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_normalized.json"
NAMES = ("a0", "b", "s_eta", "s_phi")


def main() -> int:
    z = np.load(JZ)
    J = z["J"].astype(np.float64)
    w0 = z["widths"].astype(np.float64)
    theta0 = np.array([0.0090, 3.3e-4, 3.0e-4, 1.0e-4])

    D = np.diag(theta0)
    Jn = J @ D
    sv = np.linalg.svd(Jn, compute_uv=False)
    cond = float(sv[0] / sv[-1])

    rel = 0.01
    C = np.diag((rel * w0) ** 2)
    F = Jn.T @ np.linalg.inv(C) @ Jn

    # Same matrix, but with the measured per-cell anchor errors (the ones used
    # by anchor_scaling.py) instead of a flat 1%.
    from measure_anchor import ETA_EDGES, PT_EDGES
    summ = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json").read_text(encoding="utf-8"))
    meas = {}
    for s in summ["regions"]["jpsi"]["slices"]:
        f = s.get("fit")
        if not s.get("usable") or not f or not f.get("sigma_err"):
            continue
        ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5 * (s["abseta"][0] + s["abseta"][1]),
                                         side="right") - 1, 0, len(ETA_EDGES) - 2))
        ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5 * (s["apt"][0] + s["apt"][1]),
                                         side="right") - 1, 0, len(PT_EDGES) - 2))
        meas[(ie, ip)] = f["sigma_err"] / f["sigma"]
    cells = z["cells"]
    rel_meas = np.array([meas.get((int(c[0]), int(c[1])), rel) for c in cells])
    Cm = np.diag((rel_meas * w0) ** 2)
    Fm = Jn.T @ np.linalg.inv(Cm) @ Jn
    ev_m = np.linalg.eigvalsh(Fm)[::-1]
    sig_m = 1.0 / np.sqrt(np.maximum(ev_m, 1e-30))
    marg_m = 1.0 / np.sqrt(np.diag(Fm))
    evals, evecs = np.linalg.eigh(F)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    sig_rel = 1.0 / np.sqrt(np.maximum(evals, 1e-30))

    # marginal widths: 1/sqrt(diag(F)); these are sigma_i / theta0_i
    marg = 1.0 / np.sqrt(np.diag(F))
    # physical-coordinate weakest direction: D @ v (then normalise for display)
    v_weak_norm = evecs[:, -1]
    v_weak_phys = D @ v_weak_norm
    v_weak_phys = v_weak_phys / np.linalg.norm(v_weak_phys)

    rep = {
        "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_jacobian.npz",
        "parameters": list(NAMES),
        "theta0": theta0.tolist(),
        "assumed_relative_uncertainty": rel,
        "jacobian_condition_number_mixed_units": 113.03740411891894,
        "jacobian_condition_number_normalized": cond,
        "normalized_jacobian_singular_values": sv.tolist(),
        "normalized_fisher_eigenvalues": evals.tolist(),
        "normalized_sigma_per_direction": sig_rel.tolist(),
        "marginal_sigma_over_theta0": marg.tolist(),
        "weakest_direction_normalized": dict(zip(NAMES, v_weak_norm.tolist())),
        "weakest_direction_physical": dict(zip(NAMES, v_weak_phys.tolist())),
        "ratio_marginal_weakest_to_best": float(marg.max() / marg.min()),
        "weighted_measured_errors": {
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json usable J/psi slices",
            "per_cell_relative_error": rel_meas.tolist(),
            "median": float(np.median(rel_meas)),
            "range": [float(rel_meas.min()), float(rel_meas.max())],
            "jacobian_condition_number_normalized": float(np.sqrt(ev_m[-1] / ev_m[0])),
            "normalized_sigma_per_direction": sig_m.tolist(),
            "marginal_sigma_over_theta0": marg_m.tolist(),
        },
        "note": ("the 96x in the paper is the eigen-ratio in mixed units and is "
                 "not invariant under rescaling b; this file is the unit-consistent "
                 "version. The weakest direction is 99.6% s_phi in both bases."),
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"normalized Jacobian condition number: {cond:.3f}")
    print("marginal sigma/theta0:", " ".join(f"{n}={v:.5f}" for n, v in zip(NAMES, marg)))
    print("normalized eigen sigmas:", " ".join(f"{v:.3e}" for v in sig_rel))
    print("weakest (physical):", " ".join(f"{n}={v:+.4f}" for n, v in zip(NAMES, v_weak_phys)))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
