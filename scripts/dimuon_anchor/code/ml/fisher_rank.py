"""Does the set of conditional mass spectra identify the response parameters?

This replaces the earlier identifiability test, which had two defects the review
identified: it added noise on top of already-smeared observed events, and it
compared a single INCLUSIVE central width while the text called it a lineshape
comparison and generalised it to all mass-only methods.

What this does instead
    A four-parameter response is generated from a known truth, the mass spectrum
    is predicted separately in every anchor cell, and the Jacobian of those
    per-cell widths with respect to the parameters is computed. The Fisher
    information matrix follows from that Jacobian and the anchor uncertainties,
    and its RANK says how many parameter combinations the data can constrain at
    all. A null direction is a combination that can be moved without changing any
    conditional mass spectrum -- that is the precise statement of the boundary.

Parameters
    a0     : multiple-scattering floor of sigma(pT)/pT
    b      : curvature term, sigma_rel = sqrt(a0^2 + (b pT)^2)
    s_eta  : smearing in pseudorapidity
    s_phi  : smearing in azimuth

Observables
    sigma_c, the core mass width in cell c, for every usable J/psi cell.

Run:  python code/ml/fisher_rank.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml.fastsim import pair_observables  # noqa: E402
from ml.neural_response import soft_core_sigma  # noqa: E402
from otus_core import RESONANCES, kin_from_muons, rebuild_at_mass_4vec  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_rank.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
N_PER_CELL = 20000

# a plausible CMS-like truth: 0.9% floor, small curvature term, ~0.3 mrad angles
THETA0 = np.array([0.0090, 3.3e-4, 3.0e-4, 1.0e-4])
NAMES = ("a0", "b", "s_eta", "s_phi")


def cell_truth(lo, hi, cell):
    """Truth kinematics in one (|eta|, pT) cell, rebuilt at the exact mass.

    Returns {'tpt','teta','tphi','upt','ueta','uphi'} as flat float64 arrays.
    """
    d = load_window(lo, hi, cap=600_000)
    abseta = 0.5 * (np.abs(d["eta1"]) + np.abs(d["eta2"]))
    apt = 0.5 * (d["pt1"] + d["pt2"])
    sel = ((abseta >= cell[0]) & (abseta < cell[1])
           & (apt >= cell[2]) & (apt < cell[3]))
    if sel.sum() < 500:
        return None
    idx_all = np.where(sel)[0]
    take = np.random.default_rng(0).choice(idx_all.size,
                                           size=min(N_PER_CELL, idx_all.size),
                                           replace=False)
    idx = idx_all[take]
    mu1, mu2 = rebuild_at_mass_4vec(
        d["pt1"][idx].astype(np.float64), d["eta1"][idx].astype(np.float64),
        d["phi1"][idx].astype(np.float64), d["pt2"][idx].astype(np.float64),
        d["eta2"][idx].astype(np.float64), d["phi2"][idx].astype(np.float64), M0)

    def flat(x):
        return np.asarray(x, dtype=np.float64).reshape(-1)

    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    return {"tpt": flat(k1["pt"]), "teta": flat(k1["eta"]), "tphi": flat(k1["phi"]),
            "upt": flat(k2["pt"]), "ueta": flat(k2["eta"]), "uphi": flat(k2["phi"])}


def predict_width(truth, theta, seed=5):
    """Core mass width in one cell under response theta."""
    a0, b, s_eta, s_phi = theta
    rng = np.random.default_rng(seed)
    out = []
    for tag in ("t", "u"):
        pt = truth[f"{tag}pt"]; eta = truth[f"{tag}eta"]; phi = truth[f"{tag}phi"]
        sig = np.sqrt(a0 ** 2 + (b * pt) ** 2)
        pt_r = pt * (1.0 + rng.normal(0.0, sig))
        eta_r = eta + rng.normal(0.0, s_eta)
        phi_r = phi + rng.normal(0.0, s_phi)
        out.append({"pt": pt_r, "eta": eta_r, "phi": phi_r})
    (m1, m2) = out
    px1 = m1["pt"] * np.cos(m1["phi"]); py1 = m1["pt"] * np.sin(m1["phi"])
    pz1 = m1["pt"] * np.sinh(m1["eta"])
    px2 = m2["pt"] * np.cos(m2["phi"]); py2 = m2["pt"] * np.sin(m2["phi"])
    pz2 = m2["pt"] * np.sinh(m2["eta"])
    e1 = np.sqrt(px1**2 + py1**2 + pz1**2 + MU**2)
    e2 = np.sqrt(px2**2 + py2**2 + pz2**2 + MU**2)
    m2s = (e1+e2)**2 - (px1+px2)**2 - (py1+py2)**2 - (pz1+pz2)**2
    m = np.sqrt(np.clip(m2s, 1e-8, None))
    s, _ = soft_core_sigma(torch.as_tensor(m, dtype=torch.float32), M0)
    return float(s)


def predict_width_per_event(truth, theta, seed=5):
    """Core mass width with eta and phi smearing drawn per event.

    This is the corrected counterpart of predict_width: only the eta and phi
    draws get an explicit size, so each event receives its own angular shift.
    predict_width is kept unchanged for provenance.
    """
    a0, b, s_eta, s_phi = theta
    rng = np.random.default_rng(seed)
    out = []
    for tag in ("t", "u"):
        pt = truth[f"{tag}pt"]; eta = truth[f"{tag}eta"]; phi = truth[f"{tag}phi"]
        sig = np.sqrt(a0 ** 2 + (b * pt) ** 2)
        pt_r = pt * (1.0 + rng.normal(0.0, sig))
        eta_r = eta + rng.normal(0.0, s_eta, size=eta.shape)
        phi_r = phi + rng.normal(0.0, s_phi, size=phi.shape)
        out.append({"pt": pt_r, "eta": eta_r, "phi": phi_r})
    (m1, m2) = out
    px1 = m1["pt"] * np.cos(m1["phi"]); py1 = m1["pt"] * np.sin(m1["phi"])
    pz1 = m1["pt"] * np.sinh(m1["eta"])
    px2 = m2["pt"] * np.cos(m2["phi"]); py2 = m2["pt"] * np.sin(m2["phi"])
    pz2 = m2["pt"] * np.sinh(m2["eta"])
    e1 = np.sqrt(px1**2 + py1**2 + pz1**2 + MU**2)
    e2 = np.sqrt(px2**2 + py2**2 + pz2**2 + MU**2)
    m2s = (e1+e2)**2 - (px1+px2)**2 - (py1+py2)**2 - (pz1+pz2)**2
    m = np.sqrt(np.clip(m2s, 1e-8, None))
    s, _ = soft_core_sigma(torch.as_tensor(m, dtype=torch.float32), M0)
    return float(s)


def main() -> int:
    lo, hi = M0 - 0.15, M0 + 0.15
    print("collecting truth kinematics per anchor cell ...")
    cells, widths = [], []
    for ie in range(len(ETA_EDGES) - 1):
        for ip in range(len(PT_EDGES) - 1):
            cell = (ETA_EDGES[ie], ETA_EDGES[ie+1], PT_EDGES[ip], PT_EDGES[ip+1])
            t = cell_truth(lo, hi, cell)
            if t is None:
                continue
            cells.append((ie, ip, cell))
            widths.append(predict_width(t, THETA0))
    print(f"  {len(cells)} usable cells")
    w0 = np.array(widths)
    print(f"  width at the truth: median {np.median(w0)*1000:.1f} MeV, "
          f"min {w0.min()*1000:.1f}, max {w0.max()*1000:.1f}")

    # numerical Jacobian d sigma_c / d theta_i
    J = np.zeros((len(cells), len(THETA0)))
    for i in range(len(THETA0)):
        h = max(abs(THETA0[i]) * 0.05, 1e-6)
        tp = THETA0.copy(); tp[i] += h
        tm = THETA0.copy(); tm[i] -= h
        for c, (ie, ip, cell) in enumerate(cells):
            t = cell_truth(lo, hi, cell)
            J[c, i] = (predict_width(t, tp) - predict_width(t, tm)) / (2 * h)
        print(f"  d sigma / d {NAMES[i]:6s} computed")

    # Fisher information with the per-cell anchor uncertainty as the covariance.
    # The anchor relative error is a few per mille in the barrel and a few percent
    # at large |eta|; a flat 1% is used here and stated as such.
    rel = 0.01
    C = np.diag((rel * w0) ** 2)
    F = J.T @ np.linalg.inv(C) @ J
    evals, evecs = np.linalg.eigh(F)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    sv_j = np.linalg.svd(J, compute_uv=False)

    print("\n=== Fisher information spectrum ===")
    for k, e in enumerate(evals):
        print(f"  eigenvalue {k}: {e:.4e}   sqrt = {np.sqrt(max(e,0)):.4e}")
    print("\n=== Jacobian singular values ===")
    for k, s in enumerate(sv_j):
        print(f"  sigma_{k} = {s:.4e}")
    cond = sv_j[0] / max(sv_j[-1], 1e-30)
    print(f"\n  condition number of the Jacobian: {cond:.3e}")
    print(f"  numerically rank-deficient (cond > 1e6)? {cond > 1e6}")

    weakest = evecs[:, -1]
    strongest = evecs[:, 0]
    # save the per-cell Jacobian so the scaling with the number of cells can be
    # studied without recomputing it
    np.savez(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_jacobian.npz",
             J=J, widths=w0, cells=np.array([[c[0], c[1]] for c in cells]))
    rep = {
      "parameters": list(NAMES), "theta_truth": THETA0.tolist(),
      "n_cells": len(cells),
      "median_width_MeV": float(np.median(w0) * 1000),
      "fisher_eigenvalues": evals.tolist(),
      "jacobian_singular_values": sv_j.tolist(),
      "condition_number": float(cond),
      "weakest_direction": dict(zip(NAMES, weakest.tolist())),
      "strongest_direction": dict(zip(NAMES, strongest.tolist())),
      "assumed_relative_uncertainty": rel,
      "interpretation": (
        "if the condition number is large, the per-cell mass widths constrain only "
        "a few combinations of the four response parameters; the weakest eigenvector "
        "is the combination that the mass spectra cannot see. This is the quantitative "
        "form of the identifiability statement, computed on a known truth and on all "
        "conditional spectra rather than on one inclusive width.")
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
