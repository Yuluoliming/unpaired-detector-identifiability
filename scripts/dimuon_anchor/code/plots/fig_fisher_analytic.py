"""Fisher information spectrum from the analytic Jacobian (S4, 2026-11-04).

Replaces fig_fisher.py, which read the npz-derived Jacobian whose azimuthal
column is not a valid per-event derivative (see docs/AUDIT_THIRD_ROUND).
This script uses the 19 usable conditional mass spectra, the analytic
Jacobian, the measured per-cell errors, and linearises at theta0.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

import matplotlib.pyplot as plt  # noqa: E402
from plots.style import C, apply_style, savefig  # noqa: E402

ANALYTIC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
NUMERIC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "numeric_jacobian_fixed.json"
PAIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "pair_matrix_cov.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fig_fisher_analytic.json"
NAMES = ("a0", "b", "s_eta", "s_phi")


def fisher_spectrum(jac, width, rel, theta):
    """F = sum_c E_c E_c^T / rel_c^2, E = J theta0 / w."""
    e = jac * theta[None, :] / width[:, None]
    x = e / rel[:, None]
    f = x.T @ x
    ev, vec = np.linalg.eigh(f)
    sigma = 1.0 / np.sqrt(ev)
    return f, ev, vec, sigma


def composition(vec, index):
    return {n: float(100.0 * vec[i, index] ** 2) for i, n in enumerate(NAMES)}


def find_variance_share(obj, path=""):
    """Look for a 0.4% azimuthal variance-share entry; record what was searched."""
    hits = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f"{path}.{key}" if path else key
            low = str(key).lower()
            if any(t in low for t in ("variance", "share", "azimuth")):
                hits.append({"path": here, "value": value})
            hits.extend(find_variance_share(value, here))
    elif isinstance(obj, list):
        for i, value in enumerate(obj[:20]):
            hits.extend(find_variance_share(value, f"{path}[{i}]"))
    return hits


def relpath(path):
    """Repo-relative POSIX path, or absolute path when outside the repo root."""
    path = Path(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def fmt(v):
    return f"{v:.2e}" if v < 1e-2 else f"{v:.2f}"


def main() -> int:
    apply_style()
    d = json.loads(ANALYTIC.read_text(encoding="utf-8"))
    theta = np.array(d["meta"]["theta0"], dtype=float)
    cells = [c for c in d["cells"] if c.get("usable")]
    jac = np.array([c["J_analytic"] for c in cells], dtype=float)
    width = np.array([c["w_analytic_MeV"] for c in cells], dtype=float) / 1000.0
    rel = np.array([c["err_meas_pct"] for c in cells], dtype=float) / 100.0
    f, ev, vec, sigma = fisher_spectrum(jac, width, rel, theta)

    numeric = None
    numeric_path = None
    if NUMERIC.exists():
        nd = json.loads(NUMERIC.read_text(encoding="utf-8"))
        nc = [c for c in nd["cells"] if c.get("usable")]
        nj = np.array([c["J_mean"] for c in nc], dtype=float)
        nw = np.array([c["w0_MeV_mean"] for c in nc], dtype=float) / 1000.0
        nr = np.array([c["err_meas_pct"] for c in nc], dtype=float) / 100.0
        nf, nev, nvec, nsig = fisher_spectrum(nj, nw, nr, theta)
        numeric = {
            "source": relpath(NUMERIC),
            "n_cells": len(nc),
            "fisher_matrix": nf.tolist(),
            "eigenvalues": nev.tolist(),
            "eig_sigma_theta0": nsig.tolist(),
            "ratio_weakest_to_strongest": float(nsig[0] / nsig[-1]),
            "weakest_composition_pct": composition(nvec, 0),
            "strongest_composition_pct": composition(nvec, -1),
        }
        numeric_path = NUMERIC

    pair_hits = []
    if PAIR.exists():
        pair_hits = find_variance_share(json.loads(PAIR.read_text(encoding="utf-8")))
    near = [h for h in pair_hits if isinstance(h["value"], (int, float))
            and 0.003 <= abs(float(h["value"])) <= 0.005]
    text_hits = [h for h in pair_hits if isinstance(h["value"], str) and "0.4" in h["value"]]

    payload = {
        "schema_version": 1,
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_fisher_analytic.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "analytic_jacobian": relpath(ANALYTIC),
            "numeric_jacobian": relpath(NUMERIC) if numeric_path else None,
            "pair_matrix": relpath(PAIR),
        },
        "selection": {
            "n_usable": len(cells),
            "theta0": theta.tolist(),
            "error_model": "measured per-cell errors (err_meas_pct)",
            "linearisation": "theta0",
            "cells": [[int(c["ieta"]), int(c["ipt"])] for c in cells],
        },
        "formula": "E = J * theta0 / w; F = sum_c E_c E_c^T / rel_c^2; sigma_i = 1/sqrt(lambda_i)",
        "fisher_matrix": f.tolist(),
        "eigenvalues": ev.tolist(),
        "eig_sigma_theta0": sigma.tolist(),
        "eig_sigma_theta0_rel_pct": (100.0 * sigma / theta).tolist(),
        "ratio_weakest_to_strongest": float(sigma[0] / sigma[-1]),
        "sqrt_condition_number": float(np.sqrt(ev[-1] / ev[0])),
        "weakest_composition_pct": composition(vec, 0),
        "strongest_composition_pct": composition(vec, -1),
        "numeric_overlay": numeric,
        "variance_share_0p4": {
            "found": bool(near or text_hits),
            "searched": [relpath(PAIR)],
            "candidate_hits": (near + text_hits)[:8],
            "note": ("no 0.4% azimuthal variance-share entry found; the caption clause "
                     "is retained unchanged per the S4 task instruction"),
        },
        "caption_values": {
            "ratio_weakest_to_strongest": float(sigma[0] / sigma[-1]),
            "weakest_s_phi_pct": composition(vec, 0)["s_phi"],
            "strongest_a0_pct": composition(vec, -1)["a0"],
            "strongest_b_pct": composition(vec, -1)["b"],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.1, 1.0]})
    rank = np.arange(len(sigma))
    ax1.semilogy(rank, sigma, "o", color=C["model"], ms=8, label="analytic J")
    if numeric is not None:
        nsig_plot = np.array(numeric["eig_sigma_theta0"], dtype=float)
        ax1.semilogy(rank + 0.18, nsig_plot, "o", mfc="none", mec=C["muted"], ms=8,
                     mew=1.3, label="finite-difference J\n(soft-core width, 8 seeds)")
        ax1.legend(fontsize=7.5, loc="lower left")
    for i, v in enumerate(sigma):
        ax1.annotate(fmt(v), xy=(i, v), xytext=(0, 7), textcoords="offset points",
                     ha="center", fontsize=8)
    ax1.set_xlabel("rank of the Fisher eigen-direction (0 = weakest)")
    ax1.set_ylabel(r"$1/\sqrt{\lambda}$  (1$\sigma$ in units of $\theta_0$)")
    ax1.set_title(f"information spectrum, {len(cells)} usable conditional cells",
                  fontsize=10)
    ax1.set_xticks(rank)
    note = (f"cond($J_n C^{{-1/2}}$) = {np.sqrt(ev[-1]/ev[0]):.1e}\n"
            f"weakest / strongest = {sigma[0]/sigma[-1]:.1e}$\\times$")
    ax1.set_ylim(5.0e-4, 12.0)
    ax1.text(0.98, 0.97, note, transform=ax1.transAxes, va="top", ha="right",
             fontsize=8, style="italic", color=C["muted"])

    weak = composition(vec, 0)
    strong = composition(vec, -1)
    y = np.arange(len(NAMES))
    ax2.barh(y + 0.19, [strong[n] for n in NAMES], height=0.36,
             color=C["model"], label="best-constrained")
    ax2.barh(y - 0.19, [weak[n] for n in NAMES], height=0.36,
             color=C["model_alt"], label="weakest")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r"$a_0$", r"$b$", r"$\sigma_\eta$", r"$\sigma_\phi$"])
    ax2.set_xlim(0, 110)
    ax2.set_xlabel("squared eigenvector component (%)")
    ax2.set_title("what the spectra constrain", fontsize=10)
    for i, v in enumerate([strong[n] for n in NAMES]):
        if v >= 1.0:
            ax2.text(v + 1.5, y[i] + 0.19, f"{v:.1f}", va="center", fontsize=8)
    for i, v in enumerate([weak[n] for n in NAMES]):
        if v >= 0.5:
            ax2.text(v + 1.5, y[i] - 0.19, f"{v:.1f}", va="center", fontsize=8)
    ax2.legend(fontsize=7.5, loc="center right")
    ax2.grid(False)

    fig.tight_layout()
    paths = savefig(fig, "fisher_information", subdir="paper")
    print("wrote", ", ".join(str(p) for p in paths))
    print(f"  n_usable={len(cells)}  ratio={sigma[0]/sigma[-1]:.4f}")
    print("  weakest  " + ", ".join(f"{n}={weak[n]:.3f}%" for n in NAMES))
    print("  strongest " + ", ".join(f"{n}={strong[n]:.3f}%" for n in NAMES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
