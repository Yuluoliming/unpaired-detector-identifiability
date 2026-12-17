"""How many anchor cells are needed to constrain the response?

This is the general form of the question the paper is really asking. The Fisher
study shows that 20 conditional mass spectra constrain four response parameters
with no null direction; it does not say how that degrades as cells are removed.

Method
    The per-cell Jacobian J (n_cells x 4) saved by `fisher_rank.py` maps a change in
    the response parameters to a change in the predicted core width of each cell.
    For a subset S of cells the Fisher matrix is F_S = J_S^T C_S^{-1} J_S with C the
    per-cell anchor covariance. The 1-sigma uncertainty along the worst-constrained
    direction is 1/sqrt(lambda_min(F_S)), and the condition number is
    sqrt(lambda_max/lambda_min).

    Subsets are drawn at random (C(20,m) is too large to enumerate), so each m is
    reported as a distribution over draws: the best, median and worst subset.

What this buys
    A statement of the form "with m kinematic cells a four-parameter response is
    determined to X", which is what any resonance-based calibration needs to know
    before it is designed. It is the quantitative answer to "how much information
    is required", and unlike the earlier synthetic budget it is computed on the
    actual anchor set rather than on a 32-parameter toy.

Run:  python code/ml/anchor_scaling.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

JAC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_jacobian.npz"
SUM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "anchor_scaling.json"
REL = 0.01          # per-cell relative uncertainty, same assumption as fisher_rank
N_DRAW = 400
SEED = 11


def info_subset(J, C, idx):
    Js = J[idx]
    Cs = C[np.ix_(idx, idx)]
    F = Js.T @ np.linalg.inv(Cs) @ Js
    ev = np.linalg.eigvalsh(F)
    ev = np.sort(ev)[::-1]
    if ev[-1] <= 0:
        return np.inf, np.inf
    return float(1.0 / np.sqrt(ev[-1])), float(np.sqrt(ev[0] / ev[-1]))


def measured_relative_errors():
    """Per-cell anchor relative error (sigma_err/sigma) keyed by (ieta, ipt)."""
    summ = json.loads(SUM.read_text(encoding="utf-8"))
    out = {}
    for s_ in summ["regions"]["jpsi"]["slices"]:
        f = s_.get("fit")
        if not s_.get("usable") or not f or not f.get("sigma_err"):
            continue
        ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5*(s_["abseta"][0]+s_["abseta"][1]),
                                         side="right") - 1, 0, len(ETA_EDGES)-2))
        ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5*(s_["apt"][0]+s_["apt"][1]),
                                         side="right") - 1, 0, len(PT_EDGES)-2))
        out[(ie, ip)] = f["sigma_err"] / f["sigma"]
    return out


def main() -> int:
    d = np.load(JAC)
    J, w, cells = d["J"], d["widths"], d["cells"]
    n = J.shape[0]
    # USE THE MEASURED per-cell anchor errors, not a flat assumption
    meas = measured_relative_errors()
    rel = np.array([meas.get((int(c[0]), int(c[1])), REL) for c in cells])
    C = np.diag((rel * w) ** 2)
    print(f"Jacobian {J.shape}, {n} cells, {J.shape[1]} parameters")
    print(f"  per-cell anchor error: median {np.median(rel)*100:.2f}%  "
          f"range {rel.min()*100:.2f}-{rel.max()*100:.2f}%")

    sigma_all, cond_all = info_subset(J, C, np.arange(n))
    print(f"  all {n} cells: sigma_weakest = {sigma_all:.3e}, condition number = {cond_all:.0f}")

    rng = np.random.default_rng(SEED)
    curve = {}
    for m in range(J.shape[1], n + 1):
        best, worst, meds = [], [], []
        for _ in range(N_DRAW):
            idx = np.sort(rng.choice(n, size=m, replace=False))
            s, c = info_subset(J, C, idx)
            best.append(s); worst.append(c)
            meds.append(s)
        meds = np.array(meds)
        curve[m] = {"n_draws": N_DRAW,
                    "sigma_best": float(np.min(meds)),
                    "sigma_median": float(np.median(meds)),
                    "sigma_worst": float(np.max(meds)),
                    "cond_median": float(np.median(worst))}
        print(f"  m={m:2d}  sigma_weakest  best {np.min(meds):9.3e}  "
              f"median {np.median(meds):9.3e}  worst {np.max(meds):9.3e}   "
              f"cond(median) {np.median(worst):8.1f}")

    # the number of cells needed for the weakest direction to beat a target
    targets = {"1e-3": 1e-3, "5e-4": 5e-4, "2e-4": 2e-4, "1e-4": 1e-4}
    need = {}
    for name, thr in targets.items():
        ms = [m for m in curve if curve[m]["sigma_median"] <= thr]
        need[name] = min(ms) if ms else None
    print("\n  cells needed (median subset) for the weakest direction to reach:")
    for k, v in need.items():
        print(f"    sigma < {k}: {v} cells")

    rep = {"n_cells": int(n), "n_params": int(J.shape[1]),
           "per_cell_relative_error": {"source": "measured sigma_err/sigma",
                                       "median": float(np.median(rel)),
                                       "min": float(rel.min()),
                                       "max": float(rel.max())},
           "all_cells": {"sigma_weakest": sigma_all, "condition_number": cond_all},
           "curve": curve, "cells_needed": need,
           "reading": ("sigma_weakest is the 1-sigma uncertainty along the direction the "
                       "spectra constrain worst. With four parameters it cannot be smaller "
                       "than the 1% input assumption times the parameter itself, so the "
                       "flattening at large m is a floor set by the anchor precision, not by "
                       "the number of cells.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
