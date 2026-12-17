"""Four-parameter Fisher margins at a shifted expansion point (H7).

Reuses the moment sums and per-cell anchor errors of the established
19-cell Fisher calculation.  Only the expansion point theta changes; the
data-side covariance and the truth moments are kept fixed, so the numbers
are directly comparable with the delivered baseline.

Output fields are the fixed-rho a0 margin (the paper number) and the four
free-rho margins of one_case in code/ml/fisher_common_mode.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.analytic_jacobian import (THETA0, err_measured, G_from_moments,  # noqa: E402
                                  load_cells, scan_data)


def fisher_stats(X, y_model, err):
    dy = 2.0 * y_model * err
    A = X / dy[:, None]
    F = A.T @ A
    ev = np.linalg.eigvalsh(F)
    cond = float(ev[-1] / ev[0]) if ev[0] > 0 else None
    return F, ev, cond


def a0_marginal(F, v0):
    ev = np.linalg.eigvalsh(F)
    if ev[0] <= 1e-16 * ev[-1]:
        return None
    P = np.linalg.pinv(F)
    return float(0.5 * np.sqrt(max(P[0, 0], 0.0)) / v0 * 100.0)


def one(G, theta):
    v = np.asarray(theta, dtype=float) ** 2
    y = G @ v
    F4, ev4, cond4 = fisher_stats(G, y, ERR)
    n = G.shape[0]
    F5, ev5, cond5 = fisher_stats(np.column_stack([G, np.ones(n)]), y, ERR)
    P = np.linalg.pinv(F5)
    marg = [float(0.5 * np.sqrt(max(P[i, i], 0.0)) / v[i] * 100.0) for i in range(4)]
    return {"theta": [float(x) for x in theta],
            "a0_marg_pct_rho_fixed": a0_marginal(F4, v[0]),
            "marginals_pct_free_rho": marg,
            "a0_marg_pct_rho_free": marg[0],
            "cond_F4": cond4, "cond_F5": cond5,
            "eigvals_F4": [float(x) for x in ev4]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", default=None,
                    help="protocol_matched_benchmark-style JSON; the seed with the "
                         "lowest loss sets the new point")
    ap.add_argument("--theta", default=None,
                    help="explicit comma-separated a0,b,s_eta,s_phi")
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_fisher.json"))
    args = ap.parse_args()

    cells = load_cells()
    err_all = err_measured(cells)
    sel = err_all < 1e8
    if int(sel.sum()) != 19:
        raise SystemExit("expected 19 usable cells")
    globals()["ERR"] = np.asarray(err_all, dtype=float)[sel]
    acc, _ = scan_data()
    tot = acc.sum(axis=0)
    G = G_from_moments(tot, THETA0, 0.0)[sel]

    out = {"n_cells": int(sel.sum()), "baseline": one(G, THETA0),
           "note": "theta = (a0, b, s_eta, s_phi); fixed-rho a0 margin is the "
                   "paper number, free-rho margins are one_case margins",
           "theta0": [float(x) for x in THETA0]}
    if args.theta:
        th = np.array([float(x) for x in args.theta.split(",")])
        out["shifted"] = one(G, th)
    elif args.refit:
        d = json.loads(Path(args.refit).read_text(encoding="utf-8"))
        fits = d["fits"]
        best = min(fits, key=lambda r: r.get("loss", r.get("loss_per_cell", 1e9)))
        p = best["params"]
        th = np.array([p["a0"], p["b_per_GeV"], p["sigma_eta"], p["sigma_phi"]])
        out["shifted"] = one(G, th)
        out["refit_seed"] = int(best["seed"])
        out["refit_params"] = {k: float(v) for k, v in p.items()}
    else:
        raise SystemExit("need --theta or --refit")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())