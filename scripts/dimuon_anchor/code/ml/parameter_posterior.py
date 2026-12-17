"""The inverse problem, done properly: a posterior over the response parameters.

An event-level encoder is not meaningful in this setup. OTUS maps data to a *latent
theory space*; here the truth kinematics is rebuilt from the observed muons, so a
per-event x->z map is close to the identity and carries no information. The inverse
problem that does exist is at the level of the calibration: given the 20 measured
conditional widths, what are the four response parameters, and how well are they
determined?

That is a linear-Gaussian inverse problem, and the machinery is already here (the
Jacobian from fisher_rank.py). This runs a toy Monte Carlo to answer three things:

1. the posterior covariance of the four parameters (the "encoder" output);
2. whether the posterior is CALIBRATED -- does the 68% region contain the truth 68%
   of the time;
3. how wide the posterior is along the azimuthal direction, which the Fisher study
   says is the weak one.

The coverage test is the part that matters: a posterior that is too narrow is
overconfident, and that is the failure mode nobody detects without it.

Run:  python code/ml/parameter_posterior.py
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
JAC = ROOT / "results" / "ml" / "fisher_jacobian.npz"
OUT = ROOT / "results" / "ml" / "parameter_posterior.json"
NAMES = ("a0", "b", "s_eta", "s_phi")
THETA0 = np.array([0.0090, 3.3e-4, 3.0e-4, 1.0e-4])
N_TOY = 2000


def main() -> int:
    d = np.load(JAC)
    J, w0, cells = d["J"], d["widths"], d["cells"]
    # measured per-cell relative uncertainty, as in anchor_scaling
    rel = np.full(J.shape[0], 0.01)
    rel_file = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json"
    if rel_file.exists():
        a = json.loads(rel_file.read_text(encoding="utf-8"))
        med = a.get("per_cell_relative_error", {}).get("median", 0.01)
        rel = np.full(J.shape[0], float(med))
    C = np.diag((rel * w0) ** 2)
    Cinv = np.linalg.inv(C)

    # posterior covariance of the four parameters (the encoder's output)
    F = J.T @ Cinv @ J
    cov = np.linalg.inv(F)
    sd = np.sqrt(np.diag(cov))
    print("posterior on the four response parameters")
    for n, t, s in zip(NAMES, THETA0, sd):
        print(f"  {n:6s} {t:.3e} +/- {s:.3e}   ({s/abs(t)*100:6.1f}% relative)")

    # correlation matrix: which directions are degenerate
    corr = cov / np.outer(sd, sd)
    print("\n  posterior correlation")
    print("        " + "".join(f"{n:>9s}" for n in NAMES))
    for i, n in enumerate(NAMES):
        print(f"  {n:6s}" + "".join(f"{corr[i,j]:+9.2f}" for j in range(len(NAMES))))

    # ---- coverage: does the 68% region contain the truth 68% of the time?
    rng = np.random.default_rng(11)
    L = np.linalg.cholesky(cov)
    inside = {68: 0, 95: 0}
    from scipy import stats
    z68 = float(stats.chi2.ppf(0.68, 4))   # 4.695, for FOUR parameters
    z95 = float(stats.chi2.ppf(0.95, 4))   # 9.488
    for _ in range(N_TOY):
        # a "true" parameter vector drawn around the reference point
        theta_true = THETA0 + L @ rng.normal(size=4) * 0.5
        w_obs = w0 + J @ (theta_true - THETA0) + rng.normal(scale=np.sqrt(np.diag(C)))
        theta_hat = THETA0 + np.linalg.solve(F, J.T @ Cinv @ (w_obs - w0))
        delta = theta_true - theta_hat
        chi2 = float(delta @ np.linalg.solve(cov, delta))
        inside[68] += chi2 <= z68
        inside[95] += chi2 <= z95
    cov68 = inside[68] / N_TOY
    cov95 = inside[95] / N_TOY
    print(f"\ncoverage over {N_TOY} pseudo-experiments")
    print(f"  68% region contains the truth: {cov68*100:.1f}%  (nominal 68%)")
    print(f"  95% region contains the truth: {cov95*100:.1f}%  (nominal 95%)")

    # how wide is the posterior along the azimuthal direction?
    s_phi_frac = sd[3] / THETA0[3]
    rep = {
        "parameter_posterior": {n: {"value": float(t), "sd": float(s)}
                                for n, t, s in zip(NAMES, THETA0, sd)},
        "posterior_correlation": corr.tolist(),
        "coverage": {"68": cov68, "95": cov95, "n_toy": N_TOY},
        "s_phi_relative_width": float(s_phi_frac),
        "n_cells": int(J.shape[0]),
        "assumed_relative_uncertainty": float(rel[0]),
        "reading": ("this is the inverse problem this project actually has. A "
                    "per-event encoder is not meaningful because the truth kinematics "
                    "is rebuilt from the observed muons; the calibration inverse is "
                    "well posed and its posterior is given here."),
        "caveat": ("a linear-Gaussian toy with the measured anchor precision. It tests "
                   "whether the inference is calibrated, not whether the response model "
                   "is correct."),
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  sigma_phi posterior width is {s_phi_frac*100:.0f}% of its own value")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
