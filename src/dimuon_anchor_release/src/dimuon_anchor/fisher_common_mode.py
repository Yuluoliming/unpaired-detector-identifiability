"""A1: effect of a common-mode term sigma_c on the Fisher constraint of a0.

Writes results/ml/fisher_common_mode.json.  All formulas follow the task book:
y = w^2/M0^2 = G v + rho, v = (a0^2, b^2, sigma_eta^2, sigma_phi^2),
rho = sigma_c^2.  y_model is used for the error, as in the established
19-cell Fisher calculation (using y_meas instead moves the a0 marginal from
0.168945% to 0.265700%).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from dimuon_anchor.paths import (REPO_ROOT as ROOT, DATA as DATA_ROOT, OUT as OUT_ROOT, MODELS, PAPER_NUMBERS)

from dimuon_anchor.analytic_jacobian import (G_from_moments, M0, S_FIT, THETA0, TH_FIT,
                                  err_measured, load_cells, scan_data)

OUT = OUT_ROOT / "ml" / "fisher_common_mode.json"
SC_MAX_HINT = 0.006378858471856664

# Set inside main() before one_case()/profile() are called.  Kept as a module
# global so the exported (main()-wrapped) release module behaves like the script.
ERR = None
SC_MAX = None


def json_float(x):
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, np.ndarray):
        return [json_float(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {k: json_float(v) for k, v in x.items()}
    if isinstance(x, list):
        return [json_float(v) for v in x]
    return x


def fisher_stats(X, y_model, err):
    dy = 2.0 * y_model * err
    A = X / dy[:, None]
    F = A.T @ A
    ev = np.linalg.eigvalsh(F)
    cond_f = float(ev[-1] / ev[0]) if ev[0] > 0 else None
    return F, ev, cond_f


def a0_marginal(F, v0):
    ev = np.linalg.eigvalsh(F)
    if ev[0] <= 1e-16 * ev[-1]:
        return "unbounded"
    P = np.linalg.pinv(F)
    return float(0.5 * np.sqrt(max(P[0, 0], 0.0)) / v0 * 100.0)


def null_vector(F):
    ev, vec = np.linalg.eigh(F)
    v = vec[:, 0]
    if v[0] < 0:
        v = -v
    if abs(v[0]) > 1e-14:
        v = v / v[0]
    return float(ev[0]), v


def one_case(G, v, rho, a0_sq, label):
    y_model = G @ v + rho
    n = G.shape[0]
    fixed = {}
    F4, ev4, cond4 = fisher_stats(G, y_model, ERR)
    fixed["eigvals"] = ev4
    fixed["cond_F"] = cond4
    fixed["cond_design"] = float(np.sqrt(cond4)) if cond4 is not None else None
    fixed["a0_marg_pct_rho_fixed"] = a0_marginal(F4, a0_sq)
    X5 = np.column_stack([G, np.ones(n)])
    F5, ev5, cond5 = fisher_stats(X5, y_model, ERR)
    null_eig, null = null_vector(F5)
    free = {
        "eigvals": ev5,
        "null_eig": float(null_eig),
        "null_vec_v0_normalised": null,
        "cond_F": cond5,
        "cond_design": float(np.sqrt(cond5)) if cond5 is not None else None,
        "a0_marg_pct_rho_free": a0_marginal(F5, a0_sq),
        "rho": float(rho),
    }
    P = np.linalg.pinv(F5)
    free["marginals_pct_v"] = [float(0.5 * np.sqrt(max(P[i, i], 0.0))
                                     / v[i] * 100.0) for i in range(4)]
    out = {"label": label, "rho0": float(rho), "fixed_rho": fixed, "free_rho": free}
    out.update({
        "eigvals": free["eigvals"],
        "null_eig": free["null_eig"],
        "null_vec": free["null_vec_v0_normalised"],
        "cond": free["cond_F"],
        "cond_design": free["cond_design"],
        "a0_marg_pct_rho_fixed": fixed["a0_marg_pct_rho_fixed"],
        "a0_marg_pct_rho_free": free["a0_marg_pct_rho_free"],
    })
    return out


def profile(G, y_meas, label):
    rows = []
    a0s = []
    chis = []
    for sc in np.linspace(0.0, SC_MAX, 27):
        target = y_meas - sc * sc
        w = 1.0 / (2.0 * y_meas * ERR)
        A = G * w[:, None]
        b = target * w
        res = lsq_linear(A, b, bounds=(0.0, np.inf), method="trf",
                         lsq_solver="exact", tol=1e-12, max_iter=2000)
        v = np.maximum(res.x, 0.0)
        model = G @ v + sc * sc
        chi2 = float(np.sum(((model - y_meas) / (2.0 * y_meas * ERR)) ** 2))
        a0 = float(np.sqrt(max(v[0], 0.0)))
        a0s.append(a0)
        chis.append(chi2)
        rows.append({"sigma_c": float(sc), "a0_GeV": a0,
                     "a0_pct": 100.0 * a0, "b": float(np.sqrt(max(v[1], 0.0))),
                     "sigma_eta": float(np.sqrt(max(v[2], 0.0))),
                     "sigma_phi": float(np.sqrt(max(v[3], 0.0))),
                     "chi2": chi2})
    a0s = np.array(a0s); chis = np.array(chis)
    i0 = int(np.argmin(chis))
    near = chis <= chis[i0] + 1.0
    grid = np.linspace(0.0, SC_MAX, 27)
    return {
        "label": label,
        "grid": [float(x) for x in grid],
        "a0_pct": [float(100.0 * x) for x in a0s],
        "b": [float(np.sqrt(max(r["b"] ** 2, 0.0))) for r in rows],
        "chi2": [float(x) for x in chis],
        "sigma_c_grid": [float(x) for x in grid],
        "a0_range_pct": [float(100.0 * a0s.min()), float(100.0 * a0s.max())],
        "a0_at_sigma_c_zero_pct": float(100.0 * a0s[0]),
        "a0_at_sigma_c_max_pct": float(100.0 * a0s[-1]),
        "chi2_min": float(chis[i0]),
        "sigma_c_at_chi2_min": float(np.linspace(0.0, SC_MAX, 27)[i0]),
        "a0_dchi2_le1_pct": [float(100.0 * a0s[near].min()),
                              float(100.0 * a0s[near].max())],
        "n_dchi2_le1": int(near.sum()),
        "rows": rows,
    }


def main():
    cells = load_cells()
    err_all = err_measured(cells)
    sel = err_all < 1e8
    n_usable = int(sel.sum())
    if n_usable != 19:
        raise SystemExit(f"expected 19 usable cells, got {n_usable}")

    sigma = np.array([c["sigma"] for c in cells], dtype=float)
    mu = np.array([c["mu"] for c in cells], dtype=float)
    globals()["ERR"] = np.array(err_all, dtype=float)[sel]
    y_meas = (sigma[sel] / M0) ** 2

    acc, n_pairs = scan_data()
    tot = acc.sum(axis=0)
    me2 = tot[:, 1] / tot[:, 0]
    me4 = tot[:, 2] / tot[:, 0]
    G0 = G_from_moments(tot, THETA0, 0.0)
    Gf = G_from_moments(tot, TH_FIT, S_FIT)
    G0 = G0[sel]
    Gf = Gf[sel]

    # sigma_c maximum from the narrowest usable Upsilon anchor (fit.rel_sigma)
    _sum = json.loads((OUT_ROOT / "anchoring" / "summary.json").read_text(encoding="utf-8"))
    ups = [s for s in _sum["regions"]["ups1s"]["slices"] if s.get("usable")]
    best = min(ups, key=lambda s: s["fit"]["rel_sigma"])
    SC_MAX = float(best["fit"]["rel_sigma"])
    globals()["SC_MAX"] = SC_MAX

    v0 = THETA0 ** 2
    vf = TH_FIT ** 2

    # Normalisation check against the established value.  The published a0
    # marginal is 0.1689451742% at theta0 with fixed rho; it must come from
    # y_model, not from y_meas.
    F_check, _, _ = fisher_stats(G0, G0 @ v0, ERR)
    a0_model = a0_marginal(F_check, v0[0])
    F_meas, _, _ = fisher_stats(G0, y_meas, ERR)
    a0_meas = a0_marginal(F_meas, v0[0])

    out = {
        "task": "A1 common-mode Fisher",
        "premise": {
            "M0_GeV": float(M0),
            "n_cells_total": int(len(cells)),
            "n_cells_usable": n_usable,
            "theta0": [float(x) for x in THETA0],
            "theta_fitted": [float(x) for x in TH_FIT],
            "s_fitted": float(S_FIT),
            "sigma_c_max": SC_MAX,
            "sigma_c_max_cell": {"abseta": best["abseta"], "apt": best["apt"],
                                 "rel_sigma": float(best["fit"]["rel_sigma"]),
                                 "sigma_over_mu": float(best["fit"]["sigma"] / best["fit"]["mu"])},
            "sigma_c_definition": "fit.rel_sigma = sigma/mu; not sigma_err/sigma",
            "G0_a0_col_min": float(G0[:, 0].min()),
            "G0_a0_col_max": float(G0[:, 0].max()),
            "Gf_a0_col_min": float(Gf[:, 0].min()),
            "Gf_a0_col_max": float(Gf[:, 0].max()),
            "G0_a0_col_all_half": bool(np.allclose(G0[:, 0], 0.5, atol=1e-12, rtol=0)),
            "ga_theta0_minmax": [float(G0[:, 0].min()), float(G0[:, 0].max())],
            "a0_marginal_theta0_y_model_pct": a0_model,
            "a0_marginal_theta0_y_meas_pct": a0_meas,
            "normalisation_ok": bool(abs(a0_model - 0.1689451742) < 1e-6),
        },
        "fisher5": {
            "theta0_rho0": one_case(G0, v0, 0.0, v0[0], "theta0 rho=0"),
            "theta0_rhomax": one_case(G0, v0, SC_MAX ** 2, v0[0], "theta0 rho=rhomax"),
            "fitted_rho0": one_case(Gf, vf, 0.0, vf[0], "fitted rho=0"),
            "fitted_rhomax": one_case(Gf, vf, SC_MAX ** 2, vf[0], "fitted rho=rhomax"),
        },
        "fixed_total": {
            "a0_GeV": float(np.sqrt(vf[0])),
            "a0_pct": float(100.0 * np.sqrt(vf[0])),
            "sigma_c_max": SC_MAX,
            "sigma_c_max_pct": float(100.0 * SC_MAX),
            "a0_lo_pct": float(100.0 * np.sqrt(max(vf[0] - 2.0 * SC_MAX ** 2, 0.0))),
            "a0_hi_pct": float(100.0 * np.sqrt(vf[0])),
            "reviewer_expected_pct": 0.14,
            "difference_pp": float(100.0 * np.sqrt(max(vf[0] - 2.0 * SC_MAX ** 2, 0.0)) - 0.14),
        },
        "profile": {
            "theta0": profile(G0, y_meas, "theta0"),
            "fitted": profile(Gf, y_meas, "fitted"),
        },
    }

    # six-parameter fitted point: free s and free rho
    ds = 0.25 * vf[0] * (2.0 * me2[sel] + 2.0 * S_FIT * me4[sel])
    X6 = np.column_stack([Gf, ds, np.ones(n_usable)])
    y6 = Gf @ vf
    F6, ev6, cond6 = fisher_stats(X6, y6, ERR)
    P6 = np.linalg.pinv(F6)
    _ev6, _vec6 = np.linalg.eigh(F6)
    _raw6 = _vec6[:, 0]
    if _raw6[-1] < 0:
        _raw6 = -_raw6
    out["fisher6_fitted"] = {
        "columns": ["a0_sq", "b_sq", "sigma_eta_sq", "sigma_phi_sq", "s", "rho"],
        "eigvals": ev6,
        "cond_F": cond6,
        "cond_design": float(np.sqrt(cond6)) if cond6 is not None else None,
        "a0_marg_pct_rho_free": a0_marginal(F6, vf[0]),
        "marginals_pct_v": [float(0.5 * np.sqrt(max(P6[i, i], 0.0)) / vf[i] * 100.0)
                            for i in range(4)],
        "s_marginal": float(np.sqrt(max(P6[4, 4], 0.0))),
        "rho_marginal": float(np.sqrt(max(P6[5, 5], 0.0))),
        "null_eig": float(ev6[0]),
        "null_vec_raw": _raw6,
        "note": "near-null direction is s, not a0; a0 marginal stays finite",
    }

    # also the fixed-rho six-parameter (a0, b, eta, phi, s) at fitted
    X5s = X6[:, :5]
    F5s, ev5s, cond5s = fisher_stats(X5s, y6, ERR)
    out["fisher5_fitted_s_free_rho_fixed"] = {
        "eigvals": ev5s,
        "cond_F": cond5s,
        "a0_marg_pct": a0_marginal(F5s, vf[0]),
        "s_marginal": float(np.sqrt(max(np.linalg.pinv(F5s)[4, 4], 0.0))),
    }

    out = json_float(out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite (append-only)")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "a0_model_pct": a0_model,
        "a0_meas_pct": a0_meas,
        "sigma_c_max": SC_MAX,
        "fixed_total": out["fixed_total"],
        "fisher6_a0": out["fisher6_fitted"]["a0_marg_pct_rho_free"],
        "fisher6_cond": out["fisher6_fitted"]["cond_F"],
        "profiles": {k: {"a0_range": v["a0_range_pct"], "dchi2": v["a0_dchi2_le1_pct"]}
                     for k, v in out["profile"].items()},
    }, indent=1))

if __name__ == "__main__":
    main()
