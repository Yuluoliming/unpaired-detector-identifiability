# -*- coding: utf-8 -*-
"""The stretch function: the fit on the binned spectra (probe; CPU library, no engine import).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.

Statistic (this route's own; reasons in NOTE.md).  Per cell, the opposite-sign pairs per mass bin
    Z      5 cells (4, 8, 9, 13, 14), 60 bins of 1 GeV, 60 to 120 GeV
    J/psi  8 cells (2, 3, 7, 8, 12, 13, 17, 18), 80 bins of 10 MeV, 2.70 to 3.50 GeV
are described by
    mu_i = N f_i(point) + (k0 + k1 x_i) ss_i
f: the model's share of the cell's signal in bin i (sums to 1 over the bins used); ss: the same-sign pairs; x the
layer's mass coordinate; N, k0, k1 free per cell (39 linear nuisances).  Variance of a bin
    sigma_i^2 = max(mu_i, 1) + k_i^2 ss_i + N^2 vf_i        vf_i = sum of w^2 in the bin / (sum of w)^2
(expected counts, the same-sign template's own counts, the model's statistical error), frozen at the previous
cycle's solution and cycled to a fixed point.  mode "diag" reproduces the diagnostics of 2026-12-04
(rn_z_shape.py, rn_j_shape.py: sigma^2 = max(d + k^2 ss, 1), four iterations) for the known answer KB.

Unknowns of the fit: the 48 ln slopes (sf_par.py) and four shifts (a_g0, eps_g0, a_g1, eps_g1 of the frozen family).
The model's shares are linearised around a base point with a finite-difference Jacobian taken on common random
numbers (sf_points.py); the fit is Gauss-Newton on the joint vector [unknowns, nuisances] (the model is bilinear in
N and the shares), with a trust term that is re-centred at every new base, so the iteration over exact passes
converges to the solution of the exact problem.

Prior of the ln slopes: lam[g, n, k] = m_g + e[g, n, k], m_g ~ N(0, 0.15^2) (the frozen family's prior of kappa, to
first order), e ~ N(0, s_lam^2) independent.  s_lam -> 0 is the frozen family's uniform stretch.  Shifts: the frozen
family's priors of a (2e-3) and eps (3e-3).
"""
import json
import os

import numpy as np

from sf_par import CELLS_J, CELLS_Z, M0_J, MRES_Z, NG, NK, NLAM, NPT, SHIFT_IDX, SHIFT_PRIOR

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
TP = os.path.join(PROBES, "2026-12-04_twelve_parameters_under_the_rule")
RN = os.path.join(PROBES, "2026-12-04_remaining_nonclosure")
NP = NLAM + len(SHIFT_IDX)
KAPPA_PRIOR = 0.15
STEP_LAM = np.array([0.10, 0.10] + [0.20] * (NK - 2))          # finite-difference steps of the ln slopes, per entry k
STEP_SHIFT = np.array([3e-4, 3e-3, 3e-4, 3e-3])
TRUST_LAM = np.array([0.25, 0.25] + [0.50] * (NK - 2))         # trust widths, per entry k
TRUST_SHIFT = np.array([1e-3, 5e-3, 1e-3, 5e-3])
J = lambda p: json.load(open(p, encoding="utf-8"))


# ----------------------------------------------------------------------------- data
def load_cells(mask_wing=False, only=None):
    """The data of the thirteen cells.  mask_wing: the Z's bins 97 to 101 GeV are left out of every Z cell."""
    cache = np.load(os.path.join(TP, "layer_all_cs0", "cache.npz"))
    cenz = 60.5 + np.arange(60)
    cenj = np.load(os.path.join(RN, "rn_j_shape.npz"))["centres"]
    out = []
    for i, c in enumerate(CELLS_Z):
        use = np.ones(60, dtype=bool)
        if mask_wing:
            use &= ~((cenz > 97.0) & (cenz < 101.0))
        out.append({"res": "Z", "cell": c, "i": i, "use": use, "cen": cenz, "d_all": cache["os_Z"][i, 0].astype(float),
                    "ss_all": cache["ss_Z"][i, 0].astype(float), "x_all": (cenz - MRES_Z) / 30.0})
    for i, c in enumerate(CELLS_J):
        use = (cenj > 2.70) & (cenj < 3.50)
        out.append({"res": "J", "cell": c, "i": i, "use": use, "cen": cenj, "d_all": cache["os_J"][i, 0].astype(float),
                    "ss_all": cache["ss_J"][i, 0].astype(float), "x_all": (cenj - M0_J) / 0.475})
    for cl in out:
        u = cl["use"]
        cl["d"], cl["ss"], cl["x"] = cl["d_all"][u], cl["ss_all"][u], cl["x_all"][u]
        cl["name"] = "%s%d" % (cl["res"], cl["cell"])
    if only is not None:
        out = [cl for cl in out if cl["res"] in only]
    return out


def hist_of(npz, name, cl):
    """The model's sums of w per bin (all bins of the resonance's binning) of a point, for a cell."""
    if cl["res"] == "Z":
        return npz["Z_" + name][list(npz["Z_cells"]).index(cl["cell"])][:, 0]
    return npz["J_" + name][cl["i"]][:, 0]


def share_of(npz, name, cl):
    h = hist_of(npz, name, cl)[cl["use"]]
    return h / h.sum()


def vf_of(npz, name, cl):
    """Variance of the share per bin from the model's own statistics (sum of w^2 of the point w2_for)."""
    tot = hist_of(npz, name, cl)[cl["use"]].sum()
    w2 = (npz["Z_w2"][list(npz["Z_cells"]).index(cl["cell"])] if cl["res"] == "Z" else npz["J_w2"][cl["i"]])[cl["use"]]
    return w2 / (tot * tot)


# ----------------------------------------------------------------------------- one cell at given shares
def _lsq(A, w, d):
    return np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * d))


def cell_fit(cl, f, vf=None, mode="fit", cycles=8):
    """N, k0, k1 of a cell at given shares.  Returns p, pulls, sigma^2, mu."""
    d, ss, x = cl["d"], cl["ss"], cl["x"]
    A = np.stack([f, ss, x * ss], axis=1)
    k = np.ones_like(d)
    for _ in range(4):                                           # the diagnostics' loop, exactly
        s2 = np.maximum(d + k * k * ss, 1.0)
        p = _lsq(A, 1.0 / s2, d)
        k = p[1] + p[2] * x
    if mode == "diag":
        return p, (d - A @ p) / np.sqrt(s2), s2, A @ p
    vf = np.zeros_like(d) if vf is None else vf
    for _ in range(cycles):
        mu = A @ p
        s2 = np.maximum(mu, 1.0) + k * k * ss + p[0] * p[0] * vf
        p = _lsq(A, 1.0 / s2, d)
        k = p[1] + p[2] * x
    return p, (d - A @ p) / np.sqrt(s2), s2, A @ p


def chi2_exact(cells, npz, name, w2_point=None, mode="fit"):
    """Per-cell chi2 of the data against the exact model of a point, nuisances profiled, self-consistent variance."""
    out = {}
    for cl in cells:
        f = share_of(npz, name, cl)
        vf = vf_of(npz, w2_point or name, cl) if mode == "fit" else None
        p, pull, s2, mu = cell_fit(cl, f, vf, mode)
        out[cl["name"]] = {"chi2": float(pull @ pull), "N": float(p[0]), "k0": float(p[1]), "k1": float(p[2]), "nbin": int(d_len(cl))}
    return out


def d_len(cl):
    return cl["d"].size


# ----------------------------------------------------------------------------- the linearised model
def fd_points(lam0, th0, extra=None):
    """The points of a finite-difference Jacobian around (lam0, th0): base, p000.., s0..s3, and extras."""
    lam0, th0 = np.asarray(lam0, float), np.asarray(th0, float)
    pts = {"base": {"lam": lam0.tolist(), "theta": th0.tolist()}}
    for k in range(NLAM):
        lam = lam0.copy()
        lam[k] += STEP_LAM[k % NK]
        pts["p%03d" % k] = {"lam": lam.tolist(), "theta": th0.tolist()}
    for j, idx in enumerate(SHIFT_IDX):
        th = th0.copy()
        th[idx] += STEP_SHIFT[j]
        pts["s%d" % j] = {"lam": lam0.tolist(), "theta": th.tolist()}
    for name, (lam, th) in (extra or {}).items():
        pts[name] = {"lam": np.asarray(lam, float).tolist(), "theta": np.asarray(th, float).tolist()}
    return {"w2_for": "base", "points": pts}


def build_lm(cells, npz, base="base"):
    """Shares at the base, their variance and the Jacobian (bins x NP) per cell, from a finite-difference pass."""
    steps = np.concatenate([np.tile(STEP_LAM, NG * NPT), STEP_SHIFT])
    names = ["p%03d" % k for k in range(NLAM)] + ["s%d" % j for j in range(len(SHIFT_IDX))]
    lm = {"f0": [], "vf": [], "Jf": [], "steps": steps}
    for cl in cells:
        f0 = share_of(npz, base, cl)
        lm["f0"].append(f0)
        lm["vf"].append(vf_of(npz, base, cl))
        lm["Jf"].append(np.stack([(share_of(npz, n, cl) - f0) / s for n, s in zip(names, steps)], axis=1))
    return lm


def prior_rows(s_lam, kappa_prior=KAPPA_PRIOR):
    """Whitening matrix L (NLAM x NLAM) of the ln slopes' prior: rows L @ lam ~ N(0, 1).  Prior covariance per
    |eta| group: s_lam^2 I + kappa_prior^2 11^T; the two groups independent.  Also the prior sigma of one ln slope."""
    n = NPT * NK
    cov = s_lam * s_lam * np.eye(n) + kappa_prior * kappa_prior * np.ones((n, n))
    Lg = np.linalg.inv(np.linalg.cholesky(cov))
    L = np.zeros((NLAM, NLAM))
    for g in range(NG):
        L[g * n:(g + 1) * n, g * n:(g + 1) * n] = Lg
    return L, float(np.sqrt(s_lam * s_lam + kappa_prior * kappa_prior))


def solve_lin(cells, lm, lam0, th0, s_lam, trust=True, cycles=15, start=None, skip=None, verbose=False):
    """The fit on the linearised model.  Returns the step delta (NP,), nuisances, chi2 parts, covariance (NP x NP,
    nuisances marginalised, no trust term).  skip: index of a cell left out (leave-one-cell-out)."""
    lam0, th0 = np.asarray(lam0, float), np.asarray(th0, float)
    idx = [i for i in range(len(cells)) if i != skip]
    nc = len(idx)
    L, _ = prior_rows(s_lam)
    sh0 = th0[list(SHIFT_IDX)]
    tau = np.concatenate([np.tile(TRUST_LAM, NG * NPT), TRUST_SHIFT])
    delta = np.zeros(NP) if start is None else np.array(start, float)
    nuis = np.zeros((nc, 3))
    sig = [None] * nc
    for a, i in enumerate(idx):                                   # start: nuisances and variances at the current delta
        f = lm["f0"][i] + lm["Jf"][i] @ delta
        p, pull, s2, mu = cell_fit(cells[i], f, lm["vf"][i], "fit")
        nuis[a], sig[a] = p, np.sqrt(s2)
    prev = None
    for cyc in range(cycles):
        for it in range(60):
            rows, jac = [], []
            for a, i in enumerate(idx):
                cl = cells[i]
                f = lm["f0"][i] + lm["Jf"][i] @ delta
                N, k0, k1 = nuis[a]
                mu = N * f + (k0 + k1 * cl["x"]) * cl["ss"]
                rows.append((cl["d"] - mu) / sig[a])
                jc = np.zeros((cl["d"].size, NP + 3 * nc))
                jc[:, :NP] = -N * lm["Jf"][i] / sig[a][:, None]
                jc[:, NP + 3 * a] = -f / sig[a]
                jc[:, NP + 3 * a + 1] = -cl["ss"] / sig[a]
                jc[:, NP + 3 * a + 2] = -cl["x"] * cl["ss"] / sig[a]
                jac.append(jc)
            pr = np.zeros((NLAM, NP + 3 * nc))                    # prior of the ln slopes
            pr[:, :NLAM] = L
            rows.append(L @ (lam0 + delta[:NLAM]))
            jac.append(pr)
            ps = np.zeros((len(SHIFT_IDX), NP + 3 * nc))          # prior of the shifts
            for j in range(len(SHIFT_IDX)):
                ps[j, NLAM + j] = 1.0 / SHIFT_PRIOR[j]
            rows.append((sh0 + delta[NLAM:]) / np.array(SHIFT_PRIOR))
            jac.append(ps)
            n_free = sum(r.size for r in rows)
            if trust:
                tr = np.zeros((NP, NP + 3 * nc))
                tr[:, :NP] = np.diag(1.0 / tau)
                rows.append(delta / tau)
                jac.append(tr)
            r, Jm = np.concatenate(rows), np.concatenate(jac, axis=0)
            sc = np.sqrt((Jm * Jm).sum(axis=0))
            sc[sc == 0] = 1.0
            step = np.linalg.lstsq(Jm / sc, -r, rcond=None)[0] / sc
            delta = delta + step[:NP]
            nuis = nuis + step[NP:].reshape(nc, 3)
            if np.max(np.abs(step * sc)) < 1e-7:
                break
        chi2_cells = [float(x @ x) for x in rows[:nc]]
        if verbose:
            print("   cycle %d: %d iterations, chi2 data %.3f, prior %.3f + %.3f, max |delta lam| %.3f"
                  % (cyc, it + 1, sum(chi2_cells), float(rows[nc] @ rows[nc]), float(rows[nc + 1] @ rows[nc + 1]), np.max(np.abs(delta[:NLAM]))))
        if prev is not None and np.max(np.abs(delta - prev)) < 1e-6:
            break
        prev = delta.copy()
        for a, i in enumerate(idx):                               # re-freeze the variances
            cl = cells[i]
            f = lm["f0"][i] + lm["Jf"][i] @ delta
            N, k0, k1 = nuis[a]
            k = k0 + k1 * cl["x"]
            sig[a] = np.sqrt(np.maximum(N * f + k * cl["ss"], 1.0) + k * k * cl["ss"] + N * N * lm["vf"][i])
    Jn = Jm[:n_free]
    cov = np.linalg.inv(Jn.T @ Jn)
    n_data = sum(x.size for x in rows[:nc])
    Jd = Jn[:n_data]
    spread = cov @ (Jd.T @ Jd) @ cov                               # the estimate's scatter over data noise (linear theory)
    return {"delta": delta, "nuis": nuis, "cells": [cells[i]["name"] for i in idx], "chi2_cells": chi2_cells, "chi2_data": float(sum(chi2_cells)),
            "chi2_prior_lam": float(rows[nc] @ rows[nc]), "chi2_prior_shift": float(rows[nc + 1] @ rows[nc + 1]),
            "cov": cov[:NP, :NP], "spread": spread[:NP, :NP], "cycles": cyc + 1, "pulls": rows[:nc], "sig": sig,
            "nbin": int(sum(cells[i]["d"].size for i in idx)), "lam": lam0 + delta[:NLAM], "theta": theta_with(th0, delta)}


def theta_with(th0, delta):
    th = np.array(th0, float)
    th[list(SHIFT_IDX)] += np.asarray(delta)[NLAM:]
    return th


def loco(cells, lm, lam0, th0, s_lam, trust=False):
    """Leave one cell out: fit the others on the linearised model, then the left-out cell's chi2 at that solution
    (its own three nuisances fitted).  Returns the sum and the per-cell values."""
    out = {}
    for i, cl in enumerate(cells):
        sol = solve_lin(cells, lm, lam0, th0, s_lam, trust=trust, skip=i)
        f = lm["f0"][i] + lm["Jf"][i] @ sol["delta"]
        p, pull, s2, mu = cell_fit(cl, f, lm["vf"][i], "fit")
        out[cl["name"]] = float(pull @ pull)
    return float(sum(out.values())), out


def pseudo_cells(cells, npz, truth, nuis, noise=False, rng=None, w2_point="base"):
    """Cells whose data are the model's expectation at the point `truth` with the given nuisances (per cell N, k0,
    k1), optionally with Gaussian noise of the fit's own variance (expected counts, template, model statistics)."""
    out = []
    for cl, p in zip(cells, nuis):
        f = share_of(npz, truth, cl)
        k = p[1] + p[2] * cl["x"]
        mu = p[0] * f + k * cl["ss"]
        c2 = dict(cl)
        if noise:
            s2 = np.maximum(mu, 1.0) + k * k * cl["ss"] + p[0] * p[0] * vf_of(npz, w2_point, cl)
            mu = mu + rng.standard_normal(mu.size) * np.sqrt(s2)
        c2["d"] = mu
        out.append(c2)
    return out
