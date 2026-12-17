# -*- coding: utf-8 -*-
"""REV13: independent second implementation of four pseudo-experiments of G3-r.

Everything here is written from the frozen text (sections 3, 6.0, 6.1, 6.3, 6.4),
from the README of the kit (clarifications C1-C7) and from
src/otus_fastsim/anchors/cells.py.

No first implementation and no stored number of the formal run is used.
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy import linalg

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
INPUTS = r"D:\otus_program_data\g3r_review_kit\inputs"
CELLS_PY = os.path.join(ROOT, "src", "otus_fastsim", "anchors", "cells.py")

MUON_MASS = 0.1056583745
PT_REF = 45.0

PARAM_NAMES = (
    "a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
    "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1",
)

# Section 2: Z cells = anchor-grid cells 4, 8, 9, 13, 14, 19; J/psi cells = 1, 2, 3,
# 6, 7, 8, 11, 12, 13, 16, 17, 18.  (Anchor flat cell = ieta * 5 + ipt.)
Z_CELLS = (4, 8, 9, 13, 14, 19)
J_CELLS = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
Z_CLASSES = 4
J_CLASSES = 1

MASS_WINDOW = {"Z": (81.0, 101.0), "J": (2.95, 3.25)}

SAMPLE_KEYS = ("q", "pt_gen", "eta_gen", "phi_gen", "r", "center",
               "eta_reco", "phi_reco", "weight")

_CELLS_MOD = None


def cells_module():
    """Load the frozen anchor-grid module by path (read only)."""
    global _CELLS_MOD
    if _CELLS_MOD is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("rev13_anchor_cells", CELLS_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CELLS_MOD = mod
    return _CELLS_MOD


def cell_lookup(cell_list):
    """Flat anchor cell -> position inside the resonance's list (== -1 if absent)."""
    n_cells = int(cells_module().N_CELLS)
    lut = np.full(n_cells, -1, dtype=np.int64)
    for pos, c in enumerate(cell_list):
        lut[int(c)] = pos
    return lut


def load_sample(path):
    """One sample of pair-draws into memory (one file at a time)."""
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in SAMPLE_KEYS}
    d["n"] = int(z["n_pair_draws"])
    d["draws_per_pair"] = int(z["draws_per_pair"])
    d["n_generator_pairs"] = int(z["n_generator_pairs"])
    z.close()
    return d


def group_of(eta):
    """|eta_gen| < 1.2 -> 0, 1.2 <= |eta_gen| < 2.4 -> 1, else -1 (not corrected)."""
    a = np.abs(eta)
    g = np.full(a.shape, -1, dtype=np.int8)
    g[a < 1.2] = 0
    g[(a >= 1.2) & (a < 2.4)] = 1
    return g


def corrected_residual(theta, pt_gen, eta_gen, phi_gen, q, r, center):
    """Section 3 layer:
    r' = center + (1+kappa)*(r-center) + q*(pT/45)*(c*cos(phi)+s*sin(phi)+d) + A - eps/pT
    applied group by group on the generator eta; |eta_gen| >= 2.4 is not corrected.
    """
    theta = np.asarray(theta, dtype=np.float64)
    rp = np.array(r, dtype=np.float64, copy=True)
    grp = group_of(eta_gen)
    for g in (0, 1):
        m = grp == g
        if not np.any(m):
            continue
        a, kap, c, s, d, eps = (float(theta[6 * g + i]) for i in range(6))
        p = pt_gen[m]
        rp[m] = (center[m] + (1.0 + kap) * (r[m] - center[m])
                 + q[m] * (p / PT_REF) * (c * np.cos(phi_gen[m]) + s * np.sin(phi_gen[m]) + d)
                 + a - eps / p)
    return rp


def pair_mass(pt1, eta1, phi1, pt2, eta2, phi2, m=MUON_MASS):
    """Dimuon invariant mass from (pT, eta, phi) of the two muons."""
    pz1 = pt1 * np.sinh(eta1)
    pz2 = pt2 * np.sinh(eta2)
    e1 = np.sqrt(pt1 * pt1 + pz1 * pz1 + m * m)
    e2 = np.sqrt(pt2 * pt2 + pz2 * pz2 + m * m)
    dot = pt1 * pt2 * np.cos(phi1 - phi2) + pz1 * pz2
    m2 = 2.0 * m * m + 2.0 * (e1 * e2 - dot)
    return np.sqrt(np.maximum(m2, 0.0))


def phi_index(phi):
    """12 phi bins of width pi/6 starting at -pi; values outside merge into first/last."""
    k = np.floor((np.asarray(phi, dtype=np.float64) + np.pi) / (np.pi / 6.0)).astype(np.int64)
    return np.clip(k, 0, 11)


def in_window(mass, window):
    """Section 2: the mass window includes the lower edge and excludes the upper one."""
    lo, hi = window
    return np.isfinite(mass) & (mass >= lo) & (mass < hi)


def aggregate(binidx, w, mass, charge, n_bins):
    """Mean, variance (n/(n-1) with n = number of entries) and charge per bin.

    All moments are weighted; n in n/(n-1) is the number of entries (C1).
    """
    binidx = np.asarray(binidx, dtype=np.int64)
    cnt = np.bincount(binidx, minlength=n_bins).astype(np.float64)
    sw = np.bincount(binidx, weights=w, minlength=n_bins)
    swx = np.bincount(binidx, weights=w * mass, minlength=n_bins)
    swq = np.bincount(binidx, weights=w * charge, minlength=n_bins)
    mean = np.full(n_bins, np.nan)
    var = np.full(n_bins, np.nan)
    qs = np.full(n_bins, np.nan)
    ok = sw > 0.0
    mean[ok] = swx[ok] / sw[ok]
    qs[ok] = swq[ok] / sw[ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = mass - mean[binidx]
        swxx = np.bincount(binidx, weights=w * dev * dev, minlength=n_bins)
        ok2 = ok & (cnt > 1.0)
        var[ok2] = (swxx[ok2] / sw[ok2]) * (cnt[ok2] / (cnt[ok2] - 1.0))
    return mean, var, qs, cnt


def resonance_statistics(samp, theta, cell_list, n_classes, window, used_mask,
                         return_info=False):
    """The three statistics of every used bin of one resonance (vector of C2)."""
    n = int(samp["n"])
    q = samp["q"]
    r = samp["r"]
    pt = samp["pt_gen"]
    eta_r = samp["eta_reco"]
    phi_r = samp["phi_reco"]
    w = np.asarray(samp["weight"], dtype=np.float64)

    rp = corrected_residual(theta, pt, samp["eta_gen"], samp["phi_gen"], q, r, samp["center"])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        cpt = pt / (1.0 + rp)

    # section 3 item 6: a bad muon removes its whole pair
    mu_ok = (r > -1.5) & (rp > -1.0)
    ok = mu_ok[:n] & mu_ok[n:]
    # section 3 item 4: a muon with reconstructed |eta| >= 2.4 is not used
    ok &= (np.abs(eta_r[:n]) < 2.4) & (np.abs(eta_r[n:]) < 2.4)

    # section 3 item 5: anchor cell of the pair
    asg = cells_module().assign(cpt[:n], eta_r[:n], cpt[n:], eta_r[n:])
    lut = cell_lookup(cell_list)
    pos = np.full(n, -1, dtype=np.int64)
    if np.any(asg["valid"]):
        vc = asg["valid"]
        pos[vc] = lut[asg["cell"][vc]]
    ok &= pos >= 0

    # section 3 item 3: phi bin of the positive muon (generator charge)
    first_is_pos = q[:n] > 0
    phi_pos = np.where(first_is_pos, phi_r[:n], phi_r[n:])
    kphi = phi_index(phi_pos)

    # section 3 item 4: class (Z only), by reconstructed |eta| of the positive and
    # of the negative muon -- "positive" is the generator charge, not the file order
    eta_pos = np.where(first_is_pos, eta_r[:n], eta_r[n:])
    eta_neg = np.where(first_is_pos, eta_r[n:], eta_r[:n])
    if n_classes == 1:
        cls = np.zeros(n, dtype=np.int64)
    else:
        gpos = np.where(np.abs(eta_pos) < 1.2, 0, 1)
        gneg = np.where(np.abs(eta_neg) < 1.2, 0, 1)
        cls = 2 * gpos + gneg

    pt_pos = np.where(first_is_pos, cpt[:n], cpt[n:])
    pt_neg = np.where(first_is_pos, cpt[n:], cpt[:n])
    with np.errstate(divide="ignore", invalid="ignore"):
        charge = 1.0 / pt_pos - 1.0 / pt_neg

    mass = pair_mass(cpt[:n], eta_r[:n], phi_r[:n], cpt[n:], eta_r[n:], phi_r[n:])
    ok &= in_window(mass, window)

    n_bins = len(cell_list) * 12 * n_classes
    binidx = (pos * 12 + kphi) * n_classes + cls

    sel = ok
    mean, var, qs, cnt = aggregate(binidx[sel], w[sel], mass[sel], charge[sel], n_bins)
    vals = np.stack([mean, var, qs], axis=1)
    vec = vals[used_mask].ravel()

    if not return_info:
        return vec
    n_same = int(np.count_nonzero(q[:n] * q[n:] != -1))
    info = {
        "n_pairs_total": n,
        "n_pairs_used": int(np.count_nonzero(sel)),
        "n_same_charge_pairs": n_same,
        "n_statistics": int(vec.size),
        "n_nonfinite": int(np.count_nonzero(~np.isfinite(vec))),
        "n_empty_used_bins": int(np.count_nonzero(cnt[used_mask] == 0)),
        "min_entries_used_bin": int(cnt[used_mask].min()) if used_mask.any() else 0,
    }
    return vec, info


class GaussNewton:
    """The 6.3 minimisation, in the scaled coordinates y -> y / sqrt(diag C)."""

    def __init__(self, J, C, prior_sigma):
        self.J = np.asarray(J, dtype=np.float64)
        self.C = np.asarray(C, dtype=np.float64)
        self.prior_sigma = np.asarray(prior_sigma, dtype=np.float64)
        d = np.sqrt(np.diag(self.C))
        if np.any(~np.isfinite(d)) or np.any(d <= 0.0):
            raise RuntimeError("non-finite or non-positive sqrt(diag C)")
        self.D = d
        self.Ct = self.C / np.outer(d, d)
        self.cf = linalg.cho_factor(self.Ct, lower=True, check_finite=True)
        self.Jw = self.J / d[:, None]
        self.JwTCinv = linalg.cho_solve(self.cf, self.Jw)
        self.F = self.Jw.T @ self.JwTCinv
        self.Pinv = np.diag(1.0 / self.prior_sigma ** 2)
        self.K = self.F + self.Pinv
        self.Kinv = np.linalg.inv(self.K)

    def chi2(self, resid):
        yw = resid / self.D
        return float(yw @ linalg.cho_solve(self.cf, yw))

    def step(self, theta, S_obs, S_cur):
        y = S_obs - S_cur
        b = self.JwTCinv.T @ (y / self.D) - self.Pinv @ theta
        return self.Kinv @ b


def run_fit(gn, S_obs, sfun, sqrt_vtot, max_fits, tol_frac):
    """6.3 items 2 and 3, with the chi2 of item 5.

    n_fits counts the first step as fit number 1; one fit costs one evaluation of S.
    """
    theta = np.zeros(12, dtype=np.float64)
    S_cur = sfun(theta)
    n_fits = 0
    deltas = []
    converged = False
    S_hat = None
    while True:
        delta = gn.step(theta, S_obs, S_cur)
        n_fits += 1
        deltas.append(delta.copy())
        S_hat = S_cur + gn.J @ delta          # 6.3 item 5: no extra evaluation of S
        theta = theta + delta
        if np.all(np.abs(delta) < tol_frac * np.asarray(sqrt_vtot, dtype=np.float64)):
            converged = True
            break
        if n_fits >= max_fits:
            break
        S_cur = sfun(theta)
    resid = S_obs - S_hat
    return {
        "theta": theta,
        "n_fits": n_fits,
        "converged": converged,
        "chi2": gn.chi2(resid),
        "deltas": np.asarray(deltas),
        "S_hat": S_hat,
        "resid": resid,
    }
