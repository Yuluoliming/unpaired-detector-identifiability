# -*- coding: utf-8 -*-
"""otus_analysis.network.prior -- the priors of the fields and the functionals that are read out.

Step one (E, O; nw_closed_form.priors(ell)):
    bin-average term   the average over each 8 x 12 coarse bin, 0 +- the field's width (E 2e-3; O 2e-3 for
                       |eta| < 1.2, 8e-3 outside; the width of the bin's first fine row)
    smoothness term    first differences on the fine grid, correlation length 0.6 ell in eta and (pi / 6) ell in
                       phi (periodic); ell is in units of a coarse bin's width
Step two (E, O, K, L; ns_step2.prior(ell)): step one plus, for K (0.15) and L (3e-3) each, the average over the six
fine rows of a coarse eta bin and the difference of neighbouring fine rows.
The scale's own prior (sp_prior.matrix / wide, decision of 2026-12-04, "先验可以放宽"): the terms of step one put
on the phi average of E are replaced by a level 0 +- sigma per coarse eta bin and a step 0 +- sigma 0.1 / (0.6 ell)
between neighbouring fine rows; sigma = 2e-3.  scale="old" keeps the prior of step two as it was.
The probes returned these matrices as torch tensors on cuda; here they are numpy arrays, `tensor` puts one on a device.

Functionals (ns_step2.functionals, 40 rows; sp_prior.functionals, 48 rows):
    0-7 scale (E) by coarse eta bin; 8-15 phi mean of O; 16-23 K; 24-31 L; 32 common d (mean of 8-15);
    33-39 d of bin b+1 minus d of bin b; 40 common scale; 41-47 scale of bin b+1 minus scale of bin b.
Tiers of rho = posterior sd / prior sd: rho <= 0.316 fixed by the data, rho >= 0.949 back to the prior, else partial.
"""
import numpy as np
import torch

from .grid import ETA_C, NE_FINE, NG, NP_FINE, NU, OFF, PRIOR_K, PRIOR_L, WIDTH_E, o_width

ELL = 0.25                          # ns_step2.ELL: the strength used in step two
ELL_Z_STEP1 = 0.176777              # nj_joint.ELL_Z
ELLS_STEP1 = (0.5, 0.25, 0.125, 0.0625)   # nw_closed_form.ELLS, nc_run.ELLS
SIGMA_SCALE = 2e-3                  # sp_prior.SIGMA: the frozen prior of the twelve-parameter scale
DE = 0.1                            # width of a fine eta row
DP = 2.0 * np.pi / NP_FINE          # width of a fine phi column
SCALE_KINDS = ("old", "wide")
TIER_LINES = (0.316, 0.949)
TIER_NAMES = ("fixed by the data", "partial", "back to the prior")
FUNCTIONAL_NAMES = (["scale {}".format(b) for b in range(8)] + ["phi-mean of O {}".format(b) for b in range(8)]
                    + ["K {}".format(b) for b in range(8)] + ["L {}".format(b) for b in range(8)] + ["common d"]
                    + ["d {} - d {}".format(b + 1, b) for b in range(7)] + ["common scale"]
                    + ["scale {} - scale {}".format(b + 1, b) for b in range(7)])


def _add_differences(P, a, b, wgt):
    """Add sum wgt (x_a - x_b)^2 to the quadratic form P (index arrays a, b; weights wgt)."""
    for i, j, v in ((a, a, wgt), (b, b, wgt), (a, b, -wgt), (b, a, -wgt)):
        np.add.at(P, (i, j), v)


def bin_smooth(ell):
    """(Pb, Ps), the bin-average and smoothness terms of step one on [E, O], 9,216 x 9,216 each
    (nw_closed_form.priors)."""
    sO = o_width(ETA_C)
    sE = np.full(NE_FINE, WIDTH_E)
    Pb = np.zeros((2 * NG, 2 * NG))
    Ps = np.zeros((2 * NG, 2 * NG))
    idx = np.arange(NG).reshape(NE_FINE, NP_FINE)
    le, lp, de, dp = 0.6 * ell, (np.pi / 6.0) * ell, DE, DP
    for off, s in ((0, sE), (NG, sO)):
        for be in range(8):
            for bp in range(12):
                cells = off + idx[be * 6:(be + 1) * 6, bp * 8:(bp + 1) * 8].reshape(-1)
                sc = s[be * 6]
                Pb[np.ix_(cells, cells)] += (1.0 / cells.size) ** 2 / sc ** 2
        a, b = off + idx[1:].reshape(-1), off + idx[:-1].reshape(-1)
        wgt = np.repeat(1.0 / (0.5 * (s[1:] + s[:-1]) * de / le) ** 2, NP_FINE)
        _add_differences(Ps, a, b, wgt)
        a, b = off + idx.reshape(-1), off + np.roll(idx, 1, axis=1).reshape(-1)
        wgt = np.repeat(1.0 / (s * dp / lp) ** 2, NP_FINE)
        _add_differences(Ps, a, b, wgt)
    return Pb, Ps


def row_means():
    """V (48 x 4,608): the phi mean of each fine row of E; U (8 x 4,608): the mean of V over each coarse eta bin."""
    V = np.zeros((NE_FINE, NG))
    for i in range(NE_FINE):
        V[i, i * NP_FINE:(i + 1) * NP_FINE] = 1.0 / NP_FINE
    U = V.reshape(8, 6, NG).mean(axis=1)
    return V, U


def old_widths(ell):
    """The widths that the prior of step two puts on the phi average of E: (level per coarse bin, step per fine row)."""
    return WIDTH_E / np.sqrt(12.0), WIDTH_E * DE / (0.6 * ell) / np.sqrt(float(NP_FINE))


def rule_widths(ell, sigma=SIGMA_SCALE):
    """The scale's own widths (decision 2026-12-04): (sigma, sigma 0.1 / (0.6 ell))."""
    return sigma, sigma * DE / (0.6 * ell)


def prior_matrix(ell=ELL, scale="wide", sigma=SIGMA_SCALE, widths=None):
    """The prior of step two, NU x NU (numpy).  scale "old": ns_step2.prior(ell); "wide": sp_prior.wide(ell, sigma);
    widths = (level, step) puts those widths on the phi average of E instead of rule_widths (sp_prior.matrix)."""
    if scale not in SCALE_KINDS:
        raise ValueError("scale is one of {}".format(SCALE_KINDS))
    Pb, Ps = bin_smooth(ell)
    P = np.zeros((NU, NU))
    P[:2 * NG, :2 * NG] = Pb + Ps
    del Pb, Ps
    for name, sig in (("K", PRIOR_K), ("L", PRIOR_L)):
        off = OFF[name]
        for be in range(8):
            cells = off + np.arange(be * 6, be * 6 + 6)
            P[np.ix_(cells, cells)] += (1.0 / 6.0) ** 2 / sig ** 2
        wgt = 1.0 / (sig * 0.1 / (0.6 * ell)) ** 2
        a, b = off + np.arange(1, NE_FINE), off + np.arange(0, NE_FINE - 1)
        _add_differences(P, a, b, wgt)
    if scale == "old" and widths is None:
        return P
    s_level, s_step = rule_widths(ell, sigma) if widths is None else widths
    V, U = row_means()
    D = V[1:] - V[:-1]
    l0, t0 = old_widths(ell)
    P[:NG, :NG] += (1.0 / s_level ** 2 - 1.0 / l0 ** 2) * (U.T @ U) + (1.0 / s_step ** 2 - 1.0 / t0 ** 2) * (D.T @ D)
    return P


def tensor(P, device="cuda"):
    """A prior (or any matrix) as a float64 tensor on a device; the probes' default was cuda."""
    return torch.as_tensor(P, dtype=torch.float64, device=device)


def functionals(extended=True):
    """The functionals as a matrix over the unknowns of step two: 40 rows (ns_step2), or 48 with the common scale and
    the seven scale differences (sp_prior, extended=True)."""
    A = np.zeros((40, NU))
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NP_FINE + np.arange(NP_FINE)[None, :]).reshape(-1)
        A[be, cells] = 1.0 / cells.size
        A[8 + be, NG + cells] = 1.0 / cells.size
        A[16 + be, OFF["K"] + rows] = 1.0 / 6.0
        A[24 + be, OFF["L"] + rows] = 1.0 / 6.0
    A[32] = A[8:16].mean(axis=0)
    for k in range(7):
        A[33 + k] = A[9 + k] - A[8 + k]
    if not extended:
        return A
    extra = np.concatenate([A[0:8].mean(axis=0, keepdims=True), A[1:8] - A[0:7]])
    return np.concatenate([A, extra])


def quadratic(P, x):
    """x^T P x, the prior term of a solution."""
    x = np.asarray(x, dtype=np.float64)
    return float(x @ (P @ x))


def prior_sd(P, A):
    """Prior sd of each functional: sqrt(diag(A P^-1 A^T))."""
    return np.sqrt(np.diagonal(A @ np.linalg.solve(P, A.T)))


def tiers(rho, lines=TIER_LINES):
    """Tier of each rho = posterior sd / prior sd: 0 fixed by the data (rho <= lines[0]), 2 back to the prior
    (rho >= lines[1]), 1 partial; TIER_NAMES holds the words."""
    rho = np.asarray(rho, dtype=np.float64)
    return np.where(rho <= lines[0], 0, np.where(rho >= lines[1], 2, 1))


def ell_ladder(n, start=0.5):
    """The strengths of a scan, start / sqrt(2)^k for k < n (nj_joint.stage_data: 7; nc_gn_honest.ELLS: 11)."""
    return tuple(start / np.sqrt(2.0) ** k for k in range(n))


def ell_key(ell):
    """The key of a strength in the stored scans, '%.6g'."""
    return "{:.6g}".format(ell)


def pick(scores):
    """The strength with the smallest score in {key: score} (nc_gn_honest.pick; nj_joint.stage_data: best_ell)."""
    return float(min(scores, key=lambda e: scores[e]))
