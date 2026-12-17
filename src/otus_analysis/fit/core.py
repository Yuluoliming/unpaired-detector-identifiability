# -*- coding: utf-8 -*-
"""otus_analysis.fit.core -- the pure pieces of the twelve-parameter likelihood, moved verbatim.

Does: holds the constants and the four pure functions that every version of the data-stage fit (kbase, kbase1,
version 2, 3, 4) used unchanged: the model's window numbers from a linear table (model_moments), the split of the
parameter vector (unpack), the finite-difference steps (steps_of) and the inverse with columns on one scale
(scaled_cov).  Everything here is identical, function by function and constant by constant, to
probes/2026-11-29_fit_library/kfit.py (sha256 of its LF text a6989fbeccb4f1128a3ed174d3d79f64a201c62e18d4cd2c0f2794f89e84d6cd);
tests/test_verbatim.py checks it with otus_analysis.taskkit.lint.verbatim.
The parts of kfit that read module globals switched by other scripts (residuals, whiteners, model) are written
with explicit arguments in otus_analysis.fit.joint and otus_analysis.fit.model instead.
Reads: nothing.  Writes: nothing.
"""
import numpy as np

CELLS = {"Z": (4, 8, 9, 13, 14), "J": (2, 3, 7, 8, 12, 13, 17, 18)}
MRES = {"Z": 91.1876, "J": 3.0969}
Q2 = 0.01
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
PRIOR = np.array([0.002, 0.15, 0.002, 0.002, 0.002, 0.003, 0.002, 0.15, 0.008, 0.008, 0.02, 0.003])
SIG_DELTA = {"Z": 0.20, "J": 0.30}
MEAN_FLOOR_MEASURED = {"Z": 0.09066, "J": 0.00267}


def model_moments(theta, res, base, der, S):
    cells = CELLS[res]
    fw = {c: base[c]["fw"] + sum(der[c][k]["fw"] * theta[k] for k in range(12)) for c in cells}
    mean = {c: base[c]["mean"] + sum(der[c][k]["mean"] * theta[k] for k in range(12)) for c in cells}
    var = {c: base[c]["var"] + sum(der[c][k]["var"] * theta[k] for k in range(12)) for c in cells}
    chg = {c: base[c]["charge"] + sum(der[c][k]["charge"] * theta[k] for k in range(12)) for c in cells}
    # the relative *full-range* yields do not carry fw: the window's share of a cell is fw(theta) itself, and it is
    # applied where the window count is formed.  Normalising here with one power of fw and then multiplying by fw
    # again made the window count go as fw^2, which tilted theta (the first version pulled kappa by 2 to 3 sigma).
    m = {c: S[c] for c in cells}
    tot = sum(m.values())
    m = {c: m[c] / tot for c in cells}
    return fw, mean, var, chg, m


def unpack(par, res):
    """theta, the total yield L (a sum, not a parameter), and the per-cell block [N_m, N_c, k0, k1].

    N_m is carried directly.  Writing it as L*(1+delta_c) with L a free parameter makes the likelihood exactly
    degenerate along the ridge L -> L(1+e), delta_c -> delta_c - e: the data fixes only the product, so the
    curvature along the ridge comes from the delta priors alone and is 1e-12 in absolute units.  Gauss-Newton
    then crawls (chi2/ndf 0.5 after 200 iterations, pulls 0.5 to 0.9 wide, sums still 0.6 sigma from their
    fixed point after 120 iterations).  The design (free luminosity, per-cell deviations) is the same in this
    parameterisation; the model shares enter through the prior row that penalises N_m,c/(L*M_c) - 1.
    """
    cells = CELLS[res]
    theta = par[:12]
    i, out = 12, {}
    for c in cells:
        out[c] = par[i:i + 4]
        i += 4
    Lr = sum(float(out[c][0]) for c in cells)
    return theta, Lr, out


def steps_of(par, res):
    cells = CELLS[res]
    st = np.zeros(par.size)
    st[:12] = 1e-3 * PRIOR
    i = 12
    for c in cells:
        st[i] = 1e-4 * max(abs(par[i]), 1.0)
        st[i + 1] = 1e-4 * max(abs(par[i + 1]), 1.0)
        st[i + 2] = 1e-4 * max(abs(par[i + 2]), 1e-3)
        st[i + 3] = 1e-4 * max(abs(par[i + 3]), 1e-4)
        i += 4
    return st


def scaled_cov(A, rcond=1e-12):
    """Inverse of J^T J with the columns put on one scale first.

    L (~5e6) and the per-cell normalisations delta (~0.2) are exactly degenerate: the data fixes only
    L*(1+delta_c).  The curvature along that ridge is set by the delta priors and is 1e-12 in absolute L
    units, far under the default pinv cutoff of 1e-15*max(singular value) ~ 1e-6, so a plain pinv silently
    returns a sigma of 6e-10 for L.  Scaling by the column norms keeps the ridge and gives the 9 per cent
    the priors imply.
    """
    s = np.sqrt(np.maximum(np.diag(A), 1e-300))
    B = A / np.outer(s, s)
    return np.linalg.pinv(B, rcond=rcond) / np.outer(s, s)
