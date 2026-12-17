# -*- coding: utf-8 -*-
"""The stretch function: constants and the parameter layout (probe; pure numpy, imported by the engine and the fit).

lam[g, n, k] = ln slope.  g: 2 |eta| groups (below / above 1.2).  n: the pT nodes NODES (GeV), linear interpolation
in ln pT_gen between them, clamped outside.  k: 0 the first z interval (core, both sides), 1 the second (shoulder,
both sides), then two entries per further interval: side "up" (d < 0: reconstructed pT above the kernel's median,
the mass moves up) and side "down" (d > 0).  z = |d| / (the kernel's local 68.27 % half-width).
"""
import os

import numpy as np

KNOTS = tuple(float(v) for v in os.environ.get("SF_KNOTS", "0,1,2,3.5").split(","))   # lower edges of the z intervals
NODES = (10.0, 20.0, 40.0, 70.0)                                                      # GeV
NG, NPT, NZ = 2, len(NODES), len(KNOTS)
NK = 2 + 2 * (NZ - 2)
NLAM = NG * NPT * NK
SHIFT_IDX = (0, 5, 6, 11)                                # a_g0, eps_g0, a_g1, eps_g1 of the twelve
SHIFT_NAMES = ("a_g0", "eps_g0", "a_g1", "eps_g1")
SHIFT_PRIOR = (2e-3, 3e-3, 2e-3, 3e-3)                   # the frozen family's priors of a and eps
CELLS_Z = (4, 8, 9, 13, 14)
CELLS_J = (2, 3, 7, 8, 12, 13, 17, 18)
MRES_Z, M0_J = 91.1876, 3.0969


def lam_uniform(kappa):
    """ln slopes of the family's stretch: every slope of group g equal to 1 + kappa_g."""
    lam = np.zeros((NG, NPT, NK))
    for g in range(NG):
        lam[g] = np.log1p(float(kappa[g]))
    return lam.reshape(-1)


def table_from(lam):
    """ln slopes (NLAM,) -> slopes T[g, n, side, j]; side 0 = up (d < 0), side 1 = down (d > 0)."""
    lam = np.asarray(lam, dtype=np.float64).reshape(NG, NPT, NK)
    T = np.empty((NG, NPT, 2, NZ))
    for j in range(NZ):
        if j < 2:
            T[:, :, 0, j] = T[:, :, 1, j] = np.exp(lam[:, :, j])
        else:
            T[:, :, 0, j] = np.exp(lam[:, :, 2 + 2 * (j - 2)])
            T[:, :, 1, j] = np.exp(lam[:, :, 3 + 2 * (j - 2)])
    return T


def k_meta(k):
    """(z interval index, side) of entry k; side -1 = both, 0 = up, 1 = down."""
    return (k, -1) if k < 2 else (2 + (k - 2) // 2, (k - 2) % 2)


def lam_names():
    out = []
    for g in range(NG):
        for n in range(NPT):
            for k in range(NK):
                j, side = k_meta(k)
                hi = ("%g" % KNOTS[j + 1]) if j + 1 < NZ else "inf"
                out.append("g%d pT%g z%g-%s%s" % (g, NODES[n], KNOTS[j], hi, ("", " up", " down")[side + 1]))
    return out


def theta_fixed(theta):
    """A twelve-parameter vector as the engine uses it here: kappa, c, s set to 0 (the table carries the stretch)."""
    t = np.array(theta, dtype=np.float64)
    t[[1, 7, 2, 3, 8, 9]] = 0.0
    return t
