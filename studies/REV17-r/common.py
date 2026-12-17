# -*- coding: utf-8 -*-
"""Shared routines for the independent second implementation (REV17-r).

Everything here follows the text of
task_book\REV17_payload\README_FOR_THE_SECOND_IMPLEMENTER.md.
"""
import numpy as np

MUON_MASS = 0.1056583745

# Anchor cell grid (README section 2.4 / cells.py)
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4], dtype=np.float64)
CELL_PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0], dtype=np.float64)
SELECT_CELLS = (4, 8, 9, 13, 14, 19)

# Table T grid (README section 3)
T_PT_EDGES = np.array([0.0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 65, 80,
                       100, 150, 1e9], dtype=np.float64)
T_Y_EDGES = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4], dtype=np.float64)

# Table U grid (README section 3)
U_SOFT_EDGES = np.array([3.5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40,
                         50, 1e9], dtype=np.float64)
U_HARD_EDGES = np.array([3.5, 20, 25, 30, 35, 40, 45, 50, 60, 80, 1e9],
                        dtype=np.float64)
U_FREE = np.arange(0, 11)  # softer-bin lower edge below 30 GeV -> free


def clipbin(values, edges):
    """Bin index by (number of edges <= v) - 1, clipped to 0 .. n-1."""
    values = np.asarray(values, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    i = np.searchsorted(edges, values, side="right") - 1
    return np.clip(i, 0, edges.size - 2).astype(np.int64)


def cell_of(pt1, eta1, pt2, eta2):
    """Flat anchor cell (ieta*5 + ipt) or -1 (README section 2.4, cells.assign)."""
    pt1 = np.asarray(pt1, dtype=np.float64)
    eta1 = np.asarray(eta1, dtype=np.float64)
    pt2 = np.asarray(pt2, dtype=np.float64)
    eta2 = np.asarray(eta2, dtype=np.float64)
    pt1, eta1, pt2, eta2 = np.broadcast_arrays(pt1, eta1, pt2, eta2)
    pbar = 0.5 * (pt1 + pt2)
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    ieta = np.searchsorted(ETA_EDGES, abseta, side="right") - 1
    ipt = np.searchsorted(CELL_PT_EDGES, pbar, side="right") - 1
    ok = ((pt1 > CELL_PT_EDGES[0]) & (pt2 > CELL_PT_EDGES[0])
          & (np.abs(eta1) < ETA_EDGES[-1]) & (np.abs(eta2) < ETA_EDGES[-1])
          & (ieta >= 0) & (ipt >= 0))
    cell = np.where(ok, ieta * 5 + ipt, -1).astype(np.int64)
    return cell


def tbin_of(pt, absy):
    """T bin flat index = ipT * 6 + iy."""
    return clipbin(pt, T_PT_EDGES) * 6 + clipbin(absy, T_Y_EDGES)


def ubin_of(lo, hi):
    """U bin flat index = isofter * 10 + iharder."""
    return clipbin(lo, U_SOFT_EDGES) * 10 + clipbin(hi, U_HARD_EDGES)


def _boost(e, px, py, pz, bx, by, bz, g, gp):
    """p' = p + ((g-1)/b^2 (b.p) - g e) b   (README section 4.1)."""
    bp = bx * px + by * py + bz * pz
    k = gp * bp - g * e
    return px + k * bx, py + k * by, pz + k * bz


def angles(ptn, etan, phin, ptp, etap, phip, mass=MUON_MASS):
    """Collins-Soper angles from the two muons BEFORE radiation.

    (ptn, etan, phin) is the NEGATIVE muon, (ptp, etap, phip) the POSITIVE one.
    Returns c = cos(theta), phi, sin(theta), sin(2 theta).
    """
    ptn = np.asarray(ptn, dtype=np.float64)
    etan = np.asarray(etan, dtype=np.float64)
    phin = np.asarray(phin, dtype=np.float64)
    ptp = np.asarray(ptp, dtype=np.float64)
    etap = np.asarray(etap, dtype=np.float64)
    phip = np.asarray(phip, dtype=np.float64)

    pxn = ptn * np.cos(phin)
    pyn = ptn * np.sin(phin)
    pzn = ptn * np.sinh(etan)
    en = np.sqrt(pxn * pxn + pyn * pyn + pzn * pzn + mass * mass)

    pxp = ptp * np.cos(phip)
    pyp = ptp * np.sin(phip)
    pzp = ptp * np.sinh(etap)
    ep = np.sqrt(pxp * pxp + pyp * pyp + pzp * pzp + mass * mass)

    Ex = en + ep
    Px = pxn + pxp
    Py = pyn + pyp
    Pz = pzn + pzp

    b2 = (Px * Px + Py * Py + Pz * Pz) / (Ex * Ex)
    g = 1.0 / np.sqrt(1.0 - b2)
    gp = np.where(b2 > 0.0, (g - 1.0) / np.where(b2 > 0.0, b2, 1.0), 0.0)
    bx = Px / Ex
    by = Py / Ex
    bz = Pz / Ex

    s = np.where(Pz >= 0.0, 1.0, -1.0)
    one = np.ones_like(Ex)
    zero = np.zeros_like(Ex)

    a1x, a1y, a1z = _boost(one, zero, zero, s, bx, by, bz, g, gp)
    a2x, a2y, a2z = _boost(one, zero, zero, -s, bx, by, bz, g, gp)

    n1 = np.sqrt(a1x * a1x + a1y * a1y + a1z * a1z)
    n2 = np.sqrt(a2x * a2x + a2y * a2y + a2z * a2z)
    a1x, a1y, a1z = a1x / n1, a1y / n1, a1z / n1
    a2x, a2y, a2z = a2x / n2, a2y / n2, a2z / n2

    # z = unit(a1 - a2)
    zx, zy, zz = a1x - a2x, a1y - a2y, a1z - a2z
    zn = np.sqrt(zx * zx + zy * zy + zz * zz)
    zx, zy, zz = zx / zn, zy / zn, zz / zn

    # x = unit(-(a1 + a2))
    xx, xy, xz = -(a1x + a2x), -(a1y + a2y), -(a1z + a2z)
    xn = np.sqrt(xx * xx + xy * xy + xz * xz)
    xx, xy, xz = xx / xn, xy / xn, xz / xn

    # y = z cross x
    yx = zy * xz - zz * xy
    yy = zz * xx - zx * xz
    yz = zx * xy - zy * xx

    lx, ly, lz = _boost(en, pxn, pyn, pzn, bx, by, bz, g, gp)
    ln = np.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / ln, ly / ln, lz / ln

    c = lx * zx + ly * zy + lz * zz
    lxx = lx * xx + ly * xy + lz * xz
    lyy = lx * yx + ly * yy + lz * yz
    phi = np.arctan2(lyy, lxx)
    c = np.clip(c, -1.0, 1.0)
    sth2 = np.maximum(1.0 - c * c, 0.0)
    sth = np.sqrt(sth2)
    s2t = 2.0 * sth * c
    return c, phi, sth, s2t


def hfuncs(c, phi, sth, s2t):
    """The eight angular functions h0..h7 (README section 4.1), shape (8, n)."""
    c2 = c * c
    ct = np.cos(phi)
    st = np.sin(phi)
    c2p = np.cos(2.0 * phi)
    s2p = np.sin(2.0 * phi)
    h = np.empty((8, c.size), dtype=np.float64)
    h[0] = (1.0 - 3.0 * c2) / 2.0
    h[1] = s2t * ct
    h[2] = sth * sth * c2p / 2.0
    h[3] = sth * ct
    h[4] = c
    h[5] = sth * sth * s2p
    h[6] = s2t * st
    h[7] = sth * st
    return h


def f_dist(c, phi, coeffs):
    """f = (1 + c^2) + sum_i A_i h_i ; coeffs shape (8, n) or (8,)."""
    sth = np.sqrt(np.maximum(1.0 - c * c, 0.0))
    s2t = 2.0 * sth * c
    h = hfuncs(c, phi, sth, s2t)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    if coeffs.ndim == 1:
        coeffs = coeffs.reshape(8, 1)
    return (1.0 + c * c) + np.sum(coeffs * h, axis=0)
