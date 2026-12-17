"""HDREV1 common helpers: mass forms, decay point, cells, histogram filling.

Independent implementation written only from task_book/HDREV1_payload/SPEC.md
(copied to studies/HDREV1/payload/SPEC.md).
"""
import numpy as np

M_MU = 0.1056583745
M2 = M_MU * M_MU
PI = np.pi
KB = 0.299792458e-2 * 3.8

ABAR_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4], dtype=np.float64)
PBAR_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0], dtype=np.float64)
PTE = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 1000.0],
               dtype=np.float64)
NPTB = 14

ONIA_CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
Z_CELLS = (4, 8, 9, 13, 14)

REGIONS = {
    "Jpsi": (2.70, 3.50, 0.005),
    "psi2S": (3.40, 4.00, 0.005),
    "Ups": (8.90, 10.90, 0.020),
    "Z": (60.0, 120.0, 0.5),
}


def region_edges(reg):
    lo, hi, w = REGIONS[reg]
    n = int(round((hi - lo) / w))
    return np.linspace(lo, hi, n + 1), n


def wrap(f):
    return (f + PI) % (2.0 * PI) - PI


def mass_form1(pt1, eta1, phi1, pt2, eta2, phi2):
    """SPEC 2, Form 1 (Z table only)."""
    c1 = np.cosh(eta1)
    c2 = np.cosh(eta2)
    e1 = np.sqrt(pt1 * pt1 * (c1 * c1) + M2)
    e2 = np.sqrt(pt2 * pt2 * (c2 * c2) + M2)
    dot = pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))
    return np.sqrt(np.clip(2.0 * M2 + 2.0 * (e1 * e2 - dot), 0.0, None))


def mass_form2(pt1, eta1, phi1, pt2, eta2, phi2):
    """SPEC 2, Form 2 (charmonium, Upsilon, moved mass)."""
    c1 = np.cosh(eta1)
    c2 = np.cosh(eta2)
    e1 = np.sqrt((pt1 * c1) * (pt1 * c1) + M2)
    e2 = np.sqrt((pt2 * c2) * (pt2 * c2) + M2)
    dot = pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))
    return np.sqrt(np.maximum(2.0 * M2 + 2.0 * (e1 * e2 - dot), 0.0))


def ptpair(pt1, phi1, pt2, phi2):
    return np.hypot(pt1 * np.cos(phi1) + pt2 * np.cos(phi2),
                    pt1 * np.sin(phi1) + pt2 * np.sin(phi2))


def decay_point(pt1, phi1, pt2, phi2, q1, r1, r2, s1, s2):
    """SPEC 4. Returns dict of arrays (valid, ok, vx, vy, phi1v, phi2v, ptv, L...)."""
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    ptp = np.hypot(px, py)
    det = np.sin(phi2 - phi1)
    valid = ((np.abs(r1) < 50.0) & (np.abs(r2) < 50.0)
             & (s1 > 0.0) & (s1 < 10.0) & (s2 > 0.0) & (s2 < 10.0))
    ok = valid & (np.abs(det) > 1e-3) & (ptp > 0.0)

    d = np.where(ok, det, 1.0)          # safe divisor; only ok entries are used
    vx = (r1 * np.cos(phi2) - r2 * np.cos(phi1)) / d
    vy = (r1 * np.sin(phi2) - r2 * np.sin(phi1)) / d
    path1 = vx * np.cos(phi1) + vy * np.sin(phi1)
    path2 = vx * np.cos(phi2) + vy * np.sin(phi2)

    phi1v = np.where(ok, wrap(phi1 - q1 * KB * path1 / pt1), phi1)
    phi2v = np.where(ok, wrap(phi2 + q1 * KB * path2 / pt2), phi2)
    return dict(valid=valid, ok=ok, vx=vx, vy=vy, path1=path1, path2=path2,
                phi1v=phi1v, phi2v=phi2v, px=px, py=py, ptp=ptp, det=det)


def cell_of(pt1, eta1, pt2, eta2):
    """SPEC 5.1. Returns int array, -1 where invalid."""
    pbar = 0.5 * (pt1 + pt2)
    abar = 0.5 * (np.abs(eta1) + np.abs(eta2))
    ieta = np.searchsorted(ABAR_EDGES, abar, side="right") - 1
    ipt = np.searchsorted(PBAR_EDGES, pbar, side="right") - 1
    cell = ieta * 5 + ipt
    bad = (~((abar >= 0.0) & (abar < 2.4))
           | ~((pbar >= 3.5) & (pbar < 200.0))
           | (pt1 <= 3.5) | (pt2 <= 3.5)
           | (np.abs(eta1) >= 2.4) | (np.abs(eta2) >= 2.4))
    return np.where(bad, -1, cell).astype(np.int64)


def steps_mask(pt1, pt2):
    return (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)


_NC = 40


def cell_lookup(cells):
    lu = np.zeros(_NC, dtype=bool)
    lu[list(cells)] = True
    return lu


def cell_sel(cell, cells):
    lu = cell_lookup(cells)
    return lu[np.clip(cell, 0, _NC - 1)] & (cell >= 0)


def fill_hist(h, reg, cells, sel, cell, ptpair_arr, mass):
    """SPEC 5.2. h: (20, 14, nb) float64; returns new h."""
    edges, nb = region_edges(reg)
    keep = sel & (mass >= edges[0]) & (mass < edges[-1]) & cell_sel(cell, cells)
    c = cell[keep]
    mm = mass[keep]
    pp = ptpair_arr[keep]
    ib = np.clip(np.searchsorted(edges, mm, side="right") - 1, 0, nb - 1)
    ip = np.clip(np.searchsorted(PTE, pp, side="right") - 1, 0, NPTB - 1)
    flat = c * (NPTB * nb) + ip * nb + ib
    cnt = np.bincount(flat, minlength=20 * NPTB * nb)
    return h + cnt.reshape(20, NPTB, nb).astype(np.float64)


def new_hist(reg):
    _, nb = region_edges(reg)
    return np.zeros((20, NPTB, nb), dtype=np.float64)
