import numpy as np

M_MU = 0.1056583745
M2 = M_MU * M_MU
KB = 0.299792458e-2 * 3.8
PI = np.pi


def wrap(f):
    return (f + PI) % (2 * PI) - PI


def mass_form2(pt1, eta1, phi1, pt2, eta2, phi2):
    E1 = np.sqrt((pt1 * np.cosh(eta1)) ** 2 + M2)
    E2 = np.sqrt((pt2 * np.cosh(eta2)) ** 2 + M2)
    dot = pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))
    return np.sqrt(np.maximum(2.0 * M2 + 2.0 * (E1 * E2 - dot), 0.0))


def mass_form1(pt1, eta1, phi1, pt2, eta2, phi2):
    E1 = np.sqrt(pt1 * pt1 * np.cosh(eta1) ** 2 + M2)
    E2 = np.sqrt(pt2 * pt2 * np.cosh(eta2) ** 2 + M2)
    v = 2 * M2 + 2 * (E1 * E2 - pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2)))
    return np.sqrt(np.clip(v, 0, None))


def ptpair(pt1, phi1, pt2, phi2):
    return np.hypot(pt1 * np.cos(phi1) + pt2 * np.cos(phi2), pt1 * np.sin(phi1) + pt2 * np.sin(phi2))


def valid_of(r1, r2, s1, s2):
    return (np.abs(r1) < 50) & (np.abs(r2) < 50) & (s1 > 0) & (s1 < 10) & (s2 > 0) & (s2 < 10)


def decay_point(pt1, phi1, pt2, phi2, q1, r1, r2, s1, s2, eta1, eta2, m):
    """All inputs float64 arrays. Returns dict."""
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    ptp = np.hypot(px, py)
    det = np.sin(phi2 - phi1)
    valid = valid_of(r1, r2, s1, s2)
    ok = valid & (np.abs(det) > 1e-3) & (ptp > 0)
    n = pt1.shape[0]
    vx = np.zeros(n); vy = np.zeros(n)
    phi1v = phi1.copy(); phi2v = phi2.copy()
    mc = m.copy()
    i = np.nonzero(ok)[0]
    if i.size:
        d = det[i]
        c1 = np.cos(phi1[i]); s1_ = np.sin(phi1[i]); c2 = np.cos(phi2[i]); s2_ = np.sin(phi2[i])
        vxi = (r1[i] * c2 - r2[i] * c1) / d
        vyi = (r1[i] * s2_ - r2[i] * s1_) / d
        path1 = vxi * c1 + vyi * s1_
        path2 = vxi * c2 + vyi * s2_
        qi = q1[i]
        p1 = wrap(phi1[i] - qi * KB * path1 / pt1[i])
        p2 = wrap(phi2[i] + qi * KB * path2 / pt2[i])
        vx[i] = vxi; vy[i] = vyi
        phi1v[i] = p1; phi2v[i] = p2
        mc[i] = mass_form2(pt1[i], eta1[i], p1, pt2[i], eta2[i], p2)
    ptv = ptpair(pt1, phi1v, pt2, phi2v)
    return dict(valid=valid, ok=ok, vx=vx, vy=vy, px=px, py=py, ptp=ptp,
                phi1v=phi1v, phi2v=phi2v, mc=mc, ptv=ptv)


EDGES_ETA = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
EDGES_PT = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
ONIA = (2, 3, 7, 8, 12, 13, 17, 18)
ZC = (4, 8, 9, 13, 14)
PTE = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 1000.0])
REG = {"Jpsi": (2.70, 3.50, 0.005), "psi2S": (3.40, 4.00, 0.005),
       "Ups": (8.90, 10.90, 0.020), "Z": (60.0, 120.0, 0.5)}


def cell_of(pt1, eta1, pt2, eta2):
    pbar = 0.5 * (pt1 + pt2)
    abar = 0.5 * (np.abs(eta1) + np.abs(eta2))
    good = (abar >= 0.0) & (abar < 2.4) & (pbar >= 3.5) & (pbar < 200.0) \
        & (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4)
    ie = np.searchsorted(EDGES_ETA, abar, side="right") - 1
    ip = np.searchsorted(EDGES_PT, pbar, side="right") - 1
    return np.where(good, ie * 5 + ip, -1)


def steps_of(pt1, pt2):
    return (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)


def edges_of(reg):
    lo, hi, w = REG[reg]
    n = int(round((hi - lo) / w))
    return np.linspace(lo, hi, n + 1), n


def new_hist(reg):
    return np.zeros((20, 14, edges_of(reg)[1]))


def fill_hist(h, reg, cells, sel, cell, ptp, mass):
    edges, nb = edges_of(reg)
    keep = sel & (mass >= edges[0]) & (mass < edges[-1]) & np.isin(cell, np.array(cells))
    if not keep.any():
        return
    ib = np.clip(np.searchsorted(edges, mass[keep], side="right") - 1, 0, nb - 1)
    ip = np.clip(np.searchsorted(PTE, ptp[keep], side="right") - 1, 0, 13)
    flat = (cell[keep] * 14 + ip) * nb + ib
    h += np.bincount(flat, minlength=20 * 14 * nb).reshape(20, 14, nb)
