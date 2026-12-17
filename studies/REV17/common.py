# -*- coding: utf-8 -*-
"""REV17 second implementation: shared pieces, written from the README text only."""
import json
import numpy as np

# ---------------------------------------------------------------- constants
M_MU = 0.1056583745

# detector cell grid (from cells.py, re-coded here)
CELL_ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4], dtype=np.float64)
CELL_PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0], dtype=np.float64)
CELL_N_PT = 5
MUON_PT_MIN = 3.5
MUON_ABS_ETA_MAX = 2.4

# T table
T_PT_EDGES = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0,
                       30.0, 40.0, 50.0, 65.0, 80.0, 100.0, 150.0, 1e9],
                      dtype=np.float64)
T_Y_EDGES = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4], dtype=np.float64)

# U table
U_SOFT_EDGES = np.array([3.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0,
                         22.0, 25.0, 30.0, 35.0, 40.0, 50.0, 1e9], dtype=np.float64)
U_HARD_EDGES = np.array([3.5, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0,
                         80.0, 1e9], dtype=np.float64)


def set_threads(n=8):
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(v, str(n))


# ---------------------------------------------------------------- binning
def bin_clip(v, edges):
    """number of edges <= v, minus one, clipped to 0 .. len(edges)-2."""
    v = np.asarray(v, dtype=np.float64)
    idx = np.searchsorted(edges, v, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def cell_of(pt1, eta1, pt2, eta2):
    """flat cell index ieta*5+ipt, -1 where the pair is outside the grid."""
    pt1 = np.asarray(pt1, dtype=np.float64)
    pt2 = np.asarray(pt2, dtype=np.float64)
    eta1 = np.asarray(eta1, dtype=np.float64)
    eta2 = np.asarray(eta2, dtype=np.float64)
    abseta_bar = 0.5 * (np.abs(eta1) + np.abs(eta2))
    pbar_t = 0.5 * (pt1 + pt2)
    muon_ok = ((pt1 > MUON_PT_MIN) & (pt2 > MUON_PT_MIN)
               & (np.abs(eta1) < MUON_ABS_ETA_MAX) & (np.abs(eta2) < MUON_ABS_ETA_MAX))
    ieta = np.searchsorted(CELL_ETA_EDGES, abseta_bar, side="right") - 1
    ipt = np.searchsorted(CELL_PT_EDGES, pbar_t, side="right") - 1
    valid = (muon_ok & (ieta >= 0) & (ipt >= 0)
             & (abseta_bar < CELL_ETA_EDGES[-1]) & (pbar_t < CELL_PT_EDGES[-1]))
    cell = np.where(valid, ieta * CELL_N_PT + ipt, -1)
    return cell.astype(np.int64)


# ---------------------------------------------------------------- kinematics
def fourvec(pt, eta, phi, mass=M_MU):
    """(e, p) arrays from (pT, eta, phi)."""
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    e = np.sqrt(px * px + py * py + pz * pz + mass * mass)
    return e, np.stack([px, py, pz], axis=-1)


def boost_active(e, p, v):
    """active Lorentz boost of a four-vector (e, p) with velocity v.

    p' = p + ((g-1)/v^2 (v.p) + g e) v ;  e' = g (e + v.p)
    """
    e = np.asarray(e, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    v2 = np.sum(v * v, axis=-1)
    g = 1.0 / np.sqrt(1.0 - np.minimum(v2, 1.0 - 1e-15))
    f = np.where(v2 > 0.0, (g - 1.0) / np.where(v2 > 0.0, v2, 1.0), 0.0)
    vp = np.sum(v * p, axis=-1)
    p_new = p + (f * vp + g * e)[..., None] * v
    e_new = g * (e + vp)
    return e_new, p_new


def pair_angles(pt_neg, eta_neg, phi_neg, pt_pos, eta_pos, phi_pos, mass=M_MU):
    """Collins-Soper angles of an event; returns (c=cos(theta), sin(theta), phi)."""
    e_n, p_n = fourvec(pt_neg, eta_neg, phi_neg, mass)
    e_p, p_p = fourvec(pt_pos, eta_pos, phi_pos, mass)
    P_e = e_n + e_p
    P_p = p_n + p_p
    sgn = np.where(P_p[..., 2] >= 0.0, 1.0, -1.0)
    b = P_p / P_e[..., None]
    b2 = np.sum(b * b, axis=-1)
    g = 1.0 / np.sqrt(1.0 - np.minimum(b2, 1.0 - 1e-15))
    f = np.where(b2 > 0.0, (g - 1.0) / np.where(b2 > 0.0, b2, 1.0), 0.0)

    def boost(e, p):
        bp = np.sum(b * p, axis=-1)
        return p + (f * bp - g * e)[..., None] * b

    # beam directions
    zero = np.zeros_like(sgn)
    p_beam1 = np.stack([zero, zero, sgn], axis=-1)
    p_beam2 = np.stack([zero, zero, -sgn], axis=-1)
    a1 = boost(np.ones_like(sgn), p_beam1)
    a2 = boost(np.ones_like(sgn), p_beam2)
    a1 = a1 / np.linalg.norm(a1, axis=-1)[..., None]
    a2 = a2 / np.linalg.norm(a2, axis=-1)[..., None]
    z = a1 - a2
    z = z / np.linalg.norm(z, axis=-1)[..., None]
    x = -(a1 + a2)
    x = x / np.linalg.norm(x, axis=-1)[..., None]
    y = np.cross(z, x)
    l = boost(e_n, p_n)
    l = l / np.linalg.norm(l, axis=-1)[..., None]
    c = np.sum(l * z, axis=-1)
    c = np.clip(c, -1.0, 1.0)
    sth = np.sqrt(np.maximum(1.0 - c * c, 0.0))
    ph = np.arctan2(np.sum(l * y, axis=-1), np.sum(l * x, axis=-1))
    return c, sth, ph


def hfuncs(c, sth, ph):
    """the eight angular functions, shape (...,8)."""
    c = np.asarray(c, dtype=np.float64)
    sth = np.asarray(sth, dtype=np.float64)
    ph = np.asarray(ph, dtype=np.float64)
    s2t = 2.0 * sth * c
    cp = np.cos(ph)
    sp = np.sin(ph)
    c2p = np.cos(2.0 * ph)
    s2p = np.sin(2.0 * ph)
    return np.stack([
        (1.0 - 3.0 * c * c) / 2.0,
        s2t * cp,
        sth * sth * c2p / 2.0,
        sth * cp,
        c,
        sth * sth * s2p,
        s2t * sp,
        sth * sp,
    ], axis=-1)


def f_of(A, h):
    """f = (1 + c^2) + sum_i A_i h_i ; A shape (...,8), h shape (...,8)."""
    A = np.asarray(A, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    c = h[..., 4]
    return (1.0 + c * c) + np.sum(A * h, axis=-1)


def estimator_values(c, sth, ph):
    """the eight 'plain average' quantities of section 4.2, shape (...,8)."""
    c = np.asarray(c, dtype=np.float64)
    sth = np.asarray(sth, dtype=np.float64)
    ph = np.asarray(ph, dtype=np.float64)
    s2t = 2.0 * sth * c
    cp = np.cos(ph)
    sp = np.sin(ph)
    return np.stack([
        4.0 - 10.0 * c * c,
        5.0 * s2t * cp,
        10.0 * sth * sth * np.cos(2.0 * ph),
        4.0 * sth * cp,
        4.0 * c,
        5.0 * sth * sth * np.sin(2.0 * ph),
        5.0 * s2t * sp,
        4.0 * sth * sp,
    ], axis=-1)


# ---------------------------------------------------------------- small helpers
def load_coefficients(path, n_y=2, n_pt=23):
    d = json.load(open(path, encoding="utf-8"))
    meas = np.full((n_y, n_pt, 8), np.nan, dtype=np.float64)
    for i in range(8):
        meas[:, :, i] = np.asarray(d["A%d" % i]["value"], dtype=np.float64)
    return d, meas


def load_k(path):
    d = json.load(open(path, encoding="utf-8"))
    cells = [int(c) for c in d["cells"]]
    k = np.array([float(x) for x in d["k"]], dtype=np.float64)
    return dict(zip(cells, k))


def interp_columns(xc, t, gx, jcol):
    """I(gx; column jcol) with linear interpolation held constant beyond the ends."""
    xp = xc[:, jcol]
    yp = t[:, jcol]
    return np.interp(gx, xp, yp)


def _bracket(xp, gx):
    """linear-interpolation bracket of gx on the increasing points xp, held constant."""
    n = len(xp)
    i = np.searchsorted(xp, gx, side="right") - 1
    i = np.clip(i, 0, n - 2)
    dx = xp[i + 1] - xp[i]
    a = np.where(dx > 0.0, (gx - xp[i]) / np.where(dx > 0.0, dx, 1.0), 0.0)
    return i.astype(np.int32), np.clip(a, 0.0, 1.0)


def t_row_prep(gx, gy, xc, yc):
    """pre-compute the four (flat index, weight) pieces of T_row for a set of rows."""
    gx = np.asarray(gx, dtype=np.float64)
    gy = np.asarray(gy, dtype=np.float64)
    n = gx.size
    j0 = np.clip(np.searchsorted(yc, gy, side="right") - 1, 0, 4)
    d = yc[j0 + 1] - yc[j0]
    fr = np.where(d > 0.0, (gy - yc[j0]) / np.where(d > 0.0, d, 1.0), 0.0)
    fr = np.clip(fr, 0.0, 1.0)
    ia = np.zeros(n, dtype=np.int32)
    aa = np.zeros(n, dtype=np.float64)
    ib = np.zeros(n, dtype=np.int32)
    ab = np.zeros(n, dtype=np.float64)
    for j in range(6):
        m = j0 == j
        if not np.any(m):
            continue
        ia[m], aa[m] = _bracket(xc[:, j], gx[m])
        ib[m], ab[m] = _bracket(xc[:, j + 1], gx[m])
    fidx = np.stack([ia * 6 + j0, (ia + 1) * 6 + j0,
                     ib * 6 + j0 + 1, (ib + 1) * 6 + j0 + 1], axis=0).astype(np.int32)
    wts = np.stack([(1.0 - fr) * (1.0 - aa), (1.0 - fr) * aa,
                    fr * (1.0 - ab), fr * ab], axis=0)
    return fidx, wts


def t_row_eval(t, prep):
    fidx, wts = prep
    tf = t.reshape(-1)
    out = wts[0] * tf[fidx[0]]
    out += wts[1] * tf[fidx[1]]
    out += wts[2] * tf[fidx[2]]
    out += wts[3] * tf[fidx[3]]
    return out


def adjust_tables(prep_draw, A_draw, gu_draw, tbin_draw, ubin_draw,
                  target_T, target_U, n_rounds=20):
    """section 6.5: 20 alternating rounds on T and U."""
    T = np.ones((17, 6), dtype=np.float64)
    U = np.ones((15, 10), dtype=np.float64)
    free = np.zeros((15, 10), dtype=bool)
    free[:11, :] = True
    tbin_draw = np.asarray(tbin_draw, dtype=np.int64)
    ubin_draw = np.asarray(ubin_draw, dtype=np.int64)
    ch_T, ch_U = [], []
    ch_Tp, ch_Up = [], []
    ch_Ub = []
    for r in range(n_rounds):
        w = A_draw * t_row_eval(T, prep_draw) * U.reshape(-1)[gu_draw]
        hm = np.bincount(tbin_draw, weights=w, minlength=102).reshape(17, 6)
        upd = (target_T > 50.0) & (hm > 0.0)
        ratio = np.ones_like(T)
        ratio[upd] = target_T[upd] / hm[upd]
        T = T * ratio
        ch_T.append(float(np.max(np.abs(ratio[upd] - 1.0))) if np.any(upd) else 0.0)
        pos = upd & (target_T > 0.0)
        ch_Tp.append(float(np.max(np.abs(ratio[pos] - 1.0))) if np.any(pos) else 0.0)
        w = A_draw * t_row_eval(T, prep_draw) * U.reshape(-1)[gu_draw]
        hu = np.bincount(ubin_draw, weights=w, minlength=150).reshape(15, 10)
        upd = free & (hu > 0.0)
        ratio = np.ones_like(U)
        ratio[upd] = np.maximum(target_U[upd], 0.0) / hu[upd]
        U = U * ratio
        ch_U.append(float(np.max(np.abs(ratio[upd] - 1.0))) if np.any(upd) else 0.0)
        pos = upd & (target_U > 0.0)
        ch_Up.append(float(np.max(np.abs(ratio[pos] - 1.0))) if np.any(pos) else 0.0)
        big = upd & (target_U > 50.0)
        ch_Ub.append(float(np.max(np.abs(ratio[big] - 1.0))) if np.any(big) else 0.0)
    w = A_draw * t_row_eval(T, prep_draw) * U.reshape(-1)[gu_draw]
    hm = np.bincount(tbin_draw, weights=w, minlength=102).reshape(17, 6)
    hu = np.bincount(ubin_draw, weights=w, minlength=150).reshape(15, 10)
    return T, U, ch_T, ch_U, hm, hu, w, ch_Tp, ch_Up, ch_Ub


def closure_views(target_2d, model_2d, var_2d):
    """section 6.6 for one table; returns the four (chi2, n_bins_used)."""
    s = np.sum(target_2d) / np.sum(model_2d)
    res = []
    for axis in (1, 0):
        x = target_2d.sum(axis=axis)
        y = model_2d.sum(axis=axis) * s
        v = var_2d.sum(axis=axis)
        m = x > 50.0
        chi2 = float(np.sum((x[m] - y[m]) ** 2 / np.maximum(v[m], 1.0)))
        res.append((chi2, int(np.count_nonzero(m))))
    return res
