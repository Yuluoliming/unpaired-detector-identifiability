"""FGREV1 second implementation of the fine-grid solve.

Pure numpy/scipy.  Reads only the task payload and the two input folders.
"""
import json
import os
import time

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

PI = np.pi
TWO_PI = 2.0 * np.pi
HALF_PI = 0.5 * np.pi

PAIR_NAMES = [
    "r_p", "r_n", "c_p", "c_n", "gpt_p", "gpt_n", "ptd_p", "ptd_n",
    "er_p", "er_n", "pg_p", "pg_n", "cdphi", "lever_cm_p", "lever_cm_n",
    "f_pair", "grp_p", "grp_n", "cell_p", "cell_n", "iep", "ien", "w",
]


def wrap(a):
    return ((a + PI) % TWO_PI) - PI


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def soft_window(m, lo, hi, tau):
    return sigmoid((m - lo) / tau) * sigmoid((hi - m) / tau)


def soft_window_d(m, lo, hi, tau):
    u = (m - lo) / tau
    v = (hi - m) / tau
    su = sigmoid(u)
    sv = sigmoid(v)
    return (su * sv) * (sv - su) / tau


def jb(phi):
    return np.clip(np.floor((phi + PI) / (PI / 6.0)), 0, 11).astype(np.int64)


def row_index(phi_p, phi_n, iep, ien):
    jp = jb(phi_p)
    jn = jb(phi_n)
    return ((iep.astype(np.int64) * 12 + jp) * 8 + ien.astype(np.int64)) * 12 + jn


def load_config(root):
    with open(os.path.join(root, "config.json")) as f:
        return json.load(f)


def load_priors(root):
    with np.load(os.path.join(root, "prior.npz")) as z:
        d = {k: z[k] for k in z.files}
    total = sparse.coo_matrix(
        (d["total_v"], (d["total_i"], d["total_j"])), shape=(d["n"][()], d["n"][()])
    ).tocsr()
    parts = {}
    for name in ["bin_averages_EO", "smoothness_EO", "levels_and_steps_KL",
                 "wide_scale_change_E"]:
        parts[name] = sparse.coo_matrix(
            (d[name + "_v"], (d[name + "_i"], d[name + "_j"])),
            shape=(d["n"][()], d["n"][()]),
        ).tocsr()
    return total, parts


def load_block(root, block):
    base = os.path.join(root, block)
    d = {}
    for n in PAIR_NAMES:
        d[n] = np.load(os.path.join(base, n + ".npy"))
    return d


def load_data(root, block):
    with np.load(os.path.join(root, block + "_data.npz")) as z:
        os_ = z["os"]
        hw = z["hw"]
        ss = z["ss"] if "ss" in z.files else None
        band = z["band"] if "band" in z.files else None
    return os_, ss, band, hw


def pass_rows(d, x, use_lever=True):
    """Rows at field vector x (x=0 gives the 'no x' rows)."""
    cell_p = d["cell_p"].astype(np.int64)
    cell_n = d["cell_n"].astype(np.int64)
    ep = cell_p // 96
    en = cell_n // 96
    corr_p = d["grp_p"] < 4
    corr_n = d["grp_n"] < 4
    rp = d["r_p"]
    rn = d["r_n"]
    cp = d["c_p"]
    cn = d["c_n"]
    if x is None:
        Kp = np.zeros_like(ep, dtype=np.float64)
        Kn = np.zeros_like(en, dtype=np.float64)
        rho_p = rp - cp
        rho_n = rn - cn
    else:
        Kp = x[9216 + ep]
        Kn = x[9216 + en]
        rho_p = np.where(corr_p, (rp - cp) * (1.0 + Kp), rp - cp)
        rho_n = np.where(corr_n, (rn - cn) * (1.0 + Kn), rn - cn)
    if not use_lever:
        dphi_p = np.zeros_like(rho_p)
        dphi_n = np.zeros_like(rho_n)
    else:
        lev_p = 0.011392 * d["lever_cm_p"] / d["gpt_p"]
        lev_n = 0.011392 * d["lever_cm_n"] / d["gpt_n"]
        dphi_p = lev_p * rho_p
        dphi_n = -lev_n * rho_n
    phi_p = wrap(d["pg_p"] + dphi_p)
    phi_n = wrap(d["pg_n"] + dphi_n)
    return row_index(phi_p, phi_n, d["iep"], d["ien"])


M_MU = 0.1056583745
KB = 0.011392


def pair_kinematics(x, d, sl=None, layer=None, need_grad=False):
    """Mass of every selected pair and, optionally, dm/dx for the eight
    field coordinates (E,O,K,L of both muons).

    layer: None, or dict with arrays a, d, kappa, eps of length 5 (index by grp).
    """
    if sl is None:
        r_p = d["r_p"]; r_n = d["r_n"]; c_p = d["c_p"]; c_n = d["c_n"]
        gpt_p = d["gpt_p"]; gpt_n = d["gpt_n"]
        ptd_p = d["ptd_p"]; ptd_n = d["ptd_n"]
        er_p = d["er_p"]; er_n = d["er_n"]
        pg_p = d["pg_p"]; pg_n = d["pg_n"]
        cdphi = d["cdphi"]; f_pair = d["f_pair"]
        lever_p = d["lever_cm_p"]; lever_n = d["lever_cm_n"]
        grp_p = d["grp_p"]; grp_n = d["grp_n"]
        cell_p = d["cell_p"].astype(np.int64); cell_n = d["cell_n"].astype(np.int64)
    else:
        r_p = d["r_p"][sl]; r_n = d["r_n"][sl]; c_p = d["c_p"][sl]; c_n = d["c_n"][sl]
        gpt_p = d["gpt_p"][sl]; gpt_n = d["gpt_n"][sl]
        ptd_p = d["ptd_p"][sl]; ptd_n = d["ptd_n"][sl]
        er_p = d["er_p"][sl]; er_n = d["er_n"][sl]
        pg_p = d["pg_p"][sl]; pg_n = d["pg_n"][sl]
        cdphi = d["cdphi"][sl]; f_pair = d["f_pair"][sl]
        lever_p = d["lever_cm_p"][sl]; lever_n = d["lever_cm_n"][sl]
        grp_p = d["grp_p"][sl]; grp_n = d["grp_n"][sl]
        cell_p = d["cell_p"][sl].astype(np.int64); cell_n = d["cell_n"][sl].astype(np.int64)

    corr_p = grp_p < 4
    corr_n = grp_n < 4
    ep = cell_p // 96
    en = cell_n // 96

    if layer is None:
        if x is None:
            zero = np.zeros_like(r_p)
            Kp = zero; Kn = zero
            Ep = zero; Op = zero; En = zero; On = zero
            Lp = zero; Ln = zero
        else:
            Ep = x[cell_p]; Op = x[4608 + cell_p]
            En = x[cell_n]; On = x[4608 + cell_n]
            Kp = x[9216 + ep]; Lp = x[9264 + ep]
            Kn = x[9216 + en]; Ln = x[9264 + en]
        rp_p = np.where(corr_p, c_p + (1.0 + Kp) * (r_p - c_p) + Ep
                        + (ptd_p / 45.0) * Op - Lp / ptd_p, r_p)
        rp_n = np.where(corr_n, c_n + (1.0 + Kn) * (r_n - c_n) + En
                        - (ptd_n / 45.0) * On - Ln / ptd_n, r_n)
        rho_p = np.where(corr_p, (r_p - c_p) * (1.0 + Kp), r_p - c_p)
        rho_n = np.where(corr_n, (r_n - c_n) * (1.0 + Kn), r_n - c_n)
    else:
        a_p = layer["a"][grp_p]; dd_p = layer["d"][grp_p]
        ka_p = layer["kappa"][grp_p]; ep_p = layer["eps"][grp_p]
        a_n = layer["a"][grp_n]; dd_n = layer["d"][grp_n]
        ka_n = layer["kappa"][grp_n]; ep_n = layer["eps"][grp_n]
        rp_p = np.where(corr_p, c_p + (1.0 + ka_p) * (r_p - c_p) + a_p
                        + (ptd_p / 45.0) * dd_p - ep_p / ptd_p, r_p)
        rp_n = np.where(corr_n, c_n + (1.0 + ka_n) * (r_n - c_n) + a_n
                        - (ptd_n / 45.0) * dd_n - ep_n / ptd_n, r_n)
        rho_p = np.where(corr_p, (r_p - c_p) * (1.0 + ka_p), r_p - c_p)
        rho_n = np.where(corr_n, (r_n - c_n) * (1.0 + ka_n), r_n - c_n)

    pT_p = gpt_p / (1.0 + rp_p)
    pT_n = gpt_n / (1.0 + rp_n)

    lev_p = KB * lever_p / gpt_p
    lev_n = KB * lever_n / gpt_n
    dphi_p = lev_p * rho_p
    dphi_n = -lev_n * rho_n
    dl = dphi_n - dphi_p

    d_gen = wrap(pg_n - pg_p)
    sgn = np.where(d_gen >= 0, 1.0, -1.0)
    d_rec = sgn * np.arccos(np.clip(cdphi, -1.0, 1.0))
    a0 = d_gen + f_pair * (d_rec - d_gen)
    ang = a0 + dl
    cosD = np.cos(ang)
    sinD = np.sin(ang)

    sh_p = np.sinh(er_p)
    sh_n = np.sinh(er_n)
    ch_p = np.cosh(er_p)
    ch_n = np.cosh(er_n)
    E_p = np.sqrt((pT_p * ch_p) ** 2 + M_MU ** 2)
    E_n = np.sqrt((pT_n * ch_n) ** 2 + M_MU ** 2)
    T = E_p * E_n - pT_p * pT_n * (cosD + sh_p * sh_n)
    m2 = 2.0 * M_MU ** 2 + 2.0 * T
    mass = np.sqrt(np.maximum(m2, 0.0))

    if not need_grad:
        return mass

    dEdpT_p = pT_p * ch_p ** 2 / E_p
    dEdpT_n = pT_n * ch_n ** 2 / E_n
    dTdpT_p = E_n * dEdpT_p - pT_n * (cosD + sh_p * sh_n)
    dTdpT_n = E_p * dEdpT_n - pT_p * (cosD + sh_p * sh_n)
    dTdcos = -pT_p * pT_n
    dpTdp = -pT_p / (1.0 + rp_p)
    dm_drp_p = dTdpT_p * dpTdp / mass
    dpTdp_n = -pT_n / (1.0 + rp_n)
    dm_drp_n = dTdpT_n * dpTdp_n / mass
    dm_dcos_p = dTdcos * sinD * lev_p / mass
    dm_dcos_n = dTdcos * sinD * lev_n / mass

    rc_p = (r_p - c_p) * corr_p
    rc_n = (r_n - c_n) * corr_n
    dm_dEp = dm_drp_p * corr_p
    dm_dOp = dm_drp_p * corr_p * (ptd_p / 45.0)
    dm_dKp = dm_drp_p * rc_p + dm_dcos_p * rc_p
    dm_dLp = dm_drp_p * corr_p * (-1.0 / ptd_p)
    dm_dEn = dm_drp_n * corr_n
    dm_dOn = dm_drp_n * corr_n * (-ptd_n / 45.0)
    dm_dKn = dm_drp_n * rc_n + dm_dcos_n * rc_n
    dm_dLn = dm_drp_n * corr_n * (-1.0 / ptd_n)
    return mass, (dm_dEp, dm_dOp, dm_dKp, dm_dLp, dm_dEn, dm_dOn, dm_dKn, dm_dLn)


def prior_quadratic_rebuilt(x, cfg):
    """x^T P x via the recipe of SPEC 2.8 (not via the stored triplets)."""
    ell = cfg["ell"]
    eta_c = -2.4 + (np.arange(48) + 0.5) * 0.1
    sE = np.full(48, 2e-3)
    sO = np.where(np.abs(eta_c) < 1.2, 2e-3, 8e-3)
    E = x[:4608].reshape(48, 96)
    O = x[4608:9216].reshape(48, 96)
    K = x[9216:9264]
    L = x[9264:9312]
    q = 0.0
    for X, sc in ((E, sE), (O, sO)):
        for be in range(8):
            s = sc[6 * be]
            for bp in range(12):
                blk = X[6 * be:6 * be + 6, 8 * bp:8 * bp + 8]
                q += (1.0 / 48.0) ** 2 / s ** 2 * blk.sum() ** 2
        for e in range(1, 48):
            wgt = 1.0 / (0.5 * (sc[e] + sc[e - 1]) * 0.1 / (0.6 * ell)) ** 2
            q += wgt * np.sum((X[e] - X[e - 1]) ** 2)
        for e in range(48):
            wgt = 1.0 / (sc[e] * (2 * np.pi / 96) / ((np.pi / 6) * ell)) ** 2
            q += wgt * np.sum((X[e] - np.roll(X[e], 1)) ** 2)
    for X, sigma in ((K, 0.15), (L, 3e-3)):
        for be in range(8):
            q += (1.0 / 6.0) ** 2 / sigma ** 2 * X[6 * be:6 * be + 6].sum() ** 2
        for e in range(1, 48):
            wgt = 1.0 / (sigma * 0.1 / (0.6 * ell)) ** 2
            q += wgt * (X[e] - X[e - 1]) ** 2
    s_level = 2e-3
    l0 = 2e-3 / np.sqrt(12)
    s_step = 2e-3 * 0.1 / (0.6 * ell)
    t0 = s_step / np.sqrt(96)
    v = E.mean(axis=1)
    for be in range(8):
        u = v[6 * be:6 * be + 6].mean()
        q += (1.0 / s_level ** 2 - 1.0 / l0 ** 2) * u ** 2
    for e in range(1, 48):
        q += (1.0 / s_step ** 2 - 1.0 / t0 ** 2) * (v[e] - v[e - 1]) ** 2
    return float(q)

