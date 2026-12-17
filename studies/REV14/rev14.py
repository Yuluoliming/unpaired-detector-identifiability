# -*- coding: utf-8 -*-
"""Second implementation (REV14): layer, bins, statistics, fit, expected centre.
Written from the frozen text sections 3, 6.0-6.4 and the kit README only."""
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor

MMU = 0.1056583745
PT_REF = 45.0
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
NPT = 5
Z_CELLS = [4, 8, 9, 13, 14, 19]
J_CELLS = [1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18]
WINDOW = {"Z": (81.0, 101.0), "J": (2.95, 3.25)}
SHIFT = {"Z": 91.0, "J": 3.1}
NCLASS = {"Z": 4, "J": 1}
CELLS = {"Z": Z_CELLS, "J": J_CELLS}
NBINS = {"Z": 6 * 12 * 4, "J": 12 * 12}
NTHREADS = 8
CHUNK = 1_000_000
KEYS = ["q", "pt_gen", "eta_gen", "phi_gen", "r", "center", "eta_reco", "phi_reco", "weight"]


def load_sample(path):
    d = np.load(path)
    s = {k: np.ascontiguousarray(d[k]) for k in KEYS}
    s["n"] = int(d["n_pair_draws"])
    assert s["q"].shape[0] == 2 * s["n"] and s["weight"].shape[0] == s["n"]
    return s


def _bin_half_open(x, edges):
    idx = np.searchsorted(edges, x, side="right") - 1
    ok = (x >= edges[0]) & (x < edges[-1])
    return np.where(ok, idx, -1)


def apply_layer(q, pt, eta, phi, r, center, theta):
    """returns corrected residual r' for muons. theta: 12 = (a,kappa,c,s,d,eps) g0 then g1."""
    th = np.asarray(theta, dtype=np.float64).reshape(2, 6)
    ae = np.abs(eta)
    g = np.where(ae < 1.2, 0, np.where(ae < 2.4, 1, -1))
    gi = np.maximum(g, 0)
    a = th[gi, 0]; kap = th[gi, 1]; c = th[gi, 2]; s = th[gi, 3]; d = th[gi, 4]; eps = th[gi, 5]
    rp = (center + (1.0 + kap) * (r - center)
          + q * (pt / PT_REF) * (c * np.cos(phi) + s * np.sin(phi) + d)
          + a - eps / pt)
    return np.where(g >= 0, rp, r)


def _chunk_stats(s, i0, i1, theta, res):
    n = s["n"]
    j0, j1 = n + i0, n + i1
    cells = np.array(CELLS[res])
    cellpos = -np.ones(25, dtype=np.int64)
    cellpos[cells] = np.arange(len(cells))
    out = []
    pt_c = []; rr = []
    for a0, a1 in ((i0, i1), (j0, j1)):
        q = s["q"][a0:a1].astype(np.float64)
        pt = s["pt_gen"][a0:a1]
        r = s["r"][a0:a1]
        rp = apply_layer(q, pt, s["eta_gen"][a0:a1], s["phi_gen"][a0:a1], r, s["center"][a0:a1], theta)
        rr.append((r, rp))
        pt_c.append(pt / (1.0 + rp))
    ok = (rr[0][0] > -1.5) & (rr[1][0] > -1.5) & (rr[0][1] > -1.0) & (rr[1][1] > -1.0)
    ok &= np.isfinite(pt_c[0]) & np.isfinite(pt_c[1])
    q1 = s["q"][i0:i1].astype(np.int64); q2 = s["q"][j0:j1].astype(np.int64)
    opp = (q1 == -q2)
    ok &= opp
    eta1 = s["eta_reco"][i0:i1]; eta2 = s["eta_reco"][j0:j1]
    phi1 = s["phi_reco"][i0:i1]; phi2 = s["phi_reco"][j0:j1]
    pt1, pt2 = pt_c
    ok &= (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4)
    pbar = 0.5 * (pt1 + pt2); ebar = 0.5 * (np.abs(eta1) + np.abs(eta2))
    ieta = _bin_half_open(ebar, ETA_EDGES); ipt = _bin_half_open(pbar, PT_EDGES)
    ok &= (ieta >= 0) & (ipt >= 0)
    cell = np.where(ok, ieta * NPT + ipt, 0)
    pos = cellpos[cell]
    ok &= pos >= 0
    # mass
    def comp(pt, eta, phi):
        px = pt * np.cos(phi); py = pt * np.sin(phi); pz = pt * np.sinh(eta)
        E = np.sqrt(px * px + py * py + pz * pz + MMU * MMU)
        return px, py, pz, E
    x1 = comp(pt1, eta1, phi1); x2 = comp(pt2, eta2, phi2)
    m2 = 2 * MMU * MMU + 2 * (x1[3] * x2[3] - x1[0] * x2[0] - x1[1] * x2[1] - x1[2] * x2[2])
    mass = np.sqrt(np.maximum(m2, 0.0))
    lo, hi = WINDOW[res]
    ok &= (mass >= lo) & (mass < hi)
    if not ok.any():
        return None
    # positive / negative muon (by generator charge)
    p1 = (q1 == 1)
    ipos_pt = np.where(p1, pt1, pt2); ineg_pt = np.where(p1, pt2, pt1)
    Q = 1.0 / ipos_pt - 1.0 / ineg_pt
    phipos = np.where(p1, phi1, phi2)
    pb = np.floor((phipos + np.pi) / (np.pi / 6.0)).astype(np.int64)
    pb = np.clip(pb, 0, 11)
    if res == "Z":
        gp = (np.abs(np.where(p1, eta1, eta2)) >= 1.2).astype(np.int64)
        gn = (np.abs(np.where(p1, eta2, eta1)) >= 1.2).astype(np.int64)
        cls = 2 * gp + gn
    else:
        cls = np.zeros_like(pb)
    nc = NCLASS[res]
    b = (pos * 12 + pb) * nc + cls
    w = s["weight"][i0:i1]
    b = b[ok]; w = w[ok]; mm = mass[ok] - SHIFT[res]; Qk = Q[ok]
    nb = NBINS[res]
    return (np.bincount(b, minlength=nb).astype(np.float64),
            np.bincount(b, weights=w, minlength=nb),
            np.bincount(b, weights=w * mm, minlength=nb),
            np.bincount(b, weights=w * mm * mm, minlength=nb),
            np.bincount(b, weights=w * Qk, minlength=nb),
            int((~opp).sum()))


def bin_stats(s, theta, res):
    """returns dict of per-bin arrays: n, mean, var, Q ; plus count of same-charge pairs."""
    n = s["n"]
    starts = list(range(0, n, CHUNK))
    def job(i0):
        return _chunk_stats(s, i0, min(i0 + CHUNK, n), theta, res)
    with ThreadPoolExecutor(NTHREADS) as ex:
        parts = list(ex.map(job, starts))
    nb = NBINS[res]
    tot = [np.zeros(nb) for _ in range(5)]
    same = 0
    for p in parts:
        if p is None:
            continue
        for k in range(5):
            tot[k] += p[k]
        same += p[5]
    cnt, sw, swm, swm2, swq = tot
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = swm / sw
        var_w = swm2 / sw - mu * mu
        var = var_w * cnt / (cnt - 1.0)
        var = np.where(cnt >= 2, var, np.nan)
        mean = mu + SHIFT[res]
        Qm = swq / sw
    return {"n": cnt, "mean": mean, "var": var, "Q": Qm, "same_charge": same}


def stat_vector(stZ, stJ, usedZ, usedJ):
    parts = []
    for st, used in ((stZ, usedZ), (stJ, usedJ)):
        parts.append(np.stack([st["mean"][used], st["var"][used], st["Q"][used]], axis=1).reshape(-1))
    return np.concatenate(parts)


class Model:
    """a model (or pseudo-data) sample pair whose statistics vector is S(theta)."""
    def __init__(self, sZ, sJ, usedZ, usedJ):
        self.sZ, self.sJ, self.usedZ, self.usedJ = sZ, sJ, usedZ, usedJ
        self.n_eval = 0
    def S(self, theta):
        self.n_eval += 1
        return stat_vector(bin_stats(self.sZ, theta, "Z"), bin_stats(self.sJ, theta, "J"),
                           self.usedZ, self.usedJ)


def fit(Sobs, Sfun, J, C, psig, tol, max_fits, finite_mask=None, log=print):
    """Section 6.3. Sfun(theta)->S. tol: per-parameter move threshold (absolute).
    Returns theta_hat, n_fits, chi2, converged, theta1, S0, steps."""
    npar = J.shape[1]
    if finite_mask is None:
        finite_mask = np.isfinite(Sobs)
    f = finite_mask
    Jm = J[f]; Cm = C[np.ix_(f, f)]
    Ci = np.linalg.inv(Cm)
    Pi = np.diag(1.0 / psig ** 2)
    H = Jm.T @ Ci @ Jm + Pi
    Hi = np.linalg.inv(H)
    So = Sobs[f]
    theta = np.zeros(npar)
    S = Sfun(theta)[f]
    step = Hi @ (Jm.T @ Ci @ (So - S))      # theta_1 (theta_0 = 0, P^-1 theta_0 = 0)
    theta1 = step.copy()
    theta = step.copy()
    nf = 1
    S0 = S.copy()
    last_S = S
    last_step = step
    converged = bool(np.all(np.abs(step) < tol))
    steps = [step.copy()]
    while (not converged) and nf < max_fits:
        S = Sfun(theta)[f]
        step = Hi @ (Jm.T @ Ci @ (So - S) - Pi @ theta)
        theta = theta + step
        nf += 1
        last_S, last_step = S, step
        steps.append(step.copy())
        converged = bool(np.all(np.abs(step) < tol))
    res = So - (last_S + Jm @ last_step)
    chi2 = float(res @ Ci @ res)
    return theta, nf, chi2, converged, theta1, S0, steps
