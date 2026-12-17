# -*- coding: utf-8 -*-
"""The phi rows of the frozen text inside the twelve-parameter joint fit of J/psi and Z (probe).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Ziqing 2026-12-04: "现在提交 然后把phi分格接进拟合"; 2026-12-03: "可以照实报，网络版提前" (phi binning as frozen, the
twelve parameters untouched, no tolerance added to these rows; a non-closure is written as "the family is not enough").

The fit.  Candidate B' (kbase4_Vzh_zc.json; inputs through pr_export.py) with two changes:
  1. per cell, the three rows (mean, variance, charge) of the whole window are replaced by three rows per sub-cell
     (phi bin of the positive muon x class): mean mass, variance (n - 1), Q, inside the frozen window.  The
     window's total count, the control bins, the tail row, the yield rows and the twelve prior rows stay.
  2. the model is evaluated exactly at every iterate (pr_engine.py); no table, no quadratic form; c and s are free.
Parameters: theta (12), per cell (N_m, N_c, k0, k1): 64, as before.

A sub-cell's prediction.  Raw sums add: with n_s the data's count of the sub-cell (counts are not a statistic of
the frozen text, so the sub-cell's own count is taken as it is) and bg_a = k0 T0[s, a] + k1 T1[s, a] the
background's sums (a: 1, x, x^2, x^3, x^4, q, q^2, x q, x^2 q),
    n_s E[f_a] = (n_s - bg_0) E_sig[f_a](theta) + bg_a,     mean = E[x], variance = E[x^2] - E[x]^2, Q = E[q].
The rows' covariance is the expected one at the point where everything is frozen (not the data's own moments:
a row whose error comes from its own sample is biased by about -1.4 / sqrt(n) per variance row, all of one sign):
    data          3 x 3 per sub-cell from the mixture's central moments / n_s; the count row: its prediction
    template      the same-sign counts' noise, sum_i k_i^2 (power sums), through the map source -> sub-cells; it
                  ties the count row to every sub-cell row (whitened together, as bg_like.window_cov)
    J/psi shares  multinomial noise of the side-band shares; noise of the side bands' mean q
    model         the model's own sampling error per sub-cell from the sums with w^2 (deviation D3, 2026-12-03);
                  J/psi: the weight choice below the steps W2 - W1 of 2026-12-03 as one common shift per cell
Control rows: (dc - fc N_c - k sc) / sqrt(max(mu, 1) + rho k^2 sc), frozen at the same point (pr_export.py: this
is B' "self-consistent", at most 0.035 sigma from B').

Choices (all mine as technical details unless a decision is named)
  choice                               reason                                           source / effect / check
  rows replace the cell-level three    the frozen statistics are per sub-cell; keeping   summed over sub-cells the data and
                                       both would count the same pairs twice             the model give back B' (KD1-4, KE1-2)
  mixture fraction from the data's     the model has no phi-dependent efficiency; the    PE2: model flat in phi, data not
  n_s, not from the model's share      data's count carries it
  J/psi background per sub-cell:       2026-11-28 (Ziqing): the kinematics of the        variant "flat" (share = n_s / n_cell):
  total from the cell's template,      background under the peak are taken from the      movement reported
  share over phi from the opposite-    side bands' opposite-sign pairs, the total from
  sign side bands (half each), mean q  the same-sign template.  2026-12-03: side band /
  from the side bands                  window is flat in phi in 11 of 13 cells while
                                       same sign / opposite sign is not
  Z background per sub-cell: per       the Z side bands are 65 % signal tail (2026-11-   variants "cell" (no class structure) and
  (cell, class) the same-sign pairs    29), so they say nothing; classes differ in       "direct" (the same-sign pairs of the
  in both roles x the cell's k(x);     kinematics, so mass shape and q are taken per     sub-cell itself): movement reported
  flat in phi inside the class         class; real muons share the signal's acceptance
  (share = n_s / n_class of the data)  in phi
  exact model, central differences,    the engine counts in hard bins; a forward-        KL5 (recovery with the engine in the
  a step accepted only if the exact    difference Gauss-Newton stops at its own fixed    loop)
  objective falls                      point (2026-12-04, stretch function)
  used sub-cells: at least 100 data    frozen 6.1 (100 expected pairs); every populated  PD2: smallest 9,518 (Z), 1,972 (J/psi)
  pairs in the window                  sub-cell is far above

Known answers (written before the first run of this file, 2026-12-04):
  KL1  rows that did not change: at B' self-consistent, with pr_export's frozen denominators, my control, tail,
       prior and yield rows equal the old library's to 1e-9, and my count row, fed the old window share, equals
       the old (jointly whitened) count row to 1e-9.
  KL2  the same-sign template's symmetry: per Z cell the class-1 and class-2 mass sums are equal and their q sums
       opposite, to 1e-12 relative; the window's same-sign count per bin equals the layer's sw to 1e-9.
  KL3  one sub-cell per cell (the sums of all sub-cells pooled, the old model's mean and variance as the signal):
       my mixture mean equals bg_like.predict's to 1e-9 GeV and my variance to 1e-3 relative (the old formula uses
       per-bin means and unbiased per-bin variances of the template, mine the pairs' own sums).
  KL5  recovery with the engine in the loop: every row replaced by the model's own prediction at theta* (B'
       self-consistent with c_g0, s_g0, c_g1, s_g1 = +3e-4, -5e-4, +2e-3, -1e-3), start at B' self-consistent
       (c = s = 0): the fit returns theta* to 0.05 of the fit's own errors in every parameter whose error is below
       0.9 of its prior.
Predictions for the fit on data (written before it, 2026-12-04; probability):
  PF1 (0.7)   |c_g0| < 4e-4 and 1.0e-3 < s_g0 < 1.6e-3 (2026-12-03, modulation only, old selection: -0.9e-4, +1.32e-3).
  PF2 (0.6)   2.4e-3 < c_g1 < 3.6e-3 and -1.4e-3 < s_g1 < -0.3e-3 (then: +3.02e-3, -0.82e-3).
  PF3 (0.75)  errors: c_g0, s_g0 below 1.0e-4; c_g1, s_g1 below 1.6e-4.
  PF4 (0.8)   the Z mean rows of sub-cells with one muon in each |eta| group (classes 1, 2: 96 rows) do not close:
              chi2 above 1,000.  (0.6) the 36 Z mean rows of class 0 stay below 120.
  PF5 (0.6)   J/psi mean and charge rows together (192 rows): chi2 between 250 and 450.
  PF6 (0.5)   variance rows: chi2 per row between 1.0 and 2.5 for both resonances.
  PF7 (0.6)   a_g0, a_g1, kappa_g0, kappa_g1 each within 2 of B's errors of B'.
  PF8 (0.55)  the error of d_g1 falls below 3.3e-4 (B': 4.4e-4): the mean-mass difference of classes 1 and 2
              measures d_g0 - d_g1.
  PF9 (0.6)   the fit reaches the stopping rule (no theta moves by 0.02 of its error) within 8 iterations.
Outcome of KL5 (2026-12-04): FAILS as written.  The fit converged in three iterations (chi2 876.9, 5.39, 5.27) and
returned c, s, d to 0.03 sigma, but kappa_g0, kappa_g1, eps_g0, a_g0, a_g1 are off by 0.21 to 0.33 sigma.  The test
was mine and wrong: I replaced the data rows by the prediction at theta* and left the twelve prior rows, the
thirteen tail rows (N_c - N_m) / sigma and the yield rows as they are, and those are not zero at theta* (8.1 in
chi2 there; the fit ends at 5.27, below it).  So theta* is not the minimum.  The size is the one recorded on
2026-11-30 for the cell-level fit (the tail rows shift kappa_g0 by -0.33 sigma).  Written before the second run:
  KL5b  the same with the truth made stationary: N_c = N_m and N_m = (sum of N_m) x the model's share in every
        cell (tail and yield rows zero at the truth), the prior rows centred at theta*.  The fit returns theta* to
        0.05 of its errors in every parameter (all twelve are judged now) and chi2 ends below 0.05.
usage (no arguments)   PR_WHAT = ka | recover | recover2 | fit     -> pr_like_<what>.json (+ .npz for fit)
"""
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import solve_triangular

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.stdout.reconfigure(encoding="utf-8")
J_ = lambda p: json.load(open(p, encoding="utf-8"))
tl = lambda m: print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)
META = J_(os.path.join(HERE, "pr_inputs.json"))
INP = np.load(os.path.join(HERE, "pr_inputs.npz"))
DAT = np.load(os.path.join(HERE, "pr_data.npz"))
PRIOR, NAMES = np.array(INP["prior"], float), META["names"]
RES = ("Z", "J")
NCLS = {"Z": 4, "J": 1}
WIN = {"Z": (81.0, 101.0), "J": (2.95, 3.25)}
CTRL = {"Z": ((60.0, 76.0), (106.0, 120.0)), "J": ((2.70, 2.90), (3.30, 3.50))}
STEP = np.array([2e-4, 0.01, 2e-4, 2e-4, 5e-4, 5e-4, 2e-4, 0.01, 4e-4, 4e-4, 5e-4, 5e-4])
SL = {"Z": 12, "J": 32}
W12 = os.path.join(PROBES, "2026-12-03_jpsi_table_cut_after_kernel")
MIN_PAIRS = 100
CENTRE = np.zeros(12)                    # centre of the prior rows (moved only by the recovery test KL5b)


def _masks(res):
    e = DAT["edges_" + res]
    c = 0.5 * (e[1:] + e[:-1])
    inb = lambda lo, hi: (c > lo) & (c < hi)
    return inb(*WIN[res]), inb(*CTRL[res][0]), inb(*CTRL[res][1])


def _pmat(S, xw, idx):
    """sum_i xw_i^p * [S_i[idx[a][b]]] for p = 0, 1, 2 -> three (d, d) matrices; S (bins, 9)."""
    idx = np.asarray(idx)
    M = S[:, idx]                                             # (bins, d, d)
    return [np.tensordot(xw ** p, M, axes=(0, 0)) for p in range(3)]


POW3 = [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
POW4 = [[0, 1, 2, 5], [1, 2, 3, 7], [2, 3, 4, 8], [5, 7, 8, 6]]


def build(mode_j="side", mode_z="class"):
    """The static part of every cell."""
    cells = []
    for res in RES:
        win, lo, hi = _masks(res)
        ncl = NCLS[res]
        w12 = (J_(os.path.join(W12, "jtc_table.json"))["theta0"], J_(os.path.join(W12, "jtc_w2_base.json"))["theta0"]) if res == "J" else None
        for ic, c in enumerate(META["cells"][res]):
            p = "%s_%d_" % (res, c)
            num = INP[p + "num"]
            os_, ss_ = DAT["os_" + res][ic], DAT["ss_" + res][ic]          # (sub, bins, 9)
            xw, sw = INP[p + "xw"], INP[p + "sw"]
            nwin = os_[:, win, 0].sum(axis=1)
            used = np.flatnonzero(nwin >= MIN_PAIRS)
            d = os_[used][:, win].sum(axis=1)                               # (ns, 9)
            n = d[:, 0]
            mean = d[:, 1] / n
            y = np.stack([mean, (d[:, 2] - n * mean ** 2) / (n - 1.0), d[:, 5] / n], axis=1)
            cl = used % ncl
            C = {"res": res, "cell": int(c), "xc": INP[p + "xc"], "dc": INP[p + "dc"], "fc": INP[p + "fc"], "sc": INP[p + "sc"], "sd_old": INP[p + "sd"],
                 "xw": xw, "sw": sw, "S0": float(sw.sum()), "S1": float((xw * sw).sum()), "N_m0": float(num[0]), "M": float(num[8]), "rho": float(num[2]),
                 "n_tot": float(num[3]), "old": num, "used": used, "cls": cl, "phi": used // ncl, "n": n, "y": y.copy(), "data9": d, "sources": []}
            assert abs(nwin.sum() - num[3]) < 0.5, (res, c)
            ssw = 0.5 * ss_[:, win]                                         # (sub, bins, 9), half per role entry
            C["sw_check"] = float(np.abs(ssw[..., 0].sum(axis=0) - sw).max())
            T = np.zeros((used.size, int(win.sum()), 9))
            if res == "J":
                Sc = ssw.sum(axis=0)                                        # the cell's pairs per window bin
                Sc[:, 5:] = 0.0
                L, H = os_[used][:, lo].sum(axis=1), os_[used][:, hi].sum(axis=1)       # (ns, 9) side bands
                g = 0.5 * (L[:, 0] / L[:, 0].sum() + H[:, 0] / H[:, 0].sum()) if mode_j == "side" else n / n.sum()
                qb = 0.5 * (L[:, 5] / L[:, 0] + H[:, 5] / H[:, 0])
                q2 = 0.5 * (L[:, 6] / L[:, 0] + H[:, 6] / H[:, 0])
                T[:, :, :5] = g[:, None, None] * Sc[None, :, :5]
                T[:, :, 5], T[:, :, 6] = (g * qb)[:, None] * Sc[None, :, 0], (g * q2)[:, None] * Sc[None, :, 0]
                T[:, :, 7], T[:, :, 8] = (g * qb)[:, None] * Sc[None, :, 1], (g * qb)[:, None] * Sc[None, :, 2]
                mp = np.zeros((used.size, 4, 3))
                mp[:, 0, 0] = mp[:, 1, 1] = mp[:, 2, 2] = g
                mp[:, 3, 0] = g * qb
                C["sources"].append({"P": _pmat(Sc, xw, POW3), "map": mp, "count": np.array([1.0, 0.0, 0.0])})
                pl, ph = L[:, 0] / L[:, 0].sum(), H[:, 0] / H[:, 0].sum()
                C["cov_g"] = 0.25 * ((np.diag(pl) - np.outer(pl, pl)) / L[:, 0].sum() + (np.diag(ph) - np.outer(ph, ph)) / H[:, 0].sum())
                vq = lambda A: np.maximum(A[:, 6] / A[:, 0] - (A[:, 5] / A[:, 0]) ** 2, 0.0) / A[:, 0]
                C["var_qb"] = 0.25 * (vq(L) + vq(H))
                C["g"], C["qb"] = g, qb
                C["wdelta"] = np.array([w12[1][str(c)][q] - w12[0][str(c)][q] for q in ("mean", "var", "charge")])
            else:
                Sk = ssw.reshape(12, ncl, -1, 9).sum(axis=0)                # (class, bins, 9)
                ncls = np.array([n[cl == k].sum() for k in range(ncl)])
                C["sym_check"] = float(max(np.abs(Sk[1, :, :5] - Sk[2, :, :5]).max() / max(np.abs(Sk[1, :, :5]).max(), 1e-300),
                                           np.abs(Sk[1, :, 5] + Sk[2, :, 5]).max() / max(np.abs(Sk[1, :, 5]).max(), 1e-300)))
                if mode_z == "class":
                    f = n / ncls[cl]
                    T = f[:, None, None] * Sk[cl]
                elif mode_z == "cell":
                    Sc = Sk.sum(axis=0)
                    Sc[:, 5:] = 0.0
                    T = (n / n.sum())[:, None, None] * Sc[None]
                    f = n / n.sum()
                else:                                                       # "direct": the sub-cell's own entries
                    T = ssw[used].copy()
                    f = n / ncls[cl]
                for k, sign in ((0, 0.0), (3, 0.0), (1, 1.0)):
                    sel = np.flatnonzero((cl == k) | ((cl == 2) & (k == 1)))
                    if sel.size == 0:
                        continue
                    dsrc = 4 if k == 1 else 3
                    mp = np.zeros((used.size, 4, dsrc))
                    for a in range(3):
                        mp[sel, a, a] = f[sel]
                    if k == 1:
                        mp[sel, 3, 3] = f[sel] * np.where(cl[sel] == 1, 1.0, -1.0)
                    P = _pmat(Sk[k], xw, POW4 if k == 1 else POW3)
                    cnt = np.zeros(dsrc)
                    cnt[0] = 2.0 if k == 1 else 1.0
                    C["sources"].append({"P": [0.5 * m for m in P] if k == 1 else P, "map": mp, "count": cnt})
            C["T0"], C["T1"] = T.sum(axis=1), np.tensordot(T, xw, axes=(1, 0))
            cells.append(C)
    return cells


# ------------------------------------------------------------------------------------------------ the model
def model_from(out, name):
    """Engine output of one theta -> {"fw": {res: (cells,)}, "e": {res: (cells, sub, 9) normalised sums}}."""
    M = {"fw": {}, "e": {}}
    for res in RES:
        win = _masks(res)[0]
        k = len(META["cells"][res])
        o = out[res][name]
        M["fw"][res] = o["hist"][:k][:, win].sum(axis=1) / o["hist"][:k].sum(axis=1)
        w = o["win"][:k]
        M["e"][res] = w / np.maximum(w[..., :1], 1e-300)
    return M


def sampling_cov(out, res, ic, used):
    """Cov of (E[x], E[x^2], E[q]) of the signal per used sub-cell from the sums with w and w^2: (ns, 3, 3)."""
    ctr = [k for k in out[res]][0]
    w, w2 = out[res][ctr]["win"][ic][used], out["extra"][res]["w2"][ic][used]
    W = w[:, 0]
    e = w / W[:, None]
    f = (1, 2, 5)
    ab = {(1, 1): 2, (1, 2): 3, (2, 2): 4, (5, 5): 6, (1, 5): 7, (2, 5): 8}
    V = np.zeros((used.size, 3, 3))
    for i, a in enumerate(f):
        for j, b in enumerate(f):
            V[:, i, j] = (w2[:, ab[(min(a, b), max(a, b))]] - e[:, a] * w2[:, b] - e[:, b] * w2[:, a] + e[:, a] * e[:, b] * w2[:, 0]) / W ** 2
    return V


def pack(M, cells):
    """The numbers the residuals read: per cell fw and (E[x], E[x^2], E[q]) of its used sub-cells, one flat vector."""
    v, ic = [], {r: 0 for r in RES}
    for C in cells:
        i = ic[C["res"]]
        v.append(np.concatenate([[M["fw"][C["res"]][i]], M["e"][C["res"]][i][C["used"]][:, (1, 2, 5)].ravel()]))
        ic[C["res"]] += 1
    return v


def rows_of(n, e3, bg):
    B = bg[:, 0]
    s = n - B
    m1 = (s * e3[:, 0] + bg[:, 1]) / n
    m2 = (s * e3[:, 1] + bg[:, 2]) / n
    return np.stack([m1, m2 - m1 * m1, (s * e3[:, 2] + bg[:, 5]) / n], axis=1), m1


def freeze(x, cells, M, scov, control_old=False):
    """Everything that is held while the parameters move: control denominators and the window blocks' whiteners."""
    met, ic = [], {r: 0 for r in RES}
    for j, C in enumerate(cells):
        res, i = C["res"], ic[C["res"]]
        ic[res] += 1
        N_m, N_c, k0, k1 = x[SL["Z"] + 4 * j: SL["Z"] + 4 * j + 4]
        kv = np.maximum(k0 + k1 * C["xc"], 0.0)
        mu = np.clip(C["fc"] * N_c + (k0 + k1 * C["xc"]) * C["sc"], 0.0, None)
        sd = C["sd_old"] if control_old else np.sqrt(np.maximum(mu, 1.0) + C["rho"] * kv ** 2 * C["sc"])
        n, ns = C["n"], C["n"].size
        e9 = M["e"][res][i][C["used"]]
        bg = k0 * C["T0"] + k1 * C["T1"]
        r9 = ((n - bg[:, 0])[:, None] * e9 + bg) / n[:, None]
        mu1 = r9[:, 1]
        v = r9[:, 2] - mu1 ** 2
        m3 = r9[:, 3] - 3 * mu1 * r9[:, 2] + 2 * mu1 ** 3
        m4 = r9[:, 4] - 4 * mu1 * r9[:, 3] + 6 * mu1 ** 2 * r9[:, 2] - 3 * mu1 ** 4
        qb = r9[:, 5]
        D = np.zeros((ns, 3, 3))
        D[:, 0, 0], D[:, 1, 1], D[:, 2, 2] = v, m4 - v * v, r9[:, 6] - qb ** 2
        D[:, 0, 1] = D[:, 1, 0] = m3
        D[:, 0, 2] = D[:, 2, 0] = r9[:, 7] - mu1 * qb
        D[:, 1, 2] = D[:, 2, 1] = r9[:, 8] - 2 * mu1 * r9[:, 7] + mu1 ** 2 * qb - v * qb
        D /= n[:, None, None]
        b = bg[:, 0] / n
        Je = np.zeros((ns, 3, 3))
        Je[:, 0, 0] = Je[:, 1, 1] = Je[:, 2, 2] = 1.0 - b
        Je[:, 1, 0] = -2.0 * mu1 * (1.0 - b)
        D += np.einsum("sij,sjk,slk->sil", Je, scov[j], Je)
        G = np.zeros((ns, 3, 4))                                           # d rows / d (B, bg1, bg2, bg5)
        e1, e2, eq = e9[:, 1], e9[:, 2], e9[:, 5]
        G[:, 0, 0], G[:, 0, 1] = -e1 / n, 1.0 / n
        G[:, 1, 0], G[:, 1, 1], G[:, 1, 2] = (-e2 + 2 * mu1 * e1) / n, -2 * mu1 / n, 1.0 / n
        G[:, 2, 0], G[:, 2, 3] = -eq / n, 1.0 / n
        size = 1 + 3 * ns
        Cm = np.zeros((size, size))
        Cm[0, 0] = max(M["fw"][res][i] * N_m + k0 * C["S0"] + k1 * C["S1"], 1.0)
        for s_ in range(ns):
            Cm[1 + 3 * s_: 4 + 3 * s_, 1 + 3 * s_: 4 + 3 * s_] = D[s_]
        for S in C["sources"]:
            cov = k0 * k0 * S["P"][0] + 2 * k0 * k1 * S["P"][1] + k1 * k1 * S["P"][2]
            Jm = np.concatenate([S["count"][None, :], np.einsum("sij,sjk->sik", G, S["map"]).reshape(3 * ns, -1)], axis=0)
            Cm += Jm @ cov @ Jm.T
        if res == "J":
            dg = np.einsum("sij,sj->si", G, bg[:, (0, 1, 2, 5)] / C["g"][:, None])       # (ns, 3): d rows_s / d g_s
            Jg = np.zeros((size, ns))
            for s_ in range(ns):
                Jg[1 + 3 * s_: 4 + 3 * s_, s_] = dg[s_]
            Cm += Jg @ C["cov_g"] @ Jg.T
            for s_ in range(ns):
                Cm[3 + 3 * s_, 3 + 3 * s_] += (bg[s_, 0] / n[s_]) ** 2 * C["var_qb"][s_]
            dl = np.concatenate([[0.0], np.tile(C["wdelta"], ns)])
            Cm += np.outer(dl, dl)
        dinv = 1.0 / np.sqrt(np.diag(Cm))
        met.append({"sd": sd, "dinv": dinv, "L": np.linalg.cholesky(Cm * np.outer(dinv, dinv)), "diag": np.diag(Cm).copy(), "C": Cm})
    return met


def residuals(x, cells, vec, met, parts=False):
    """vec: per cell [fw, e3 of the used sub-cells].  Row order: per resonance: per cell (control, count + sub-cell
    rows whitened together, tail); after the Z cells the twelve prior rows; then the resonance's yield rows."""
    out, raw = [], []
    tail = META["tail_sigma"]
    for res in RES:
        idx = [j for j, C in enumerate(cells) if C["res"] == res]
        Lr = sum(x[SL["Z"] + 4 * j] for j in idx)
        for j in idx:
            C, m = cells[j], met[j]
            N_m, N_c, k0, k1 = x[SL["Z"] + 4 * j: SL["Z"] + 4 * j + 4]
            ctrl = (C["dc"] - (C["fc"] * N_c + (k0 + k1 * C["xc"]) * C["sc"])) / m["sd"]
            bg = k0 * C["T0"] + k1 * C["T1"]
            pred, _ = rows_of(C["n"], vec[j][1:].reshape(-1, 3), bg)
            d = np.concatenate([[C["n_tot"] - (vec[j][0] * N_m + k0 * C["S0"] + k1 * C["S1"])], (C["y"] - pred).ravel()])
            wh = solve_triangular(m["L"], m["dinv"] * d, lower=True)
            tl_ = (N_c - N_m) / max(tail * C["N_m0"], 1.0)
            out += [ctrl, wh, [tl_]]
            if parts:
                raw.append({"ctrl": ctrl, "d": d, "wh": wh, "tail": tl_, "pred": pred})
        if res == "Z":
            out.append((x[:12] - CENTRE) / PRIOR)
        out.append([(x[SL["Z"] + 4 * j] / (Lr * cells[j]["M"]) - 1.0) / META["sig_delta_" + res] for j in idx])
    r = np.concatenate([np.atleast_1d(np.asarray(o, float)) for o in out])
    return (r, raw) if parts else r


def lin(vec0, dvec, dth):
    return [v + dv @ dth for v, dv in zip(vec0, dvec)]


def steps_of(x):
    st = np.zeros(x.size)
    st[:12] = 1e-3 * PRIOR
    for i in range(12, x.size):
        st[i] = 1e-4 * max(abs(x[i]), (1.0, 1.0, 1e-3, 1e-4)[(i - 12) % 4])
    return st


def scaled_cov(A, rcond=1e-12):
    s = np.sqrt(np.maximum(np.diag(A), 1e-300))
    return np.linalg.pinv(A / np.outer(s, s), rcond=rcond) / np.outer(s, s)


def inner(x0, cells, vec0, dvec, th0, met, iters=40, tol=1e-4):
    """Gauss-Newton on the 64 parameters with the model linear in theta around th0 and everything else frozen."""
    x = np.array(x0, float)
    f = lambda z: residuals(z, cells, lin(vec0, dvec, z[:12] - th0), met)
    for _ in range(iters):
        st, r0 = steps_of(x), f(x)
        Jm = np.zeros((r0.size, x.size))
        for k in range(x.size):
            xp, xm = x.copy(), x.copy()
            xp[k] += st[k]
            xm[k] -= st[k]
            Jm[:, k] = (f(xp) - f(xm)) / (2 * st[k])
        d = np.linalg.lstsq(Jm, -r0, rcond=None)[0]
        cov = scaled_cov(Jm.T @ Jm)
        x = x + d
        if np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))) < tol:
            break
    r0 = f(x)
    return x, cov, float(r0 @ r0)


# ------------------------------------------------------------------------------------------------ the engine in the loop
def engine_at(theta, cells, derivs=True):
    import pr_engine as PE
    th = {"c": np.asarray(theta, float)}
    if derivs:
        for k in range(12):
            for s, tag in ((1.0, "p"), (-1.0, "m")):
                t = np.asarray(theta, float).copy()
                t[k] += s * STEP[k]
                th["%s%d" % (tag, k)] = t
    out = PE.run(th, "c")
    M = model_from(out, "c")
    vec0 = pack(M, cells)
    dvec = None
    if derivs:
        vp = [pack(model_from(out, "p%d" % k), cells) for k in range(12)]
        vm = [pack(model_from(out, "m%d" % k), cells) for k in range(12)]
        dvec = [np.stack([(vp[k][j] - vm[k][j]) / (2 * STEP[k]) for k in range(12)], axis=1) for j in range(len(cells))]
    ic, scov = {r: 0 for r in RES}, []
    for C in cells:
        scov.append(sampling_cov(out, C["res"], ic[C["res"]], C["used"]))
        ic[C["res"]] += 1
    return M, vec0, dvec, scov, out


def outer(x0, cells, maxit=8, tol=0.02, tag="fit"):
    # Corrected 2026-12-04 after the first fit on data (log_fit_first_run.txt): the loop accepted a quarter step
    # without the check and ran out without returning.  The rule of the docstring, as it is now coded: a step is
    # accepted only if it lowers the exact objective (same frozen metric); if the full step, its half and its
    # quarter all fail, the point they started from is the result ("stopped at the engine's roughness").
    x, prev, hist, halves, why = np.array(x0, float), None, [], 0, "iteration cap"
    for it in range(4 * maxit):
        M, vec0, dvec, scov, out = engine_at(x[:12], cells)
        if prev is not None:
            c_new = float(np.sum(residuals(x, cells, vec0, prev["met"]) ** 2))
            if c_new > prev["chi2"]:
                tl("%s it %d: exact objective %.2f above %.2f" % (tag, it, c_new, prev["chi2"]))
                hist[-1].setdefault("rejected_steps", []).append(c_new)
                if halves == 2:
                    why = "no step from this point lowers the exact objective (full, half, quarter)"
                    break
                halves += 1
                x = prev["x"] + 0.5 * (x - prev["x"])
                continue
            hist[-1]["exact_after_step_same_metric"] = c_new
        halves = 0
        met = freeze(x, cells, M, scov)
        c0 = float(np.sum(residuals(x, cells, vec0, met) ** 2))
        xn, cov, c_lin = inner(x, cells, vec0, dvec, x[:12].copy(), met)
        sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
        move = float(np.max(np.abs(xn - x)[:12] / sig[:12]))
        hist.append({"it": it, "chi2_exact": c0, "chi2_linear_after": c_lin, "move": move, "theta": x[:12].tolist(), "wall_s": out["wall_s"],
                     "proposed_step_in_sigma": ((xn - x)[:12] / sig[:12]).tolist()})
        tl("%s it %d: chi2 %.2f, linear model after the step %.2f, largest move %.3f sigma (pass %.0f s)" % (tag, it, c0, c_lin, move, out["wall_s"]))
        json.dump(hist, open(os.path.join(HERE, "pr_like_%s_hist.json" % tag), "w", encoding="utf-8"), indent=1)
        prev = {"x": x.copy(), "met": met, "chi2": c0, "cov": cov, "sigma": sig, "vec0": vec0, "dvec": dvec, "M": M, "scov": scov, "out": out,
                "converged": bool(move < tol)}
        if move < tol:
            why = "no theta moves by %g of its error" % tol
            break
        if len(hist) >= maxit:
            break
        x = xn
    return {**prev, "hist": hist, "stopped": why}


def subset_chi2(d, Cm, idx):
    idx = np.asarray(idx, int)
    return float(d[idx] @ np.linalg.solve(Cm[np.ix_(idx, idx)], d[idx])) if idx.size else 0.0


def report(fit, cells):
    """chi2 by row type (marginal: d_S^T C_SS^-1 d_S per cell, summed), pulls per row."""
    r, raw = residuals(fit["x"], cells, fit["vec0"], fit["met"], parts=True)
    blocks, rows = {}, []
    add = lambda k, v, n: blocks.__setitem__(k, [blocks.get(k, [0.0, 0])[0] + v, blocks.get(k, [0.0, 0])[1] + n])
    for C, m, p in zip(cells, fit["met"], raw):
        res, ns = C["res"], C["n"].size
        add(res + " control", float(p["ctrl"] @ p["ctrl"]), p["ctrl"].size)
        add(res + " count+tail", float(p["d"][0] ** 2 / m["C"][0, 0] + p["tail"] ** 2), 2)
        add(res + " window block", float(p["wh"] @ p["wh"]), p["wh"].size)
        for q, nm in enumerate(("mean", "variance", "charge")):
            for grp, sel in (("class 0", C["cls"] == 0), ("classes 1, 2", (C["cls"] == 1) | (C["cls"] == 2)), ("class 3", C["cls"] == 3)):
                idx = 1 + 3 * np.flatnonzero(sel) + q
                if idx.size:
                    add("%s %s, %s" % (res, nm, grp) if res == "Z" else "J %s" % nm, subset_chi2(p["d"], m["C"], idx), idx.size)
        pull = p["d"][1:].reshape(ns, 3) / np.sqrt(m["diag"][1:].reshape(ns, 3))
        for s_ in range(ns):
            rows.append([0 if res == "Z" else 1, C["cell"], int(C["phi"][s_]), int(C["cls"][s_]), C["n"][s_]] + C["y"][s_].tolist() + p["pred"][s_].tolist() + pull[s_].tolist())
    return {"chi2": float(r @ r), "nrow": int(r.size), "blocks": blocks, "rows": np.array(rows)}


# ------------------------------------------------------------------------------------------------ entry points
def ka():
    cells = build()
    x = np.array(INP["x"], float)
    out = {"label": "probe; known answers of pr_like"}
    # KL1: the unchanged rows against the old library
    ro = INP["r_old"]
    g = lambda k: ro[INP["rows__" + k.replace(" ", "_")]]
    worst = {"control": 0.0, "tail": 0.0, "count": 0.0, "prior": 0.0, "yield": 0.0}
    for res in RES:
        idx = [j for j, C in enumerate(cells) if C["res"] == res]
        oc, ot, on, oy = g(res + " control"), g(res + " tail"), g(res + " count"), g(res + " yield")
        Lr = sum(x[SL["Z"] + 4 * j] for j in idx)
        o = 0
        for i, j in enumerate(idx):
            C = cells[j]
            N_m, N_c, k0, k1 = x[SL["Z"] + 4 * j: SL["Z"] + 4 * j + 4]
            ctrl = (C["dc"] - (C["fc"] * N_c + (k0 + k1 * C["xc"]) * C["sc"])) / C["sd_old"]
            worst["control"] = max(worst["control"], float(np.abs(ctrl - oc[o:o + ctrl.size]).max()))
            o += ctrl.size
            worst["tail"] = max(worst["tail"], abs((N_c - N_m) / max(META["tail_sigma"] * C["N_m0"], 1.0) - ot[i]))
            pn = C["old"][4] * N_m + k0 * C["S0"] + k1 * C["S1"]
            var = pn + float(np.sum((k0 + k1 * C["xw"]) ** 2 * C["sw"]))
            worst["count"] = max(worst["count"], abs((C["n_tot"] - pn) / np.sqrt(var) - on[i]))
            worst["yield"] = max(worst["yield"], abs((N_m / (Lr * C["M"]) - 1.0) / META["sig_delta_" + res] - oy[i]))
    worst["prior"] = float(np.abs(x[:12] / PRIOR - g("prior")).max())
    out["KL1"] = {"largest_difference": worst, "pass": bool(max(worst.values()) < 1e-9)}
    # KL2
    sym = max(C["sym_check"] for C in cells if C["res"] == "Z")
    swc = max(C["sw_check"] / max(C["sw"].max(), 1.0) for C in cells)
    out["KL2"] = {"class_1_against_class_2": sym, "window_same_sign_counts_against_the_layer": swc, "pass": bool(sym < 1e-12 and swc < 1e-9)}
    # KL3: one sub-cell per cell against bg_like.predict
    sys.path.insert(0, os.path.join(PROBES, "2026-11-29_background_layer"))
    import bg_like as L
    arr = np.load(os.path.join(META["configuration"]["layer"], "bg_fitlayer_arrays.npz"))
    k3 = {"mean_GeV": 0.0, "variance_relative": 0.0}
    for j, C in enumerate(cells):
        N_m, N_c, k0, k1 = x[SL["Z"] + 4 * j: SL["Z"] + 4 * j + 4]
        rec = {k: arr["%s_%d_%s" % (C["res"], C["cell"], k)] for k in ("xw", "sw", "mu_b", "v_b", "q_b")}
        fw, mm, vm = C["old"][4], C["old"][5], C["old"][6]
        m0 = META["m_res_" + C["res"]]
        po = L.predict(rec, fw * N_m, mm, vm, 0.0, k0, k1, m_res=m0)
        bg = (k0 * C["T0"] + k1 * C["T1"]).sum(axis=0, keepdims=True)
        nn = np.array([fw * N_m + bg[0, 0]])
        e3 = np.array([[mm - m0, vm + (mm - m0) ** 2, 0.0]])
        pr, _ = rows_of(nn, e3, bg)
        k3["mean_GeV"] = max(k3["mean_GeV"], abs(pr[0, 0] + m0 - po["mean"]))
        k3["variance_relative"] = max(k3["variance_relative"], abs(pr[0, 1] / po["var"] - 1.0))
    out["KL3"] = {**k3, "pass": bool(k3["mean_GeV"] < 1e-9 and k3["variance_relative"] < 1e-3)}
    out["sub_cells"] = {r: int(sum(C["n"].size for C in cells if C["res"] == r)) for r in RES}
    json.dump(out, open(os.path.join(HERE, "pr_like_ka.json"), "w", encoding="utf-8"), indent=1)
    for k in ("KL1", "KL2", "KL3"):
        tl("%s %s" % (k, json.dumps(out[k])))
    tl("sub-cells %s" % out["sub_cells"])


def recover(stationary=False):
    cells = build()
    x0 = np.array(INP["x"], float)
    xt = x0.copy()
    xt[[2, 3, 8, 9]] = [3e-4, -5e-4, 2e-3, -1e-3]
    if stationary:
        for res in RES:
            idx = [j for j, C in enumerate(cells) if C["res"] == res]
            Lr = sum(xt[SL["Z"] + 4 * j] for j in idx)
            for j in idx:
                xt[SL["Z"] + 4 * j] = xt[SL["Z"] + 4 * j + 1] = Lr * cells[j]["M"]
        CENTRE[:] = xt[:12]
    M, vec, _, _, _ = engine_at(xt[:12], cells, derivs=False)
    for j, C in enumerate(cells):                                       # every row := the model's own prediction at theta*
        N_m, N_c, k0, k1 = xt[SL["Z"] + 4 * j: SL["Z"] + 4 * j + 4]
        C["dc"] = C["fc"] * N_c + (k0 + k1 * C["xc"]) * C["sc"]
        C["n_tot"] = vec[j][0] * N_m + k0 * C["S0"] + k1 * C["S1"]
        C["y"] = rows_of(C["n"], vec[j][1:].reshape(-1, 3), k0 * C["T0"] + k1 * C["T1"])[0]
    fit = outer(x0, cells, maxit=6, tag="recover")
    dev = (fit["x"][:12] - xt[:12]) / fit["sigma"][:12]
    judged = (fit["sigma"][:12] < 0.9 * PRIOR) | stationary
    name, key = ("pr_like_recover2.json", "KL5b") if stationary else ("pr_like_recover.json", "KL5")
    res = {"label": "probe; KL5 recovery with the engine in the loop", "theta_true": xt[:12].tolist(), "theta_fit": fit["x"][:12].tolist(),
           "sigma": fit["sigma"][:12].tolist(), "deviation_in_sigma": dev.tolist(), "judged": judged.tolist(), "chi2": fit["chi2"], "hist": fit["hist"],
           "converged": fit["converged"], key: {"largest_judged_deviation": float(np.abs(dev[judged]).max()),
                 "pass": bool(np.abs(dev[judged]).max() < 0.05 and (fit["chi2"] < 0.05 or not stationary))}}
    json.dump(res, open(os.path.join(HERE, name), "w", encoding="utf-8"), indent=1)
    tl("%s %s   chi2 %.4f   deviations %s" % (key, json.dumps(res[key]), fit["chi2"], " ".join("%+.3f" % v for v in dev)))


def variants(fit, cells):
    """The background's distribution over sub-cells taken another way: one linearised re-solve at the solution,
    the main fit's frozen errors kept.  Movement in the main fit's errors."""
    out = {}
    for name, (mj, mz) in {"J flat": ("flat", "class"), "Z cell": ("side", "cell"), "Z direct": ("side", "direct")}.items():
        alt = build(mj, mz)
        xv, _, c = inner(fit["x"], alt, fit["vec0"], fit["dvec"], fit["x"][:12].copy(), fit["met"])
        out[name] = {"move_in_sigma": ((xv[:12] - fit["x"][:12]) / fit["sigma"][:12]).tolist(), "chi2_linear": c}
    return out


def main_fit():
    cells = build()
    x0 = np.array(INP["x"], float)
    fit = outer(x0, cells, maxit=8)
    rep = report(fit, cells)
    th, sg = fit["x"][:12], fit["sigma"][:12]
    ref, sref = np.array(INP["x"][:12], float), np.array(INP["sigma_old"][:12], float)
    var = variants(fit, cells)
    cov12 = fit["cov"][:12, :12]
    P = {"PF1": bool(abs(th[2]) < 4e-4 and 1.0e-3 < th[3] < 1.6e-3), "PF2": bool(2.4e-3 < th[8] < 3.6e-3 and -1.4e-3 < th[9] < -0.3e-3),
         "PF3": bool(sg[2] < 1e-4 and sg[3] < 1e-4 and sg[8] < 1.6e-4 and sg[9] < 1.6e-4),
         "PF4a": bool(rep["blocks"]["Z mean, classes 1, 2"][0] > 1000), "PF4b": bool(rep["blocks"]["Z mean, class 0"][0] < 120),
         "PF5": bool(250 < rep["blocks"]["J mean"][0] + rep["blocks"]["J charge"][0] < 450),
         "PF6": bool(all(1.0 < sum(v[0] for k, v in rep["blocks"].items() if k.startswith(r + " variance")) / sum(v[1] for k, v in rep["blocks"].items() if k.startswith(r + " variance")) < 2.5 for r in RES)),
         "PF7": bool(all(abs(th[k] - ref[k]) < 2 * sref[k] for k in (0, 1, 6, 7))), "PF8": bool(sg[10] < 3.3e-4),
         "PF9": bool(fit["converged"])}
    res = {"label": "probe; the twelve-parameter joint fit with the phi rows of the frozen text; sandbox numbers", "names": NAMES, "theta": th.tolist(),
           "sigma": sg.tolist(), "sigma_over_prior": (sg / PRIOR).tolist(), "cov": cov12.tolist(), "par": fit["x"].tolist(), "chi2": rep["chi2"],
           "nrow": rep["nrow"], "ndf": rep["nrow"] - fit["x"].size, "blocks": rep["blocks"], "hist": fit["hist"], "converged": fit["converged"], "stopped": fit["stopped"],
           "reference_B_prime_self_consistent": {"theta": ref.tolist(), "sigma": sref.tolist(), "move_in_reference_sigma": ((th - ref) / sref).tolist()},
           "variants": var, "predictions": P, "row_columns": ["resonance (0 Z, 1 J/psi)", "cell", "phi bin", "class", "n", "data mean (x)", "data variance",
                                                             "data Q", "model mean", "model variance", "model Q", "pull mean", "pull variance", "pull Q"]}
    json.dump(res, open(os.path.join(HERE, "pr_like_fit.json"), "w", encoding="utf-8"), indent=1)
    np.savez(os.path.join(HERE, "pr_like_fit.npz"), rows=rep["rows"], x=fit["x"], cov=fit["cov"], z_sub=fit["out"]["extra"]["Z"]["subhist"],
             j_sub=fit["out"]["extra"]["J"]["subhist"], z_win=fit["out"]["Z"]["c"]["win"], j_win=fit["out"]["J"]["c"]["win"])
    tl("chi2 %.1f / %d rows - 64;  stopped: %s" % (rep["chi2"], rep["nrow"], fit["stopped"]))
    for k in range(12):
        tl("  %-9s %+.5e +- %.2e  (%.3f prior)  B'sc %+.5e  move %+.2f" % (NAMES[k], th[k], sg[k], sg[k] / PRIOR[k], ref[k], (th[k] - ref[k]) / sref[k]))
    tl("blocks " + "; ".join("%s %.1f/%d" % (k, v[0], v[1]) for k, v in rep["blocks"].items()))
    tl("variants " + json.dumps({k: [round(u, 2) for u in v["move_in_sigma"]] for k, v in var.items()}))
    tl("predictions " + json.dumps(P))


if __name__ == "__main__":
    {"ka": ka, "recover": recover, "recover2": lambda: recover(True), "fit": main_fit}[os.environ.get("PR_WHAT", "ka")]()
