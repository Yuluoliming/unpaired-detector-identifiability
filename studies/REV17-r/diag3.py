# -*- coding: utf-8 -*-
"""Diagnostic for known-answer test 3 (not part of the deliverable)."""
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import common as C

rng = np.random.default_rng(7)
n3 = 400000
pt3 = np.exp(rng.uniform(np.log(1.0), np.log(120.0), n3))
ay3 = rng.uniform(0.0, 2.4, n3)
sy3 = np.where(rng.uniform(0.0, 1.0, n3) < 0.5, -1.0, 1.0)
lo3 = rng.uniform(4.0, 45.0, n3)
hi3 = lo3 * (1.0 + rng.uniform(0.05, 1.5, n3))


def factor_t(pt):
    return 1.0 + 0.80 * np.exp(-((np.log1p(pt) - np.log1p(9.0)) / 0.9) ** 2)


def factor_u(u):
    return np.where(u < 30.0, 1.0 + 0.50 * np.exp(-((u - 6.0) / 2.0) ** 2), 1.0)


tb = C.tbin_of(pt3, np.abs(sy3 * ay3))
ub = C.ubin_of(lo3, hi3)
ft = factor_t(pt3)
fu = factor_u(lo3)
wt = ft * fu
tgt_t = np.bincount(tb, weights=wt, minlength=102).reshape(17, 6)
var_t = np.bincount(tb, weights=wt * wt, minlength=102).reshape(17, 6)
tgt_u = np.bincount(ub, weights=wt, minlength=150).reshape(15, 10)
var_u = np.bincount(ub, weights=wt * wt, minlength=150).reshape(15, 10)
gx3 = np.log1p(pt3)
gy3 = np.abs(sy3 * ay3)
gu3 = ub

xc = np.full((17, 6), np.nan)
yc = np.full(6, np.nan)
for i in range(17):
    for j in range(6):
        m = tb == (i * 6 + j)
        xc[i, j] = gx3[m].mean() if m.any() else np.log1p(np.sqrt(
            max(C.T_PT_EDGES[i], 0.5) * min(C.T_PT_EDGES[i + 1], 300.0)))
for j in range(6):
    m = np.clip(np.searchsorted(C.T_Y_EDGES, gy3, side="right") - 1, 0, 5) == j
    yc[j] = gy3[m].mean() if m.any() else 0.5 * (C.T_Y_EDGES[j] + C.T_Y_EDGES[j + 1])
j0 = np.clip(np.searchsorted(yc, gy3, side="right") - 1, 0, 4)
fr = np.clip((gy3 - yc[j0]) / (yc[j0 + 1] - yc[j0]), 0.0, 1.0)


def trow(t):
    out = np.empty_like(gx3)
    for j in range(5):
        m = j0 == j
        if not m.any():
            continue
        ia = np.interp(gx3[m], xc[:, j], t[:, j])
        ib = np.interp(gx3[m], xc[:, j + 1], t[:, j + 1])
        out[m] = ia * (1.0 - fr[m]) + ib * fr[m]
    return out


t = np.ones((17, 6))
U = np.ones((15, 10))
for rnd in range(60):
    w = trow(t) * U.reshape(-1)[gu3]
    hm = np.bincount(tb, weights=w, minlength=102).reshape(17, 6)
    sel = (tgt_t > 50.0) & (hm > 0.0)
    t[sel] *= tgt_t[sel] / hm[sel]
    w = trow(t) * U.reshape(-1)[gu3]
    hu = np.bincount(ub, weights=w, minlength=150).reshape(15, 10)
    upd = np.zeros((15, 10), bool)
    upd[C.U_FREE, :] = True
    upd &= hu > 0
    U[upd] *= tgt_u[upd] / hu[upd]
    if rnd in (0, 1, 2, 4, 9, 19, 39, 59):
        hm = np.bincount(tb, weights=trow(t) * U.reshape(-1)[gu3], minlength=102).reshape(17, 6)
        hu = np.bincount(ub, weights=trow(t) * U.reshape(-1)[gu3], minlength=150).reshape(15, 10)
        rt = []
        for i in range(17):
            for j in range(6):
                m = tb == (i * 6 + j)
                if m.sum() > 50:
                    rt.append(t[i, j] / ft[m].mean())
        ru = []
        for i in range(11):
            for j in range(10):
                m = ub == (i * 10 + j)
                if m.sum() > 50:
                    ru.append(U[i, j] / fu[m].mean())
        print("round %2d: T/factor %.4f +- %.4f | U/factor %.4f +- %.4f | "
              "hm/tgt %.4f | hu/tgt(free) %.4f"
              % (rnd + 1, np.mean(rt), np.std(rt), np.mean(ru), np.std(ru),
                 np.median(hm[tgt_t > 50] / tgt_t[tgt_t > 50]),
                 np.median(hu[C.U_FREE][tgt_u[C.U_FREE] > 50]
                           / tgt_u[C.U_FREE][tgt_u[C.U_FREE] > 50])))
