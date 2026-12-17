# -*- coding: utf-8 -*-
"""The spectrum fit of probes/2026-11-27_jpsi_spectrum_from_data/spectrum_fit3.py ("3b": pairs above the steps,
efficiency e1(softer) x e2(harder) free below an anchor, a smooth curve per |y| bin) with the |y| bins as an
argument instead of three fixed ones.  The index below 22 GeV stays at its value at 22 GeV (delta = 0).
Functions take Y, the array of |y| edges.  Nothing else is changed; with Y = [0, 0.6, 1.2, 2.4] it must give
the numbers of spectrum_fit3.fit(..., delta=0.0) (checked in jpsi_weights_v3.py).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-11-27_jpsi_spectrum_from_data"))
import spectrum_fit3 as H  # noqa: E402

E_LO, E_HI, NLO, NHI, PT_EDGES, K, NPRE, PRE_EDGES, XL = H.E_LO, H.E_HI, H.NLO, H.NHI, H.PT_EDGES, H.K, H.NPRE, H.PRE_EDGES, H.XL


def ybin(absy, Y):
    return np.clip(np.searchsorted(Y, absy, side="right") - 1, 0, len(Y) - 2)


def aggregate(M, b, Y, window=(2.95, 3.25)):
    ny = len(Y) - 1
    win = (M["mass"] >= window[0]) & (M["mass"] < window[1])
    m = {k: x[win] for k, x in M.items() if k in ("mu_lo", "mu_hi", "pt", "pt_pre", "absy_pre")}
    bb = b[win]
    ilo, ihi, ipt = H.bins(m)
    ipre = np.clip(np.searchsorted(PRE_EDGES, m["pt_pre"], side="right") - 1, 0, NPRE - 1)
    iy = ybin(m["absy_pre"], Y)
    key = (((ipre * ny + iy) * NLO + ilo) * NHI + ihi) * (K + 1) + ipt
    uniq, inv = np.unique(key, return_inverse=True)
    B = np.bincount(inv, weights=bb, minlength=uniq.size)
    B2 = np.bincount(inv, weights=bb * bb, minlength=uniq.size)
    x = np.bincount(inv, weights=bb * np.log(m["pt_pre"] / 30.0), minlength=uniq.size) / B
    r = uniq
    ipt_c = r % (K + 1)
    r = r // (K + 1)
    ihi_c = r % NHI
    r = r // NHI
    ilo_c = r % NLO
    r = r // NLO
    return {"B": B, "rel2": B2 / B ** 2, "x": x, "iy": r % ny, "ilo": ilo_c, "ihi": ihi_c, "ipt": ipt_c}


def data_hists(D, keep, Y):
    ny = len(Y) - 1
    d = {k: x[keep] for k, x in D.items() if k in ("mu_lo", "mu_hi", "pt", "absy", "w")}
    ilo, ihi, ipt = H.bins(d)
    iy, w = ybin(d["absy"], Y), d["w"]
    ok = ipt < K
    i3 = (iy * NLO + ilo) * NHI + ihi
    return {"lo": np.bincount(ilo, weights=w, minlength=NLO), "hi": np.bincount(ihi, weights=w, minlength=NHI),
            "pt": np.bincount((iy * K + ipt)[ok], weights=w[ok], minlength=ny * K).reshape(ny, K),
            "vpt": np.bincount((iy * K + ipt)[ok], weights=w[ok] ** 2, minlength=ny * K).reshape(ny, K),
            "d3": np.bincount(i3, weights=w, minlength=ny * NLO * NHI), "v3": np.bincount(i3, weights=w * w, minlength=ny * NLO * NHI)}


def fit(agg, dh, L1, H1, Y, n_iter=3000, tol=1e-6):
    ny = len(Y) - 1
    free1 = (E_LO[1:] <= L1 + 1e-9) & (dh["lo"] > 0)
    free2 = (E_HI[1:] <= H1 + 1e-9) & (dh["hi"] > 0)
    e1, e2, par = np.ones(NLO), np.ones(NHI), np.tile([0.0, 5.0, 1.0], (ny, 1))
    xk = np.log(np.sqrt(PT_EDGES[1:] * PT_EDGES[:-1]) / 30.0)
    xm, mn = np.maximum(xk, XL), np.minimum(xk - XL, 0.0)
    A = np.zeros((ny * K, 3 * ny))
    for j in range(ny):
        A[j * K:(j + 1) * K, 3 * j:3 * j + 3] = np.stack([np.ones(K), -xk, -(0.5 * xm * xm + XL * mn)], axis=1)
    valid = (dh["pt"] > 300.0).ravel()
    if np.any(valid.reshape(ny, K).sum(axis=1) < 5):
        raise RuntimeError("a |y| bin has fewer than five pair-pT bins with 300 signal pairs")
    A = A[valid]
    wk = dh["pt"].ravel()[valid] ** 2 / dh["vpt"].ravel()[valid]
    okc = agg["ipt"] < K
    ic = (agg["iy"] * K + agg["ipt"])[okc]
    weights = lambda: agg["B"] * np.exp(H.lns(par, 0.0, agg["x"], agg["iy"])) * e1[agg["ilo"]] * e2[agg["ihi"]]
    change, it = np.inf, 0
    for it in range(1, n_iter + 1):
        u1 = np.ones(NLO)
        u1[free1] = dh["lo"][free1] / np.bincount(agg["ilo"], weights=weights(), minlength=NLO)[free1]
        e1 *= u1
        u2 = np.ones(NHI)
        u2[free2] = dh["hi"][free2] / np.bincount(agg["ihi"], weights=weights(), minlength=NHI)[free2]
        e2 *= u2
        mpt = np.bincount(ic, weights=weights()[okc], minlength=ny * K)
        r = np.log(dh["pt"].ravel()[valid] / mpt[valid])
        step = np.linalg.solve(A.T @ (A * wk[:, None]), A.T @ (wk * r))
        par += 0.7 * step.reshape(ny, 3)
        change = max(np.abs(np.log(u1)).max(), np.abs(np.log(u2)).max(), np.abs(step).max())
        if change < tol:
            break
    W = weights()
    i3 = (agg["iy"] * NLO + agg["ilo"]) * NHI + agg["ihi"]
    m3 = np.bincount(i3, weights=W, minlength=ny * NLO * NHI)
    mv3 = np.bincount(i3, weights=W * W * agg["rel2"], minlength=ny * NLO * NHI)
    sel = dh["d3"] >= 100.0
    chi2 = float(np.sum((dh["d3"][sel] - m3[sel]) ** 2 / (dh["v3"][sel] + mv3[sel])))
    return {"e1": e1, "e2": e2, "par": par, "delta": 0.0, "chi2": chi2, "bins": int(sel.sum()), "parameters": int(free1.sum() + free2.sum() + 3 * ny),
            "iterations": it, "last_change": float(change), "free1": free1, "free2": free2, "Y": np.asarray(Y, dtype=np.float64)}


def row_weights(M, b, r):
    return b * np.exp(H.lns(r["par"], 0.0, np.log(M["pt_pre"] / 30.0), ybin(M["absy_pre"], r["Y"])))
