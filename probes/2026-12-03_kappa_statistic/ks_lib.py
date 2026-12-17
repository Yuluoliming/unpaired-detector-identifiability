# -*- coding: utf-8 -*-
"""Library of the kappa-statistic sandbox (probe level; numbers not to be quoted).

Question.  kappa is fitted to the variance of the mass inside the fixed window 2.95-3.25 GeV.  The model has less
tail than the data, and one number (the variance) cannot tell a wider core from more tail
(probes/2026-12-03_jpsi_window_background).  Which statistic reads the width of the core?

Three statistics are compared on the same inputs, per J/psi cell:
  window(W)     mean and variance of the background-subtracted mass inside [3.10 - W, 3.10 + W).  "frozen" is
                W = 0.150 (the frozen window); "n<x>" is W = x times sigma68 of the cell, rounded to 1 MeV, where
                sigma68 is half the central 68.27 percent interval of the MODEL's mass at kappa = 0 (a fixed number
                per cell, no data in it).  The model's mean and variance in the same window are matched by
                (kappa, shift).
  shape, b = 1  the 30 bins of 10 MeV of the frozen window, signal template (kappa, shift) with a free amplitude,
                background fixed to the control bands' line
  shape, b free the same with the background's scale free

Inputs (all already on disk, nothing recomputed here):
  model   1 MeV mass histograms of every cell at kappa_g0 = kappa_g1 = 0, 0.03, ..., 0.21 (the "nodes"), the other
          parameters at theta_ref with c = s = 0   (../2026-12-03_phi_binning/phi_model_J.npz, ids K0..K7)
  data    1 MeV histograms of the opposite-sign and same-sign pairs  (../2026-12-03_phi_binning/phi_data.npz)
  background  (k0 + k1 x) x same-sign, k from the control bands only
          (../2026-12-03_jpsi_window_background/ctrl_only.json, "linear"), x = (m - 3.0969) / 0.475
A histogram is treated as uniform inside each 1 MeV bin, the same way for data and model.

Between nodes: the window's variance is a cubic through the four nodes around the solution; the shape templates are
interpolated quadratically (three nearest nodes) onto kappa steps of 0.002.  (Run 1 used a monotone interpolant for
the chi2 profile; a monotone interpolant has no minimum between nodes, so the fitted kappa stuck to the nodes.
ks_lib_run1_pchip.py.txt keeps that version.)
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
PHI = os.path.join(PROBES, "2026-12-03_phi_binning")
CTRL = os.path.join(PROBES, "2026-12-03_jpsi_window_background", "ctrl_only.json")
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
ALL_J = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
MRES, HALF, CENTRE = 3.0969, 0.475, 3.10
FROZEN_W = 0.150
NSIG = (4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0)
WNAMES = ["frozen"] + ["n%.2f" % n for n in NSIG]
DGRID = np.round(np.arange(-0.012, 0.012 + 1e-9, 0.00025), 5)
SHAPE_EDGES = np.round(np.arange(2.95, 3.25 + 1e-9, 0.01), 2)
KSTEP = 0.002


class Cum:
    """Cumulative count, sum of m and sum of m^2 of a histogram with uniform density inside each bin."""

    def __init__(self, edges, h):
        self.e, self.h = np.asarray(edges, float), np.asarray(h, float)
        w, lo = np.diff(self.e), self.e[:-1]
        self.w, self.d = w, self.h / w
        self.c0 = np.concatenate([[0.0], np.cumsum(self.h)])
        self.c1 = np.concatenate([[0.0], np.cumsum(self.h * (lo + 0.5 * w))])
        self.c2 = np.concatenate([[0.0], np.cumsum(self.h * (lo * lo + lo * w + w * w / 3.0))])

    def at(self, x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(self.e, x, side="right") - 1, 0, self.h.size - 1)
        t = np.clip(x - self.e[i], 0.0, self.w[i])
        d, lo = self.d[i], self.e[i]
        return (self.c0[i] + d * t, self.c1[i] + d * (lo * t + 0.5 * t * t),
                self.c2[i] + d * (lo * lo * t + lo * t * t + t ** 3 / 3.0))

    def moments(self, a, b):
        n0, s0, q0 = self.at(a)
        n1, s1, q1 = self.at(b)
        n = n1 - n0
        mean = (s1 - s0) / n
        return n, mean, (q1 - q0) / n - mean * mean

    def counts(self, edges):
        return np.diff(self.at(edges)[0], axis=-1)

    def quantile(self, p):
        return float(np.interp(p * self.c0[-1], self.c0, self.e))


def load():
    """Everything the sandbox needs, per cell."""
    z = np.load(os.path.join(PHI, "phi_model_J.npz"))
    d = np.load(os.path.join(PHI, "phi_data.npz"))
    ctrl = json.load(open(CTRL, encoding="utf-8"))
    edges = np.asarray(z["hist_edges"], float)
    assert np.array_equal(edges, d["hist_edges"])
    hid = [str(t) for t in z["hist_ids"]]
    kgrid = np.asarray(z["kgrid"], float)
    dcells = [int(c) for c in d["cells_J"]]
    centres = 0.5 * (edges[1:] + edges[:-1])
    out = {"edges": edges, "centres": centres, "kgrid": kgrid, "cells": {}}
    for c in CELLS:
        row = ALL_J.index(c)
        hist = np.stack([z["hist"][hid.index("K%d" % i), row, :, 0] for i in range(kgrid.size)])
        p = ctrl[str(c)]["linear"]
        kline = p["p"][1] + p["p"][2] * (centres - MRES) / HALF
        out["cells"][c] = {"model": hist, "os": d["hist_os_J"][dcells.index(c)].astype(float),
                           "ss": d["hist_ss_J"][dcells.index(c)].astype(float), "k": kline,
                           "B_ctrl": float(p["B"]), "B_rel_err": float(p["B_err"] / p["B"])}
    return out


def window_list(sigma68):
    """{name: half width in GeV or None}: the frozen window, then multiples of sigma68 that fit inside it."""
    out = {"frozen": FROZEN_W}
    for n in NSIG:
        W = round(n * sigma68, 3)
        out["n%.2f" % n] = W if 0.010 <= W < FROZEN_W else None
    return out


def lagrange3(nodes, x):
    """Weights (len(x), len(nodes)) of the quadratic through the three nodes nearest to each x."""
    nodes, x = np.asarray(nodes, float), np.asarray(x, float)
    i = np.clip(np.argmin(np.abs(x[:, None] - nodes[None, :]), axis=1), 1, nodes.size - 2)
    a, b, c = nodes[i - 1], nodes[i], nodes[i + 1]
    W = np.zeros((x.size, nodes.size))
    r = np.arange(x.size)
    W[r, i - 1] = (x - b) * (x - c) / ((a - b) * (a - c))
    W[r, i] = (x - a) * (x - c) / ((b - a) * (b - c))
    W[r, i + 1] = (x - a) * (x - b) / ((c - a) * (c - b))
    return W


def model_grids(inp, c, nodes=None):
    """The model's window moments on (node, shift) and the shape templates on (fine kappa, shift).
    nodes: indices of the kappa nodes the solver may use (default all eight)."""
    cell = inp["cells"][c]
    nodes = list(range(inp["kgrid"].size)) if nodes is None else list(nodes)
    kn = inp["kgrid"][nodes]
    cums_all = [Cum(inp["edges"], h) for h in cell["model"]]
    cums = [cums_all[i] for i in nodes]
    s68 = 0.5 * (cums_all[0].quantile(0.84135) - cums_all[0].quantile(0.15865))
    wl = window_list(s68)
    grids = {}
    for name, W in wl.items():
        if W is None:
            continue
        mean, var = np.empty((len(cums), DGRID.size)), np.empty((len(cums), DGRID.size))
        for i, cu in enumerate(cums):
            _, m_, v_ = cu.moments(CENTRE - W - DGRID, CENTRE + W - DGRID)
            mean[i], var[i] = m_ + DGRID, v_
        grids[name] = (W, mean, var)
    tn = np.empty((len(cums), DGRID.size, SHAPE_EDGES.size - 1))
    for i, cu in enumerate(cums):
        t = cu.counts(SHAPE_EDGES[None, :] - DGRID[:, None])
        tn[i] = t / t.sum(axis=1, keepdims=True)
    kf = np.round(np.arange(kn[0], kn[-1] + 1e-9, KSTEP), 4)
    tf = np.tensordot(lagrange3(kn, kf), tn, axes=1)
    return {"windows": grids, "kn": kn, "kfine": kf, "shape": tf, "cums": cums_all, "sigma68": s68, "wlist": wl}


def window_stats(inp, os_h, ss_h, k, W, b_rel_err=0.0):
    """Background-subtracted mean and variance in [CENTRE - W, CENTRE + W) and their errors."""
    m = inp["centres"]
    sel = (m > CENTRE - W) & (m < CENTRE + W)
    mm, w2 = m[sel], (inp["edges"][1] - inp["edges"][0]) ** 2 / 12.0
    bkg = k[sel] * ss_h[sel]
    S = os_h[sel] - bkg
    V = os_h[sel] + k[sel] ** 2 * ss_h[sel]
    n = S.sum()
    mean = float((S * mm).sum() / n)
    dev2 = (mm - mean) ** 2
    var = float((S * (dev2 + w2)).sum() / n)
    e_mean = float(np.sqrt((V * dev2).sum()) / n)
    g = (dev2 + w2 - var) / n
    e_stat = float(np.sqrt((V * g * g).sum()))
    e_bkg = float(abs(b_rel_err * (bkg * g).sum()))
    return {"n": float(n), "mean": mean, "var": var, "e_mean": e_mean, "e_var": float(np.hypot(e_stat, e_bkg)),
            "e_var_stat": e_stat, "e_var_bkg": e_bkg, "bkg_share": float(bkg.sum() / os_h[sel].sum())}


def kappa_from_window(st, grid, kn):
    """(kappa, shift) at which the model's window mean and variance equal the data's; error from the variance."""
    _, mean_m, var_m = grid
    nan = {"kappa": float("nan"), "sigma": float("nan"), "shift": float("nan"), "edge": True}
    shift = np.array([np.interp(st["mean"], mean_m[i], DGRID) for i in range(kn.size)])
    var_i = np.array([np.interp(shift[i], DGRID, var_m[i]) for i in range(kn.size)])
    if not np.all(np.diff(var_i) > 0):
        return nan
    kap = float(np.interp(st["var"], var_i, kn))
    j = int(np.clip(np.searchsorted(kn, kap) - 2, 0, kn.size - 4)) if kn.size > 4 else 0
    s = slice(j, j + min(4, kn.size))
    pv = np.polyfit(kn[s], var_i[s], min(3, kn[s].size - 1))
    kf = np.linspace(kn[0] - 0.03, kn[-1] + 0.03, 3001)
    vf = np.polyval(pv, kf)
    if not np.all(np.diff(vf) > 0):
        return nan
    kap = float(np.interp(st["var"], vf, kf))
    slope = float(np.polyval(np.polyder(pv), kap))
    return {"kappa": kap, "sigma": float(st["e_var"] / slope), "shift": float(np.interp(kap, kn, shift)),
            "edge": bool(st["var"] < var_i[0] or st["var"] > var_i[-1])}


def shape_fit(inp, os_h, ss_h, k, G, b_free):
    """chi2 of the 30 bins of the frozen window over (fine kappa, shift); -> kappa, its error, chi2, b."""
    c = inp["centres"]
    ib = np.searchsorted(SHAPE_EDGES, c, side="right") - 1
    ok = (c > SHAPE_EDGES[0]) & (c < SHAPE_EDGES[-1])
    nb = SHAPE_EDGES.size - 1
    y = np.bincount(ib[ok], weights=os_h[ok], minlength=nb)
    B = np.bincount(ib[ok], weights=(k * ss_h)[ok], minlength=nb)
    V = y + np.bincount(ib[ok], weights=(k * k * ss_h)[ok], minlength=nb)
    w = 1.0 / np.maximum(V, 1.0)
    t, kf = G["shape"], G["kfine"]
    if b_free:
        a11, a12, a22 = (w * t * t).sum(-1), (w * t * B).sum(-1), float((w * B * B).sum())
        y1, y2 = (w * t * y).sum(-1), float((w * B * y).sum())
        det = a11 * a22 - a12 * a12
        ns, bb = (a22 * y1 - a12 * y2) / det, (a11 * y2 - a12 * y1) / det
        chi = float((w * y * y).sum()) - (y1 * ns + y2 * bb)
    else:
        yy = y - B
        a11, y1 = (w * t * t).sum(-1), (w * t * yy).sum(-1)
        ns, bb = y1 / a11, np.ones_like(a11)
        chi = float((w * yy * yy).sum()) - y1 * ns
    # profile over the shift, refined by the parabola through the three points around the grid minimum
    j = np.clip(np.argmin(chi, axis=1), 1, DGRID.size - 2)
    r = np.arange(kf.size)
    ym, y0, yp = chi[r, j - 1], chi[r, j], chi[r, j + 1]
    curv = yp - 2.0 * y0 + ym
    step = np.where(curv > 0, 0.5 * (ym - yp) / np.where(curv > 0, curv, 1.0), 0.0)
    prof = y0 - np.where(curv > 0, 0.125 * (yp - ym) ** 2 / np.where(curv > 0, curv, 1.0), 0.0)
    i0 = int(np.argmin(prof))
    lo, hi = i0, i0
    while lo > 0 and prof[lo - 1] <= prof[i0] + 4.0:
        lo -= 1
    while hi < kf.size - 1 and prof[hi + 1] <= prof[i0] + 4.0:
        hi += 1
    lo, hi = max(min(lo, i0 - 1), 0), min(max(hi, i0 + 1), kf.size - 1)
    p2 = np.polyfit(kf[lo:hi + 1] - kf[i0], prof[lo:hi + 1], 2)
    edge = bool(i0 in (0, kf.size - 1) or p2[0] <= 0)
    if p2[0] > 0:
        kap = float(kf[i0] - p2[1] / (2.0 * p2[0]))
        sig, cmin = float(1.0 / np.sqrt(p2[0])), float(p2[2] - p2[1] ** 2 / (4.0 * p2[0]))
    else:
        kap, sig, cmin = float(kf[i0]), float("nan"), float(prof[i0])
    return {"kappa": kap, "sigma": sig, "chi2": cmin, "ndf": nb - (4 if b_free else 3),
            "shift": float(DGRID[j[i0]] + step[i0] * (DGRID[1] - DGRID[0])), "b": float(bb[i0, j[i0]]),
            "n_sig": float(ns[i0, j[i0]]), "edge": edge}


def truth_signal(inp, cums, kappa_index, shift, n_window, tail=None):
    """Expected signal counts per 1 MeV bin: the model at a node, shifted, normalised to n_window pairs in the
    frozen window.  tail = (fraction, kind, scale): 'gauss' = a wide Gaussian of that sigma centred on the peak;
    'low' = an exponential towards low mass of that decay length starting at the peak."""
    sig = cums[kappa_index].counts(inp["edges"] - shift)
    if tail is not None:
        frac, kind, scale = tail
        peak, cen = MRES + shift, inp["centres"]
        if kind == "gauss":
            g = np.exp(-0.5 * ((cen - peak) / scale) ** 2)
        elif kind == "low":
            g = np.where(cen < peak, np.exp((cen - peak) / scale), 0.0)
        else:
            raise ValueError(kind)
        sig = (1.0 - frac) * sig + frac * sig.sum() * g / g.sum()
    win = (inp["centres"] > 2.95) & (inp["centres"] < 3.25)
    return sig * (n_window / sig[win].sum())
