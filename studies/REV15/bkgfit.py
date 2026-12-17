# -*- coding: utf-8 -*-
"""Second implementation of the same-sign template background (REV15).

Written from the text of
task_book/REV15_payload/README_FOR_THE_SECOND_IMPLEMENTER.md alone.
Standard library + numpy only.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- cell grid --
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4], dtype=np.float64)
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0], dtype=np.float64)
N_ETA = ETA_EDGES.size - 1          # 4
N_PT = PT_EDGES.size - 1            # 5
MU_PT_MIN = float(PT_EDGES[0])      # 3.5
MU_ABS_ETA_MAX = float(ETA_EDGES[-1])  # 2.4


def _bin(values, edges):
    """Half-open bin index; -1 outside [edges[0], edges[-1])."""
    values = np.asarray(values, dtype=np.float64)
    idx = np.searchsorted(edges, values, side="right") - 1
    return np.where((values >= edges[0]) & (values < edges[-1]), idx, -1)


def cell_of_pair(pt1, eta1, pt2, eta2):
    """Flat cell index (ieta * 5 + ipt), -1 where the pair has no cell."""
    pt1 = np.asarray(pt1, dtype=np.float64)
    eta1 = np.asarray(eta1, dtype=np.float64)
    pt2 = np.asarray(pt2, dtype=np.float64)
    eta2 = np.asarray(eta2, dtype=np.float64)
    pbar_t = 0.5 * (pt1 + pt2)
    abseta_bar = 0.5 * (np.abs(eta1) + np.abs(eta2))
    muon_ok = (
        (pt1 > MU_PT_MIN) & (pt2 > MU_PT_MIN)
        & (np.abs(eta1) < MU_ABS_ETA_MAX) & (np.abs(eta2) < MU_ABS_ETA_MAX)
    )
    ieta = _bin(abseta_bar, ETA_EDGES)
    ipt = _bin(pbar_t, PT_EDGES)
    valid = muon_ok & (ieta >= 0) & (ipt >= 0)
    return np.where(valid, ieta * N_PT + ipt, -1)


# ------------------------------------------------------------- resonances ----
def j_edges():
    """95 bins of 0.01 GeV; edges round(2.60 + 0.01 i, 2), i = 0..95."""
    return np.round(2.60 + 0.01 * np.arange(96, dtype=np.float64), 2)


def z_edges():
    """60 bins of 1 GeV from 60 to 120."""
    return np.arange(60.0, 121.0, 1.0)


def resonance(name):
    if name == "Z":
        return dict(
            name="Z",
            cells=[4, 8, 9, 13, 14, 19],
            lo=60.0, hi=120.0,
            edges=z_edges(),
            control=[(60.0, 76.0), (106.0, 120.0)],
            window=(81.0, 101.0),
            M=90.0, H=30.0,
            extra=None,
        )
    if name == "J":
        return dict(
            name="J",
            cells=[2, 3, 7, 8, 12, 13, 17, 18],
            lo=2.60, hi=3.55,
            edges=j_edges(),
            control=[(2.70, 2.90), (3.30, 3.50)],
            window=(2.95, 3.25),
            M=3.075, H=0.475,
            extra="14",
        )
    raise ValueError(name)


def centres(edges):
    return 0.5 * (edges[:-1] + edges[1:])


def bin_masks(spec):
    """Boolean masks over bins: low control, high control, window."""
    e = spec["edges"]
    c = centres(e)
    lo_a, lo_b = spec["control"][0]
    hi_a, hi_b = spec["control"][1]
    w_a, w_b = spec["window"]
    low = (c > lo_a) & (c < lo_b)
    high = (c > hi_a) & (c < hi_b)
    win = (c > w_a) & (c < w_b)
    return low, high, win


def xcoord(spec):
    return (centres(spec["edges"]) - spec["M"]) / spec["H"]


# -------------------------------------------------------------- the fit ------
def fit_level(d, t, f, x, fit_bins, win_bins, linear):
    """One weighted fit of section 3.3 (three variance passes).

    d, t, f: full-length histograms of the cell (os, ss, normalised signal).
    Returns a dict with the coefficients, chi2, error of k0, the background
    over the window bins and diagnostics.
    """
    ncol = 3 if linear else 2
    nb = int(fit_bins.size)
    A = np.zeros((nb + 1, ncol), dtype=np.float64)
    A[:nb, 0] = f[fit_bins]
    A[:nb, 1] = t[fit_bins]
    if linear:
        A[:nb, 2] = t[fit_bins] * x[fit_bins]
    A[nb, 0] = f[win_bins].sum()
    A[nb, 1] = t[win_bins].sum()
    if linear:
        A[nb, 2] = float((t[win_bins] * x[win_bins]).sum())

    y = np.empty(nb + 1, dtype=np.float64)
    y[:nb] = d[fit_bins]
    y[nb] = float(d[win_bins].sum())

    base = np.maximum(y, 1.0)
    var = base.copy()
    n_pinv = 0
    cond = np.nan
    for _ in range(3):
        w = 1.0 / var
        AW = A * w[:, None]
        M = AW.T @ A
        cond = float(np.linalg.cond(M))
        try:
            C = np.linalg.inv(M)
        except np.linalg.LinAlgError:  # pragma: no cover - recorded if it happens
            C = np.linalg.pinv(M)
            n_pinv += 1
        coeff = C @ (AW.T @ y)
        if linear:
            k_fit = coeff[1] + coeff[2] * x[fit_bins]
            k_win = coeff[1] + coeff[2] * x[win_bins]
        else:
            k_fit = np.full(nb, coeff[1], dtype=np.float64)
            k_win = np.full(int(win_bins.size), coeff[1], dtype=np.float64)
        tv_fit = k_fit ** 2 * t[fit_bins]
        tv_win = k_win ** 2 * t[win_bins]
        var = base.copy()
        var[:nb] += tv_fit
        var[nb] += float(tv_win.sum())

    resid = y - A @ coeff
    chi2 = float(np.sum(resid ** 2 / var))
    out = dict(
        n_s=float(coeff[0]),
        k0=float(coeff[1]),
        k1=float(coeff[2]) if linear else 0.0,
        k0_error=float(np.sqrt(abs(C[1, 1]))),
        k0_error_signed=float(np.sqrt(C[1, 1])) if C[1, 1] >= 0 else float("nan"),
        chi2=chi2,
        n_rows=int(nb + 1),
        n_dof=int(nb + 1 - ncol),
        cond=cond,
        n_pinv=n_pinv,
        b_win=k_win * t[win_bins],
    )
    return out


def window_moments(b_win, spec):
    """count, mean, variance of section 3.4 over the window bins."""
    c = centres(spec["edges"])[bin_masks(spec)[2]]
    count = float(b_win.sum())
    if count != 0.0:
        mean = float((b_win * c).sum() / count)
        var = float((b_win * (c - mean) ** 2).sum() / count)
    else:
        mean = float("nan")
        var = float("nan")
    return count, mean, var


# --------------------------------------------------------------- inputs ------
def read_selected(path, spec):
    """Read one pair file and return the mass, cell and per-cell histograms.

    Applies: nMuon == 2, mass inside the range, the extra requirement, and a
    cell from the list.
    """
    with np.load(path) as z:
        nm = z["nMuon"]
        idx = np.flatnonzero(nm == 2)
        m = z["m"][idx].astype(np.float64)
        pt1 = z["pt1"][idx].astype(np.float64)
        pt2 = z["pt2"][idx].astype(np.float64)
        eta1 = z["eta1"][idx].astype(np.float64)
        eta2 = z["eta2"][idx].astype(np.float64)

    keep = (m >= spec["lo"]) & (m < spec["hi"])
    if spec["extra"] == "14":
        keep &= (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
    m = m[keep]
    pt1, pt2, eta1, eta2 = pt1[keep], pt2[keep], eta1[keep], eta2[keep]

    cell = cell_of_pair(pt1, eta1, pt2, eta2)
    hist = {}
    for c in spec["cells"]:
        sel = m[cell == c]
        hist[c] = np.histogram(sel, bins=spec["edges"])[0].astype(np.float64)
    return hist


def normalised_signal(sig_row):
    s = float(sig_row.sum())
    if s == 0.0:
        raise ValueError("signal histogram sums to zero")
    return np.asarray(sig_row, dtype=np.float64) / s
