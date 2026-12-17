"""Shared histogram width estimator for the dimuon mass closure.

The legacy recipe fits the data histogram with a Gaussian plus quadratic
background (fit_peak), scales the simulated histogram to the fitted Gaussian
yield, adds a flat background taken from the data sidebands, and refits. That
recipe is kept bit-for-bit as the default (bkg='flat', shape='gauss').

Two alternatives are provided for this study:

* bkg='fitted', shape='gauss': the data background is the fitted quadratic
  (shape and normalisation), and the simulated histogram is scaled to the data
  signal including the radiative tail, i.e. window counts minus the fitted
  background integral.
* bkg='fitted', shape='cb': same normalisation, with a Crystal Ball line
  shape whose low-mass tail parameters (alpha, n) are fixed per resonance from a
  global fit to the summed data histogram.

All three return the ratio sigma_sim/sigma_data and the two fit dictionaries.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from dimuon_anchor import RESONANCES

# Fit windows are the calibration windows used by the closure chain.
ANCHOR_FIT = {
    "jpsi": (2.60, 3.55),
    "psi2s": (3.50, 4.05),
    "ups1s": (9.10, 9.86),
    "ups2s": (9.92, 10.18),
    "z": (76.0, 106.0),
}

__all__ = [
    "ANCHOR_FIT",
    "cb_shape",
    "fit_peak_full",
    "global_cb_tail",
    "hist_width_ratio",
]


def cb_shape(x, mu, sigma, alpha, n):
    """Unnormalised Crystal Ball with a low-mass tail (peak height 1 at mu)."""
    t = (x - mu) / sigma
    a = abs(float(alpha))
    nn = float(n)
    aa = (nn / a) ** nn * np.exp(-0.5 * a * a)
    bb = nn / a - a
    tail = aa * np.power(np.maximum(bb - t, 1e-12), -nn)
    return np.where(t > -a, np.exp(-0.5 * t * t), tail)


def _legacy_bkg(hd, nb):
    kk = max(3, int(0.15 * nb))
    return float(np.median(np.r_[hd[:kk], hd[-kk:]]))


def _gauss_model(xx, A, mu, sig, b0, b1, b2, x0):
    d = xx - x0
    return A * np.exp(-0.5 * ((xx - mu) / sig) ** 2) + b0 + b1 * d + b2 * d * d


def _cb_model(xx, A, mu, sig, b0, b1, b2, x0, alpha, n):
    d = xx - x0
    return A * cb_shape(xx, mu, sig, alpha, n) + b0 + b1 * d + b2 * d * d


def _starts(x, y, m0, n_starts):
    peak = float(max(y.max() - np.median(np.sort(y)[: max(3, len(y) // 6)]), 1.0))
    mu_peak = float(x[np.argmax(y)])
    spreads = np.linspace(0.004 * m0, 0.06 * m0, max(1, n_starts - 1))
    return [(peak, mu_peak, s) for s in np.r_[0.02 * m0, spreads]]


def fit_peak_full(counts, centers, lo, hi, m0, shape="gauss", alpha=None,
                  n=None, n_starts=5):
    """Gaussian or Crystal Ball plus quadratic background.

    Returns every key of validate_perbin.fit_peak plus b0, b1, b2, x0 and the
    fit-window bounds. When shape='cb' the tail parameters must be supplied and
    are held fixed.
    """
    m = (centers >= lo) & (centers <= hi)
    x = np.asarray(centers[m], dtype=np.float64)
    y = np.asarray(counts[m], dtype=np.float64)
    if y.sum() < 300:
        return None
    x0 = float(np.mean(x))
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    bnd_lo = [0.0, lo, 1e-4, 0.0, -np.inf, -np.inf]
    bnd_hi = [np.inf, hi, 0.15 * m0, np.inf, np.inf, np.inf]
    if shape == "cb":
        if alpha is None or n is None:
            raise ValueError("shape='cb' needs alpha and n")
        def model(xx, A, mu, sig, b0, b1, b2):
            return _cb_model(xx, A, mu, sig, b0, b1, b2, x0,
                             float(alpha), float(n))
    elif shape == "gauss":
        def model(xx, A, mu, sig, b0, b1, b2):
            return _gauss_model(xx, A, mu, sig, b0, b1, b2, x0)
    else:
        raise ValueError("shape must be 'gauss' or 'cb'")
    best = None
    for peak, mu_peak, sig0 in _starts(x, y, m0, n_starts):
        p0 = [peak, mu_peak, sig0, base, 0.0, 0.0]
        try:
            popt, pcov = optimize.curve_fit(
                model, x, y, p0=p0, bounds=(bnd_lo, bnd_hi), maxfev=200000)
        except Exception:
            continue
        resid = float(((model(x, *popt) - y) ** 2).sum())
        sig = float(popt[2])
        if sig >= 0.149 * m0:
            continue
        if best is None or resid < best[0]:
            best = (resid, popt, pcov)
    if best is None:
        return None
    resid, popt, pcov = best
    out = {
        "sigma": float(popt[2]),
        "mu": float(popt[1]),
        "A": float(popt[0]),
        "sigma_err": float(np.sqrt(max(pcov[2, 2], 0.0))),
        "binw": float(centers[1] - centers[0]),
        "resid": resid,
        "b0": float(popt[3]),
        "b1": float(popt[4]),
        "b2": float(popt[5]),
        "x0": x0,
        "window": [float(lo), float(hi)],
    }
    if shape == "cb":
        out["alpha"] = float(alpha)
        out["n"] = float(n)
    return out


def _bkg_counts(fit, centers, mask):
    d = centers[mask] - fit["x0"]
    return fit["b0"] + fit["b1"] * d + fit["b2"] * d * d


def global_cb_tail(data_hist_cells, edges, region, fit_window=None,
                   n_starts=6):
    """Fit the summed data histogram of one resonance with CB + quadratic.

    Returns {'alpha': ..., 'n': ..., 'fit': ...}. The tail parameters are the
    only quantities taken from this fit; per-cell fits hold them fixed.
    """
    hists = np.asarray(data_hist_cells, dtype=np.float64)
    if hists.ndim == 1:
        total = hists
    else:
        total = hists.reshape(hists.shape[0], -1).sum(axis=1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    lo, hi = fit_window if fit_window is not None else ANCHOR_FIT[region]
    m0 = RESONANCES[region].mass
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = total[m]
    if y.sum() < 1000:
        return None
    x0 = float(np.mean(x))
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    mu_peak = float(x[np.argmax(y)])
    best = None
    for sig0 in np.linspace(0.01 * m0, 0.06 * m0, 6):
        for a0 in (0.8, 1.2, 1.8, 2.5):
            for n0 in (1.5, 3.0, 6.0):
                p0 = [peak, mu_peak, sig0, base, 0.0, 0.0, a0, n0]
                bnd = ([0.0, lo, 1e-4, 0.0, -np.inf, -np.inf, 0.3, 1.5],
                       [np.inf, hi, 0.15 * m0, np.inf, np.inf, np.inf, 5.0, 20.0])
                try:
                    popt, pcov = optimize.curve_fit(
                        lambda xx, A, mu, sig, b0, b1, b2, aa, nn:
                        _cb_model(xx, A, mu, sig, b0, b1, b2, x0, aa, nn),
                        x, y, p0=p0, bounds=bnd, maxfev=200000)
                except Exception:
                    continue
                fit_y = _cb_model(x, popt[0], popt[1], popt[2], popt[3],
                                  popt[4], popt[5], x0, popt[6], popt[7])
                resid = float(((fit_y - y) ** 2).sum())
                if best is None or resid < best[0]:
                    best = (resid, popt, pcov)
    if best is None:
        return None
    resid, popt, pcov = best
    alpha = float(popt[6])
    nn = float(popt[7])
    boundary = []
    if alpha <= 0.3 + 1e-6 or alpha >= 5.0 - 1e-6:
        boundary.append("alpha")
    if nn <= 1.5 + 1e-6 or nn >= 20.0 - 1e-6:
        boundary.append("n")
    fit = {
        "sigma": float(popt[2]), "mu": float(popt[1]), "A": float(popt[0]),
        "sigma_err": float(np.sqrt(max(pcov[2, 2], 0.0))),
        "binw": float(centers[1] - centers[0]), "resid": resid,
        "b0": float(popt[3]), "b1": float(popt[4]), "b2": float(popt[5]),
        "x0": x0, "window": [float(lo), float(hi)],
        "alpha": alpha, "n": nn,
    }
    return {"alpha": alpha, "n": nn, "fit": fit,
            "converged": not boundary, "boundary": boundary}


def hist_width_ratio(m_sim, data_hist, edges, region, bkg="flat", shape="gauss",
                     fit_window=None, cb_tail=None, alpha_scale=1.0,
                     n_starts=5):
    """Return sigma_sim/sigma_data for one cell.

    Parameters
    ----------
    m_sim : array-like
        Simulated dimuon masses (GeV) for this cell.
    data_hist : array-like
        Data histogram counts in the same binning.
    edges : array-like
        Bin edges (GeV).
    region : str
        Resonance name; selects the mass and fit window.
    bkg : {'flat', 'fitted'}
        'flat' is the legacy sideband-median background; 'fitted' uses the
        data-fitted quadratic per bin.
    shape : {'gauss', 'cb'}
        Peak line shape. 'cb' requires bkg='fitted' and cb_tail.
    fit_window : (lo, hi), optional
        Override for the region's default calibration window.
    cb_tail : dict, optional
        {'alpha': ..., 'n': ...} fixed tail parameters for shape='cb'.
    alpha_scale : float
        Multiplies the fixed alpha (sensitivity study only).
    """
    from dimuon_anchor.validate_perbin import fit_peak

    if shape == "cb" and bkg != "fitted":
        raise ValueError("shape='cb' requires bkg='fitted'")
    data_hist = np.asarray(data_hist, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    lo, hi = fit_window if fit_window is not None else ANCHOR_FIT[region]
    m0 = RESONANCES[region].mass
    m = (centers >= lo) & (centers <= hi)
    hs = np.histogram(np.asarray(m_sim, dtype=np.float64), bins=edges)[0].astype(np.float64)
    nb = data_hist.size

    if bkg == "flat" and shape == "gauss":
        fd = fit_peak(data_hist, centers, lo, hi, m0, n_starts=n_starts)
        if fd is None:
            return None
        bkg_level = _legacy_bkg(data_hist, nb)
        signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
        hs_use = hs * (signal / max(hs.sum(), 1.0)) + bkg_level
        fs = fit_peak(hs_use, centers, lo, hi, m0, n_starts=n_starts)
        if fs is None:
            return None
        return {
            "ratio": float(fs["sigma"] / fd["sigma"]),
            "sigma_data": float(fd["sigma"]), "sigma_sim": float(fs["sigma"]),
            "data_fit": fd, "sim_fit": fs,
            "signal_data": float(signal), "bkg_level": float(bkg_level),
            "bkg_mode": bkg, "shape": shape,
        }

    if bkg != "fitted":
        raise ValueError("bkg must be 'flat' or 'fitted'")
    if shape == "gauss":
        fd = fit_peak_full(data_hist, centers, lo, hi, m0, "gauss",
                           n_starts=n_starts)
    else:
        if cb_tail is None:
            raise ValueError("shape='cb' needs cb_tail={'alpha':..,'n':..}")
        fd = fit_peak_full(data_hist, centers, lo, hi, m0, "cb",
                           alpha=float(cb_tail["alpha"]) * float(alpha_scale),
                           n=float(cb_tail["n"]), n_starts=n_starts)
    if fd is None:
        return None
    bkg_bins = _bkg_counts(fd, centers, m)
    bkg_integral = float(np.sum(bkg_bins))
    signal = float(np.sum(data_hist[m]) - bkg_integral)
    sim_window = float(np.sum(hs[m]))
    if signal <= 0 or sim_window <= 0:
        return None
    hs_use = hs.copy()
    hs_use[m] = hs[m] * (signal / sim_window) + bkg_bins
    if shape == "gauss":
        fs = fit_peak_full(hs_use, centers, lo, hi, m0, "gauss",
                           n_starts=n_starts)
    else:
        fs = fit_peak_full(hs_use, centers, lo, hi, m0, "cb",
                           alpha=float(cb_tail["alpha"]) * float(alpha_scale),
                           n=float(cb_tail["n"]), n_starts=n_starts)
    if fs is None:
        return None
    return {
        "ratio": float(fs["sigma"] / fd["sigma"]),
        "sigma_data": float(fd["sigma"]), "sigma_sim": float(fs["sigma"]),
        "data_fit": fd, "sim_fit": fs,
        "signal_data": signal, "bkg_integral": bkg_integral,
        "bkg_mode": bkg, "shape": shape,
    }
