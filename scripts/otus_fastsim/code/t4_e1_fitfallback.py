# -*- coding: utf-8 -*-
r"""Per-bin peak fits used for the E1 charge/phi/eta structure.

Model choice (see verify/T4/E1_fit_*.json "models" blocks and docs/T4_STATUS_E1.md):
the anchor-table fit core (code/t4_anchorfit.py, copied from
C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code\measure_anchor.py) is used for the
*inclusive* reference peaks, where it reproduces the anchor table exactly, and is kept
as a per-bin cross-check.  At per-bin statistics (7e4-9e4 events for Z, 2e4 for
Upsilon) that 7-parameter Voigt + quadratic background fit is degenerate in the peak
position, so the per-bin fits use the fallback models named in the task book:

  Z          : BW(MZ,GZ) (x) Gauss + linear background, 0.5 GeV bins, 76-106 GeV
               core copied from code/t3_v6.py (sha256 458F54A44A0769C1C58AE7F4E39718
               F6808F527EB4BAB2F016A8D1DC33537887), same parameterisation
               [amp, dm, sig, a, b] and same bounds as T3 V6.
  J/psi, Ups : Gauss + linear background on the anchor histogram grid
               (0.5 MeV / 1 MeV per bin), same fit windows as the anchor table
               (2.60-3.55, 9.10-9.86 GeV).

Both use binned Poisson chi2 (sigma = sqrt(N+1), absolute_sigma=True), as in T3 V6.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize
from scipy.signal import fftconvolve

MZ = 91.1876
GZ = 2.4952
DX = 0.05
XK = np.arange(-60.0, 60.0 + 0.5 * DX, DX)
_HWHM = 0.5 * GZ
_BWW = (_HWHM / np.pi) / (XK * XK + _HWHM * _HWHM)
_BWW = _BWW / (_BWW.sum() * DX)


def shape_bw_gauss(x, dm, sig):
    """BW(MZ,GZ) (x) Gauss(dm,sig), normalised, evaluated at x (T3 V6 core)."""
    g = np.exp(-0.5 * ((XK - dm) / sig) ** 2)
    g = g / (g.sum() * DX)
    conv = fftconvolve(_BWW, g, mode="same") * DX
    return np.interp(x - MZ, XK, conv)


def rebin(counts, edges, lo, hi, width):
    """Sum counts onto a regular grid [lo, hi] with the given width."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    new_edges = np.arange(lo, hi + 0.5 * width, width)
    y, _ = np.histogram(centers, bins=new_edges, weights=counts.astype(float))
    return y, 0.5 * (new_edges[:-1] + new_edges[1:])


def fit_bw_gauss_lin(counts, edges, fit=(76.0, 106.0), width=0.5, tag=""):
    """BW (x) Gauss + linear background; parameterisation identical to T3 V6."""
    lo, hi = fit
    y, x = rebin(counts, edges, lo, hi, width)
    n_window = int(y.sum())
    out = dict(tag=tag, model="bw_gauss+linear", n_window=n_window,
               fit_range_GeV=[lo, hi], bin_width_GeV=width,
               converged=False, error=None, mu=np.nan, mu_err=np.nan,
               sigma=np.nan, sigma_err=np.nan, amplitude=np.nan,
               yield_events=np.nan, chi2=np.nan, ndf=int(x.size - 5), chi2_ndf=np.nan)
    if n_window < 500:
        out["error"] = "n_window<500"
        return out
    yerr = np.sqrt(y + 1.0)
    a0 = float(np.median(y[(x < 80.0) | (x > 102.0)]))
    a0 = max(a0, 1.0)
    bm = max(5.0 * a0, 50.0)
    p0 = [float(max(n_window, 10)), 0.0, 2.0, a0, 0.0]
    bnd = ([0.0, -6.0, 0.3, 0.0, -bm],
           [float(10 * max(n_window, 1000)), 6.0, 20.0, 10.0 * a0, bm])

    def f(xx, amp, dm, sig, a, b):
        return amp * shape_bw_gauss(xx, dm, sig) + a + b * (xx - MZ)

    try:
        popt, pcov = optimize.curve_fit(f, x, y, p0=p0, bounds=bnd, sigma=yerr,
                                        absolute_sigma=True, maxfev=40000)
    except Exception as exc:  # noqa: BLE001
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
        return out
    perr = np.sqrt(np.abs(np.diag(pcov)))
    chi2 = float(np.sum(((y - f(x, *popt)) / yerr) ** 2))
    out.update(converged=bool(np.all(np.isfinite(popt)) and np.all(np.isfinite(perr))
                              and popt[2] > 0.0),
               dm=float(popt[1]), dm_err=float(perr[1]),
               mu=float(MZ + popt[1]), mu_err=float(perr[1]),
               sigma=float(popt[2]), sigma_err=float(perr[2]),
               amplitude=float(popt[0]), yield_events=float(popt[0]),
               chi2=chi2, ndf=int(x.size - 5), chi2_ndf=chi2 / max(x.size - 5, 1))
    return out


def fit_gauss_lin(counts, edges, fit, sig0, tag=""):
    """Gauss + linear background on the anchor histogram grid."""
    lo, hi = fit
    centers = 0.5 * (edges[:-1] + edges[1:])
    sel = (centers >= lo) & (centers <= hi)
    x = centers[sel]
    y = counts[sel].astype(float)
    width = float(edges[1] - edges[0])
    n_window = int(y.sum())
    out = dict(tag=tag, model="gauss+linear", n_window=n_window,
               fit_range_GeV=[lo, hi], bin_width_GeV=width,
               converged=False, error=None, mu=np.nan, mu_err=np.nan,
               sigma=np.nan, sigma_err=np.nan, amplitude=np.nan,
               yield_events=np.nan, chi2=np.nan, ndf=int(x.size - 5), chi2_ndf=np.nan)
    if n_window < 300:
        out["error"] = "n_window<300"
        return out
    yerr = np.sqrt(y + 1.0)
    sb = (x < lo + 0.12 * (hi - lo)) | (x > hi - 0.12 * (hi - lo))
    a0 = float(np.median(y[sb]))
    peak = float(y.max() - a0)
    p0 = [max(peak, 1.0), float(x[int(np.argmax(y))]), sig0, max(a0, 0.5), 0.0]
    bnd = ([0.0, lo, 0.15 * sig0, 0.0, -np.inf], [np.inf, hi, 6.0 * sig0, np.inf, np.inf])

    def f(xx, amp, mu, sig, a, b):
        return amp * np.exp(-0.5 * ((xx - mu) / sig) ** 2) + a + b * (xx - MZ)

    try:
        popt, pcov = optimize.curve_fit(f, x, y, p0=p0, bounds=bnd, sigma=yerr,
                                        absolute_sigma=True, maxfev=200000)
    except Exception as exc:  # noqa: BLE001
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
        return out
    perr = np.sqrt(np.abs(np.diag(pcov)))
    chi2 = float(np.sum(((y - f(x, *popt)) / yerr) ** 2))
    out.update(converged=bool(np.all(np.isfinite(popt)) and np.all(np.isfinite(perr))
                              and popt[2] > 0.0),
               mu=float(popt[1]), mu_err=float(perr[1]),
               sigma=float(popt[2]), sigma_err=float(perr[2]),
               amplitude=float(popt[0]),
               yield_events=float(popt[0] * popt[2] * np.sqrt(2.0 * np.pi) / width),
               chi2=chi2, ndf=int(x.size - 5), chi2_ndf=chi2 / max(x.size - 5, 1))
    return out


SIG0 = {"jpsi": 0.031, "ups1s": 0.084}


def fit_counts(counts, edges, kind, fit, tag=""):
    """Dispatch on resonance kind."""
    if kind == "z":
        return fit_bw_gauss_lin(counts, edges, fit=fit, tag=tag)
    return fit_gauss_lin(counts, edges, fit=fit, sig0=SIG0[kind], tag=tag)
