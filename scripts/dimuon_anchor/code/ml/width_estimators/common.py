"""Shared helpers for the data-side width-estimator study (W0-W5).

Definitions
-----------
estimator A : per-cell Gaussian + quadratic background fit
              (code/measure_anchor.py, fit window 2.60-3.55 GeV, 0.5 MeV bins).
estimator B : global sideband-polynomial subtraction
              (code/ml/fwhm_systematics.py, +-150 MeV, 1 MeV bins).
M0          : PDG J/psi mass used by both codes, 3.0969 GeV.

All histograms here are counts per bin.  A density mixture is formed by
summing the per-cell model curves (or histograms) without renormalising each
cell, so the yield weighting is the sum itself.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402

M0 = float(RESONANCES["jpsi"].mass)
MU = 0.1056583755
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
FIT_LO, FIT_HI = 2.60, 3.55
SB_START = 0.06
HIST_NPZ = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
ANCHOR_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
TRAIN_CELLS = [(ie, ip) for ie in range(4) for ip in range(1, 4)]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "width_estimators"


def load_anchor():
    z = np.load(HIST_NPZ)
    h = z["h_jpsi"]
    edges = z["m_edges_jpsi"]
    c = 0.5 * (edges[:-1] + edges[1:])
    return h, edges, c


def cell_hist(h, ie, ip):
    return h[:, ie, ip].astype(np.float64)


def fwhm(h, centers):
    """Half-maximum width with linear interpolation between straddling bins."""
    h = np.clip(np.asarray(h, float), 0.0, None)
    if h.max() <= 0:
        return float("nan")
    k = int(np.argmax(h))
    half = 0.5 * h[k]
    left = np.where(h[: k + 1] < half)[0]
    right = np.where(h[k:] < half)[0]
    if left.size == 0 or right.size == 0:
        return float("nan")
    i = left[-1]
    j = k + right[0]

    def cross(i0, i1):
        y0, y1 = h[i0] - half, h[i1] - half
        if y1 == y0:
            return centers[i0]
        return centers[i0] + (centers[i1] - centers[i0]) * (-y0) / (y1 - y0)

    return float(abs(cross(i, i + 1) - cross(j - 1, j))) if j > i else float("nan")


def gauss_poly(x, A, mu, sig, b0, b1, b2, x0):
    d = x - x0
    return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) + b0 + b1 * d + b2 * d * d


def fit_gauss_poly(h, c, lo=FIT_LO, hi=FIT_HI, p0=None, maxfev=200000):
    """Estimator-A model on a histogram, exactly as measure_anchor.fit_slice."""
    m = (c >= lo) & (c <= hi)
    x = c[m]
    y = np.asarray(h, float)[m]
    x0 = float(np.mean(x))
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    if p0 is None:
        width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
        p0 = [peak, float(x[np.argmax(y)]), width_guess, base, 0.0, 0.0]
    bnd = ([0.0, lo, 0.0005, 0.0, -np.inf, -np.inf],
           [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
    popt, pcov = optimize.curve_fit(
        lambda xx, A, mu, sig, b0, b1, b2: gauss_poly(xx, A, mu, sig, b0, b1, b2, x0),
        x, y, p0=p0, bounds=bnd, maxfev=maxfev)
    perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    model = gauss_poly(x, *popt, x0)
    chi2 = float(np.sum((y - model) ** 2 / np.maximum(y, 1.0)))
    ndf = int(len(x) - len(popt))
    return {"params": [float(v) for v in popt],
            "errors": [float(v) for v in perr],
            "x0": x0, "chi2": chi2, "ndf": ndf, "chi2_ndf": chi2 / max(ndf, 1),
            "n_bins": int(len(x)), "fit_range": [lo, hi]}


def fit_params_dict(fit, keys):
    return {k: float(v) for k, v in zip(keys, fit["params"])}


def bg_height_at_m0(params, x0, m0=M0):
    A, mu, sig, b0, b1, b2 = params
    d = m0 - x0
    return float(b0 + b1 * d + b2 * d * d)


def poly_subtract(h, c, order, sb_start=SB_START):
    side = np.abs(c - M0) > sb_start
    coeff = np.polyfit(c[side], h[side], order)
    bg = np.polyval(coeff, c)
    return h - bg, bg, coeff


def load_single_shard_window(m_lo=M0 - 0.15, m_hi=M0 + 0.15):
    """First OS shard, exactly the fwhm_systematics cap=200k sample."""
    dset = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
    sh = sorted(dset.glob("part-*.npz"))[0]
    with np.load(sh) as z:
        m = z["m"].astype(np.float64)
    sel = (m >= m_lo) & (m <= m_hi)
    return m[sel]


def hist1d(values, lo, hi, nb):
    edges = np.linspace(lo, hi, nb + 1)
    h, _ = np.histogram(values, bins=edges)
    return h.astype(np.float64), edges, 0.5 * (edges[:-1] + edges[1:])


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", p)
    return p
