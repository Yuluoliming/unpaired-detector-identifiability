"""Agreement metrics shared by every workstream.

Definitions are frozen here so that "the model agrees with the data" means the
same number everywhere. Every reported agreement must cite one of these.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def mre(x):
    """Median relative error of an array of residuals (already relative)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(np.abs(x))) if x.size else float("nan")


def ks_1d(a, b):
    """Two-sample Kolmogorov-Smirnov statistic."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")
    return float(stats.ks_2samp(a, b).statistic)


def ks_scan_2d(xa, ya, xb, yb, xbins=8, ybins=8, xr=None, yr=None):
    """Max 1-D KS over a coarse 2-D grid: a cheap 2-D KS proxy.

    Returns (max_ks, table) where table is a list of dicts with the per-cell KS.
    """
    xa = np.asarray(xa, float); ya = np.asarray(ya, float)
    xb = np.asarray(xb, float); yb = np.asarray(yb, float)
    if xr is None:
        xr = (float(np.nanmin([np.nanmin(xa), np.nanmin(xb)])),
              float(np.nanmax([np.nanmax(xa), np.nanmax(xb)])))
    if yr is None:
        yr = (float(np.nanmin([np.nanmin(ya), np.nanmin(yb)])),
              float(np.nanmax([np.nanmax(ya), np.nanmax(yb)])))
    xe = np.linspace(xr[0], xr[1], xbins + 1)
    ye = np.linspace(yr[0], yr[1], ybins + 1)
    table = []
    best = 0.0
    for i in range(xbins):
        for j in range(ybins):
            ma = (xa >= xe[i]) & (xa < xe[i + 1]) & (ya >= ye[j]) & (ya < ye[j + 1])
            mb = (xb >= xe[i]) & (xb < xe[i + 1]) & (yb >= ye[j]) & (yb < ye[j + 1])
            if ma.sum() < 50 or mb.sum() < 50:
                continue
            k = ks_1d(ya[ma], yb[mb])
            table.append({"xcell": i, "ycell": j,
                          "xr": [float(xe[i]), float(xe[i + 1])],
                          "yr": [float(ye[j]), float(ye[j + 1])],
                          "ks_y": k, "na": int(ma.sum()), "nb": int(mb.sum())})
            if np.isfinite(k) and k > best:
                best = k
    return float(best), table


def wasserstein_1d(a, b):
    """1-Wasserstein (earth mover) distance between two 1-D samples."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")
    return float(stats.wasserstein_distance(a, b))


def chi2_ndf(obs, sim, edges=None, min_count=20):
    """Binned chi2/ndf between two samples using Poisson errors on the sum.

    ndf = (#bins used) - 1. Bins with fewer than `min_count` total entries are
    dropped (and counted) to avoid meaningless high-chi2 cells.
    """
    obs = np.asarray(obs, float); sim = np.asarray(sim, float)
    obs = obs[np.isfinite(obs)]; sim = sim[np.isfinite(sim)]
    if edges is None:
        lo = min(obs.min(), sim.min()); hi = max(obs.max(), sim.max())
        edges = np.linspace(lo, hi, 41)
    ho = np.histogram(obs, bins=edges)[0].astype(float)
    hs = np.histogram(sim, bins=edges)[0].astype(float)
    # normalise sim to obs yield
    if hs.sum() <= 0 or ho.sum() <= 0:
        return float("nan"), {"reason": "empty"}
    hs *= ho.sum() / hs.sum()
    tot = ho + hs
    m = tot >= min_count
    if m.sum() < 3:
        return float("nan"), {"used_bins": int(m.sum())}
    chi2 = float((((ho[m] - hs[m]) ** 2) / tot[m]).sum())
    ndf = int(m.sum()) - 1
    return chi2 / ndf, {"chi2": chi2, "ndf": ndf, "used_bins": int(m.sum()),
                        "dropped_bins": int((~m).sum())}


def tail_ratio(obs, sim, frac=0.05):
    """Ratio of simulated to observed population in the far quantile of |values|.

    Both inputs are expected to be residuals (signed or relative). `frac` is the
    tail fraction of the *observed* |value| distribution.
    """
    obs = np.asarray(obs, float); sim = np.asarray(sim, float)
    obs = obs[np.isfinite(obs)]; sim = sim[np.isfinite(sim)]
    if obs.size < 100 or sim.size < 100:
        return float("nan")
    thr = np.quantile(np.abs(obs), 1.0 - frac)
    o = (np.abs(obs) > thr).mean()
    s = (np.abs(sim) > thr).mean()
    return float(s / o) if o > 0 else float("nan")


def summary_agreement(obs: dict, sim: dict, bins: dict | None = None) -> dict:
    """Convenience: agreement of a few key 1-D marginals.

    `obs` and `sim` are dicts of 1-D arrays keyed by quantity name.
    Returns a flat dict of metric values suitable for json dumping.
    """
    out = {}
    for key in sorted(set(obs) & set(sim)):
        edges = None if bins is None else bins.get(key)
        c2, info = chi2_ndf(obs[key], sim[key], edges=edges)
        out[f"chi2_ndf[{key}]"] = c2
        out[f"w1[{key}]"] = wasserstein_1d(obs[key], sim[key])
        out[f"ks[{key}]"] = ks_1d(obs[key], sim[key])
    return out
