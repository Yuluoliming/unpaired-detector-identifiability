"""W1: estimator-A model forms applied directly to the global J/psi histogram.

Samples
-------
full   : all 19 OS shards, 0.5 MeV bins (work/hists/anchor_mass_hists.npz, h_jpsi)
single : first OS shard, +-150 MeV, 1 MeV bins (the fwhm_systematics sample)

Models (all include a quadratic background, b0 + b1 d + b2 d^2, d = m - x0)
gauss  : A exp(-0.5 ((m-mu)/sigma)^2)
double : A1 exp(...sigma1) + A2 exp(...sigma2), common mu
cb     : Crystal-Ball core (A, mu, sigma, alpha, n)

FWHM is the half-maximum width of the fitted model curve on a fine grid; for
the single Gaussian it equals 2.35482 sigma by construction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import optimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402


def cb_shape(t, alpha, n):
    a = abs(alpha)
    A = (n / a) ** n * np.exp(-0.5 * a * a)
    B = n / a - a
    return np.where(t > -a, np.exp(-0.5 * t * t), A * np.power(np.maximum(B - t, 1e-12), -n))


def gauss_model(x, A, mu, sig, b0, b1, b2, x0):
    d = x - x0
    return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) + b0 + b1 * d + b2 * d * d


def double_model(x, A1, mu, s1, A2, s2, b0, b1, b2, x0):
    d = x - x0
    return (A1 * np.exp(-0.5 * ((x - mu) / s1) ** 2)
            + A2 * np.exp(-0.5 * ((x - mu) / s2) ** 2)
            + b0 + b1 * d + b2 * d * d)


def cb_model(x, A, mu, sig, alpha, n, b0, b1, b2, x0):
    d = x - x0
    return A * cb_shape((x - mu) / sig, alpha, n) + b0 + b1 * d + b2 * d * d


def model_curve(kind, p, x, x0, m0):
    if kind == "gauss":
        return gauss_model(x, *p, x0)
    if kind == "double":
        return double_model(x, *p, x0)
    if kind == "cb":
        return cb_model(x, *p, x0)
    raise ValueError(kind)


def fit_one(kind, h, c, lo, hi):
    m = (c >= lo) & (c <= hi)
    x = c[m]
    y = h[m].astype(float)
    x0 = float(np.mean(x))
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    mu0 = float(x[np.argmax(y)])
    if kind == "gauss":
        p0 = [peak, mu0, 0.03, base, 0.0, 0.0]
        bnd = ([0, lo, 0.0005, 0, -np.inf, -np.inf],
               [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
        fn = lambda xx, A, mu, sig, b0, b1, b2: gauss_model(xx, A, mu, sig, b0, b1, b2, x0)
        names = ["A", "mu", "sigma", "b0", "b1", "b2"]
    elif kind == "double":
        p0 = [0.75 * peak, mu0, 0.025, 0.25 * peak, 0.07, base, 0.0, 0.0]
        bnd = ([0, lo, 0.003, 0, 0.01, 0, -np.inf, -np.inf],
               [np.inf, hi, 0.08, np.inf, 0.25, np.inf, np.inf, np.inf])
        fn = lambda xx, A1, mu, s1, A2, s2, b0, b1, b2: double_model(xx, A1, mu, s1, A2, s2, b0, b1, b2, x0)
        names = ["A1", "mu", "sigma1", "A2", "sigma2", "b0", "b1", "b2"]
    elif kind == "cb":
        p0 = [peak, mu0, 0.025, 1.2, 2.0, base, 0.0, 0.0]
        bnd = ([0, lo, 0.005, 0.5, 1.1, 0, -np.inf, -np.inf],
               [np.inf, hi, 0.2, 6.0, 30.0, np.inf, np.inf, np.inf])
        fn = lambda xx, A, mu, sig, alpha, n, b0, b1, b2: cb_model(xx, A, mu, sig, alpha, n, b0, b1, b2, x0)
        names = ["A", "mu", "sigma", "alpha", "n", "b0", "b1", "b2"]
    else:
        raise ValueError(kind)
    popt, pcov = optimize.curve_fit(fn, x, y, p0=p0, bounds=bnd, maxfev=400000)
    perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    model = fn(x, *popt)
    chi2 = float(np.sum((y - model) ** 2 / np.maximum(y, 1.0)))
    ndf = int(len(x) - len(popt))
    grid = np.linspace(C.M0 - 0.15, C.M0 + 0.15, 6001)
    curve = model_curve(kind, popt, grid, x0, C.M0)
    out = {"fit_range": [lo, hi], "x0": x0, "n_bins": int(len(x)),
           "chi2": chi2, "ndf": ndf, "chi2_ndf": chi2 / max(ndf, 1),
           "params": {k: float(v) for k, v in zip(names, popt)},
           "errors": {k: float(v) for k, v in zip(names, perr)},
           "model_fwhm_MeV": C.fwhm(curve, grid) * 1000}
    if kind in ("gauss", "cb"):
        out["sigma_MeV"] = float(popt[2] * 1000)
        out["fwhm_from_sigma_MeV"] = float(2.354820045 * popt[2] * 1000)
    if kind == "double":
        A1, mu, s1, A2, s2 = popt[:5]
        if s1 > s2:
            A1, A2, s1, s2 = A2, A1, s2, s1
        n1, n2 = A1 * s1, A2 * s2
        out.update({"sigma_narrow_MeV": float(s1 * 1000),
                    "sigma_wide_MeV": float(s2 * 1000),
                    "wide_fraction": float(n2 / (n1 + n2)) if n1 + n2 > 0 else None})
    return out


def main():
    h, edges, c = C.load_anchor()
    hfull = h.sum(axis=(1, 2)).astype(float)
    ms = C.load_single_shard_window()
    hsingle, es, cs = C.hist1d(ms, C.M0 - 0.15, C.M0 + 0.15, 300)
    samples = {
        "full_0p5MeV": (hfull, c),
        "full_1MeV": C.hist1d(np.repeat(c, hfull.astype(int)) if False else None, 0, 1, 1)[:0] if False else (None, None),
        "single_1MeV": (hsingle, cs),
    }
    # rebin the full histogram 0.5 -> 1 MeV over +-150 MeV without expanding events
    sel = (c >= C.M0 - 0.15) & (c <= C.M0 + 0.15)
    hsel = hfull[sel]
    if len(hsel) % 2:
        hsel = hsel[:-1]
    hfull1 = hsel.reshape(-1, 2).sum(axis=1)
    cf1 = 0.5 * (c[sel][:-1:2] + c[sel][1::2]) if len(c[sel]) % 2 == 0 else 0.5 * (c[sel][:-1][:-1:2] + c[sel][:-1][1::2])
    samples["full_1MeV"] = (hfull1, cf1)

    rep = {"m0_GeV": C.M0,
           "fit_window_GeV": [C.FIT_LO, C.FIT_HI],
           "raw_hist_fwhm": {},
           "models": {}}
    for sname, (hh, cc) in samples.items():
        rep["raw_hist_fwhm"][sname] = C.fwhm(hh, cc) * 1000
        rep["models"][sname] = {}
        for kind in ("gauss", "double", "cb"):
            try:
                rep["models"][sname][kind] = fit_one(kind, hh, cc, C.FIT_LO, C.FIT_HI)
                print(sname, kind, rep["models"][sname][kind]["model_fwhm_MeV"],
                      rep["models"][sname][kind]["chi2_ndf"])
            except Exception as exc:  # noqa: BLE001
                rep["models"][sname][kind] = {"error": f"{type(exc).__name__}: {exc}"}
                print(sname, kind, "FAILED", exc)
    C.write_json("w1_global_model_fits.json", rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
