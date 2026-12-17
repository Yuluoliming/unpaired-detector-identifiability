"""Unit tests for the shared histogram width estimator.

The default path must reproduce the historical flat-background Gaussian recipe
exactly; the fitted-background variants must return ratio 1 when data and
simulation share the same line shape.
"""
import numpy as np

from dimuon_anchor.hist_estimator import hist_width_ratio
from dimuon_anchor.validate_perbin import fit_peak


def _synthetic(seed=7):
    rng = np.random.default_rng(seed)
    edges = np.linspace(2.60, 3.55, 951)
    centers = 0.5 * (edges[:-1] + edges[1:])
    m0 = 3.0969
    bkg = 800.0 + 300.0 * (centers - 3.0) + 100.0 * (centers - 3.0) ** 2
    data = rng.normal(m0, 0.040, 400_000)
    sim = rng.normal(m0, 0.040, 400_000)
    hd = np.histogram(data, bins=edges)[0].astype(np.float64) + bkg
    return sim, hd, edges, centers, m0


def _legacy(sim, hd, edges, centers, m0):
    fd = fit_peak(hd, centers, 2.60, 3.55, m0)
    nb = hd.size
    kk = max(3, int(0.15 * nb))
    bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
    signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
    hs = np.histogram(sim, bins=edges)[0].astype(np.float64)
    hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
    fs = fit_peak(hs, centers, 2.60, 3.55, m0)
    return fs["sigma"] / fd["sigma"]


def test_default_is_bit_identical():
    sim, hd, edges, centers, m0 = _synthetic()
    old = _legacy(sim, hd, edges, centers, m0)
    new = hist_width_ratio(sim, hd, edges, "jpsi")
    assert new["ratio"] == old


def test_fitted_gaussian_ratio_unity():
    sim, hd, edges, _, _ = _synthetic(11)
    res = hist_width_ratio(sim, hd, edges, "jpsi", bkg="fitted", shape="gauss")
    assert abs(res["ratio"] - 1.0) < 0.005


def test_fitted_cb_ratio_unity_with_fixed_tail():
    sim, hd, edges, _, _ = _synthetic(13)
    res = hist_width_ratio(sim, hd, edges, "jpsi", bkg="fitted", shape="cb",
                           cb_tail={"alpha": 1.5, "n": 3.0})
    assert abs(res["ratio"] - 1.0) < 0.005


def test_fit_peak_keys_unchanged():
    _, hd, edges, centers, m0 = _synthetic()
    fd = fit_peak(hd, centers, 2.60, 3.55, m0)
    assert set(fd) == {"sigma", "mu", "A", "sigma_err", "binw", "resid"}
