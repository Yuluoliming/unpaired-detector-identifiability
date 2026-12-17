# -*- coding: utf-8 -*-
"""Unit tests for the D51 anchor line-shape fit module (T8a U4)."""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim.anchors import fit as af


def test_bin_centers_shape():
    x = af.bin_centers(*af.WINDOWS["jpsi"])
    assert x.size == 1900
    assert x[0] == pytest.approx(2.60025, abs=1e-9)
    assert np.all(np.diff(x) > 0)


def test_crystal_ball_is_one_at_peak_and_has_low_tail():
    cb = af.CrystalBall(alpha=1.5, n=5.0, mass=3.0969)
    assert float(cb(np.array([3.1])[0], 3.1, 0.03)) == pytest.approx(1.0, rel=1e-6)
    low = float(cb(3.1 - 5.0 * 0.03, 3.1, 0.03))
    gauss = float(np.exp(-0.5 * 25.0))
    assert low > gauss  # the tail exceeds the pure Gaussian
    assert low < 1.0


def test_voigt_is_one_at_peak_and_positive():
    v = af.VoigtFixedWidth(1.2476)
    xs = np.linspace(80.0, 100.0, 1001)
    vals = v(xs, 91.1876, 2.0)
    assert float(v(np.array([91.1876])[0], 91.1876, 2.0)) == pytest.approx(1.0, rel=1e-9)
    assert np.all(vals > 0.0)


def test_poisson_deviance_zero_for_exact_model():
    y = np.array([0.0, 1.0, 5.0, 30.0])
    assert af.poisson_deviance(y, y) == pytest.approx(0.0, abs=1e-9)
    # empty bin: deviance equals mu
    assert af.poisson_deviance(np.array([0.0]), np.array([2.0])) == pytest.approx(4.0)


def test_weighted_chi2_ignores_empty_bins():
    y = np.array([3.0, 4.0, 99.0])
    v = np.array([1.0, 4.0, 0.0])
    mu = np.array([2.0, 5.0, 0.0])
    expect = (1.0 ** 2) / 1.0 + ((-1.0) ** 2) / 4.0
    assert af.weighted_chi2(y, v, mu) == pytest.approx(expect)


def _jpsi_toy(n_bins=400, seed=20261107, mu=3.10, sigma=0.03, amp=None, base=20.0):
    lo, hi, width = af.WINDOWS["jpsi"]
    x = af.bin_centers(lo, hi, width)
    mask = (x >= 3.00) & (x <= 3.20)
    xs = x[mask]
    cb = af.CrystalBall(1.5, 5.0, 3.0969)
    if amp is None:
        amp = 4.0e5
    bkg = af.QuadraticBackground(float(np.mean(xs)))
    mu_model = amp * cb(xs, mu, sigma) + bkg(xs, base, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    counts = rng.poisson(mu_model).astype(np.float64)
    full = np.zeros_like(x)
    full[mask] = counts
    return full, xs, mu_model, dict(amp=amp, mu=mu, sigma=sigma, base=base)


def test_poisson_data_fit_recovers_peak():
    counts, xs, mu_model, truth = _jpsi_toy()
    res = af.fit_poisson_data(counts, "jpsi", alpha=1.5, n=5.0,
                              fit_range=(3.00, 3.20), sigma_bounds=(0.001, 0.3))
    assert res.extra["objective"] == "poisson_deviance"
    assert res.converged
    d = dict(zip(res.names, res.params))
    assert d["mu"] == pytest.approx(truth["mu"], abs=3e-3)
    assert d["sigma"] == pytest.approx(truth["sigma"], rel=0.10)
    # yield close to the expected signal integral
    exp_yield = float(np.sum(truth["amp"] * af.CrystalBall(1.5, 5.0, 3.0969)(xs, truth["mu"], truth["sigma"])) * 0.0005)
    assert res.yields["signal"] == pytest.approx(exp_yield, rel=0.10)
    assert res.chi2_ndf < 3.0


def test_weighted_sim_fit_uses_sumw2():
    counts, xs, mu_model, truth = _jpsi_toy(seed=20261108, amp=1.0e5)
    rng = np.random.default_rng(20261109)
    # weighted histogram: each entry carries weight 2, so counts are even numbers
    w2_full = np.zeros_like(counts)
    w2_full[(af.bin_centers(*af.WINDOWS["jpsi"]) >= 3.00)
            & (af.bin_centers(*af.WINDOWS["jpsi"]) <= 3.20)] = 4.0 * np.maximum(mu_model, 1.0) ** 0.5
    res = af.fit_weighted_sim(counts * 2.0, w2_full, "jpsi", alpha=1.5, n=5.0,
                              fit_range=(3.00, 3.20), sigma_bounds=(0.001, 0.3))
    assert res.extra["objective"] == "pearson_chi2"
    assert res.extra["statistic"] == "pearson"
    assert np.isfinite(res.extra["weight_scale"])
    assert res.extra["weight_scale"] == pytest.approx(
        af.histogram_weight_scale(counts * 2.0, w2_full), rel=1e-12)
    assert res.converged
    d = dict(zip(res.names, res.params))
    assert d["mu"] == pytest.approx(truth["mu"], abs=6e-3)


def test_upsilon_joint_recovers_mass_and_scales_width():
    lo, hi, width = af.WINDOWS["ups"]
    x = af.bin_centers(lo, hi, width)
    mask = (x >= 9.30) & (x <= 9.60)
    xs = x[mask]
    a1, a2, a3 = 2.0e5, 5.0e4, 2.0e4
    s1 = 0.05
    m1, m2, m3 = af.MASSES["ups1s"], af.MASSES["ups2s"], af.MASSES["ups3s"]
    mu1 = 9.46
    model = (a1 * af.CrystalBall(1.5, 5.0, m1)(xs, mu1, s1)
             + a2 * af.CrystalBall(1.5, 5.0, m2)(xs, mu1 + m2 - m1, s1 * m2 / m1)
             + a3 * af.CrystalBall(1.5, 5.0, m3)(xs, mu1 + m3 - m1, s1 * m3 / m1)
             + 30.0)
    rng = np.random.default_rng(20261107)
    counts = np.zeros_like(x)
    counts[mask] = rng.poisson(model)
    res = af.fit_upsilon_joint(counts, alpha=1.5, n=5.0, fit_range=(9.30, 9.60),
                               sigma_bounds=(0.005, 0.5))
    assert res.converged
    assert res.params[3] == pytest.approx(mu1, abs=5e-3)
    assert res.params[4] == pytest.approx(s1, rel=0.10)
    assert res.extra["mass_ratios"][1] == pytest.approx(m2 / m1)
    assert res.yields["1S"] > res.yields["2S"] > res.yields["3S"]


def test_boundary_flag_reported():
    # unit-level check of the boundary detector used by every fit
    p = np.array([0.0, 5.0, 0.001])
    bounds = [(0.0, 10.0), (0.0, 10.0), (0.001, 1.0)]
    flags = af._bound_flags(p, bounds)
    assert flags["p0_at_lower"] is True
    assert flags["p2_at_lower"] is True
    assert "p0_at_upper" not in flags
    flags2 = af._bound_flags(np.array([3.0, 4.0, 0.5]), bounds)
    assert flags2 == {}


def test_unknown_region_raises():
    with pytest.raises(KeyError):
        af.fit_poisson_data(np.zeros(10), "ups3s", alpha=1.0, n=2.0)

def test_free_crystal_ball_recovers_shape_parameters():
    lo, hi, width = af.WINDOWS["jpsi"]
    x = af.bin_centers(lo, hi, width)
    mask = (x >= 2.85) & (x <= 3.35)
    xs = x[mask]
    alpha, n = 1.4, 4.0
    mu, sigma, amp, base = 3.0969, 0.035, 3.0e5, 40.0
    shape = af.CrystalBall(alpha, n, 3.0969)(xs, mu, sigma)
    mu_model = amp * shape + base
    rng = np.random.default_rng(20261107)
    counts = np.zeros_like(x)
    counts[mask] = rng.poisson(mu_model)
    sumw2 = np.zeros_like(x)
    sumw2[mask] = 4.0 * np.sqrt(np.maximum(mu_model, 1.0))
    res = af.fit_free_crystal_ball(counts * 2.0, "jpsi", sumw2=sumw2,
                                   fit_range=(2.85, 3.35),
                                   sigma_bounds=(0.005, 0.3))
    assert res.converged
    d = dict(zip(res.names, res.params))
    assert d["alpha"] == pytest.approx(alpha, rel=0.5)
    assert d["n"] == pytest.approx(n, rel=0.6)
    assert d["sigma"] == pytest.approx(sigma, rel=0.25)

def _ups_toy(seed=20261107):
    lo, hi, width = af.WINDOWS["ups"]
    x = af.bin_centers(lo, hi, width)
    mask = (x >= 9.30) & (x <= 9.60)
    xs = x[mask]
    a1, a2, a3 = 2.0e5, 5.0e4, 2.0e4
    s1, mu1 = 0.05, 9.46
    m1, m2, m3 = af.MASSES["ups1s"], af.MASSES["ups2s"], af.MASSES["ups3s"]
    model = (a1 * af.CrystalBall(1.5, 5.0, m1)(xs, mu1, s1)
             + a2 * af.CrystalBall(1.5, 5.0, m2)(xs, mu1 + m2 - m1, s1 * m2 / m1)
             + a3 * af.CrystalBall(1.5, 5.0, m3)(xs, mu1 + m3 - m1, s1 * m3 / m1)
             + 30.0)
    rng = np.random.default_rng(seed)
    counts = np.zeros_like(x)
    counts[mask] = rng.poisson(model)
    return counts, model, x, mask


def test_fit_result_exposes_objective():
    counts, model, x, mask = _ups_toy()
    res = af.fit_upsilon_joint(counts, alpha=1.5, n=5.0, fit_range=(9.30, 9.60),
                               sigma_bounds=(0.005, 0.5))
    assert np.isfinite(res.objective) and res.objective >= 0.0
    d = res.as_dict()
    assert d["objective"] == pytest.approx(res.objective)
    # Poisson path: reported chi2 is the Pearson GOF, not the deviance
    assert d["chi2"] != pytest.approx(d["objective"])


def test_weighted_ups_chi2_is_the_objective():
    counts, model, x, mask = _ups_toy()
    sumw2 = np.zeros_like(counts)
    sumw2[mask] = np.maximum(model, 1.0)
    res = af.fit_upsilon_joint(counts, alpha=1.5, n=5.0, sumw2=sumw2,
                               fit_range=(9.30, 9.60), sigma_bounds=(0.005, 0.5))
    assert res.extra["objective"] == "pearson_chi2"
    assert res.chi2 == pytest.approx(res.objective)
    assert res.ndf == int(np.count_nonzero(sumw2 > 0.0) - res.params.size)


def test_neyman_statistic_remains_available():
    counts, model, x, mask = _ups_toy()
    sumw2 = np.zeros_like(counts)
    sumw2[mask] = np.maximum(model, 1.0)
    res = af.fit_upsilon_joint(counts, alpha=1.5, n=5.0, sumw2=sumw2,
                               fit_range=(9.30, 9.60), sigma_bounds=(0.005, 0.5),
                               statistic="neyman")
    assert res.extra["objective"] == "weighted_chi2"
    assert res.chi2 == pytest.approx(res.objective)
    assert np.isnan(res.extra["weight_scale"])
    with pytest.raises(ValueError):
        af.fit_upsilon_joint(counts, alpha=1.5, n=5.0, sumw2=sumw2,
                             fit_range=(9.30, 9.60), statistic="bogus")


def test_multi_start_returns_lowest_objective():
    counts, model, x, mask = _ups_toy()
    kw = dict(alpha=1.5, n=5.0, fit_range=(9.30, 9.60), sigma_bounds=(0.005, 0.5))
    best = af.multi_start(af.fit_upsilon_joint, counts, **kw)
    singles = [af.fit_upsilon_joint(counts, sigma0=s, **kw) for s in af.SIGMA0_STARTS]
    assert best.objective <= min(r.objective for r in singles) + 1e-12
    assert best.extra["sigma0_best"] in af.SIGMA0_STARTS
    assert best.params[4] == pytest.approx(0.05, rel=0.10)
    assert best.extra["sigma0_starts"] == list(af.SIGMA0_STARTS)


def test_profile_start_beats_fixed_sigma_scan():
    counts, model, x, mask = _ups_toy()
    kw = dict(alpha=1.5, n=5.0, fit_range=(9.30, 9.60), sigma_bounds=(0.005, 0.5))
    kw_fixed = dict(kw); kw_fixed.pop("sigma_bounds")
    grid = (0.02, 0.05, 0.10)
    res = af.profile_start_upsilon(counts, sigma_grid=grid, n_refine=2, **kw)
    fixed = [af.fit_upsilon_joint(counts, sigma_bounds=(s, s), **kw_fixed) for s in grid]
    multi = af.multi_start(af.fit_upsilon_joint, counts, **kw)
    assert np.isfinite(res.objective)
    assert res.objective <= min(r.objective for r in fixed) + 1e-9
    assert res.objective <= multi.objective + 1e-9
    assert res.params[4] == pytest.approx(0.05, rel=0.15)
    assert res.extra["sigma_profile_scan_best"] in grid
    assert set(res.extra["sigma_profile_refine_seeds"]) <= set(grid)

# --------------------------------------------------------------------------- #
# T8a-r V4: Pearson statistic for weighted simulation histograms
# --------------------------------------------------------------------------- #
def test_pearson_chi2_uses_model_variance_and_weight_scale():
    counts = np.array([10.0, 0.0, 4.0, -2.0])
    sumw2 = np.array([100.0, 0.0, 100.0, 4.0])
    model = np.array([8.0, 1.0, 5.0, -0.5])
    scale = af.histogram_weight_scale(counts, sumw2)
    # r = sum(w**2)/sum(w) over populated bins = 204 / 12
    assert scale == pytest.approx(204.0 / 12.0)
    # bins with sumw2 == 0 carry no entries and drop out; negative model is
    # floored at 1e-6 * max|model| instead of dropping out
    floor = 1e-6 * 8.0
    expect = ((10.0 - 8.0) ** 2 / (scale * 8.0)
              + (4.0 - 5.0) ** 2 / (scale * 5.0)
              + (-2.0 + 0.5) ** 2 / (scale * floor))
    assert af.pearson_chi2(counts, model, scale, sumw2=sumw2) == pytest.approx(expect)
    # Neyman is the old observed-variance statistic; the two differ here
    assert af.weighted_chi2(counts, sumw2, model) > 0.0


def _z_toy(amp, bkg, seed=20261108, mu=91.19, sigma=1.2, decay=100.0):
    lo, hi, width = af.WINDOWS["z"]
    x = af.bin_centers(lo, hi, width)
    x0 = float(np.mean(x))
    voigt = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH["z"])
    model = amp * voigt(x, mu, sigma) + af.ExponentialBackground(x0)(x, bkg, decay)
    counts = np.random.default_rng(seed).poisson(model).astype(np.float64)
    return counts, mu, sigma


def test_pearson_matches_poisson_at_high_counts():
    """T8a-r V4: at 1e5 counts both estimators agree within 0.1 sigma."""
    counts, mu_true, sigma_true = _z_toy(322.0, 4.6)
    assert 9.0e4 < counts.sum() < 1.1e5
    kw = dict(background="exponential", sigma0=1.0)
    poisson = af.fit_poisson_data(counts, "z", **kw)
    pearson = af.fit_weighted_sim(counts, counts, "z", **kw)
    assert poisson.converged and pearson.converged
    assert pearson.extra["objective"] == "pearson_chi2"
    assert pearson.extra["weight_scale"] == pytest.approx(1.0, abs=5e-2)
    diffs = []
    for i in (1, 2):
        err = float(np.hypot(poisson.errors[i], pearson.errors[i]))
        assert np.isfinite(err) and err > 0.0
        diffs.append(abs(poisson.params[i] - pearson.params[i]) / err)
    # measured with seed 20261108: 0.076 (mu), 0.083 (sigma)
    assert diffs[0] < 0.1 and diffs[1] < 0.1
    assert pearson.params[2] == pytest.approx(sigma_true, rel=0.05)


def test_pearson_removes_low_count_neyman_bias():
    """At 1e4 counts the Neyman width is biased low; Pearson is closer."""
    counts, mu_true, sigma_true = _z_toy(32.2, 0.46)
    assert 8.0e3 < counts.sum() < 1.2e4
    kw = dict(background="exponential", sigma0=1.0)
    pearson = af.fit_weighted_sim(counts, counts, "z", **kw)
    neyman = af.fit_weighted_sim(counts, counts, "z", **kw, statistic="neyman")
    # measured with seed 20261108: pearson 1.105, neyman 0.956 (true 1.2)
    assert abs(pearson.params[2] - sigma_true) < abs(neyman.params[2] - sigma_true)
    assert neyman.params[2] < sigma_true
