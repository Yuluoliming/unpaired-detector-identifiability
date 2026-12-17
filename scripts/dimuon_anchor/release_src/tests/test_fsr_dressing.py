"""Unit tests for the final-state-radiation dressing step.

The dressing must be a strict no-op when the radiation kernel is the point mass
at x = 1 (the delivered chain without FSR), and for x < 1 it must lower the
dimuon mass while leaving the pair velocity unchanged (the photons carry the
missing momentum, so the dimuon system is not re-boosted).
"""
from __future__ import annotations

import numpy as np
import pytest

from dimuon_anchor import fsr
from dimuon_anchor.physics import rebuild_at_mass_4vec

M_JPSI = 3.0969


def _pair():
    pt1 = np.array([10.0, 6.0])
    eta1 = np.array([0.0, 1.2])
    phi1 = np.array([0.0, 2.0])
    pt2 = np.array([15.0, 5.0])
    eta2 = np.array([1.0, -2.0])
    phi2 = np.array([1.0, 0.0])
    return rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, M_JPSI)


def _close(a, b, tol=1e-12):
    return all(np.allclose(a[k], b[k], atol=tol, rtol=0) for k in a)


def test_unit_kernel_is_bit_identical():
    mu1, mu2 = _pair()
    out1, out2 = fsr.dress_pair(mu1, mu2, np.ones(2), np.ones(2))
    for key in mu1:
        assert np.array_equal(mu1[key], out1[key])
        assert np.array_equal(mu2[key], out2[key])


def test_radiation_lowers_mass_and_keeps_velocity():
    mu1, mu2 = _pair()
    beta0, gamma0 = fsr._pair_velocity(mu1, mu2)
    m0 = fsr.pair_mass(mu1, mu2)
    x = np.full(2, 0.9)
    out1, out2 = fsr.dress_pair(mu1, mu2, x, x, same_x=True)
    m1 = fsr.pair_mass(out1, out2)
    assert np.all(m1 < m0)
    # Scaling the momentum by x leaves the muon rest mass in the energy, so the
    # pair mass falls slightly less than the naive factor x.
    assert np.all(m1 > 0.9 * m0)
    assert np.all(m1 < 0.95 * m0)
    beta1, gamma1 = fsr._pair_velocity(out1, out2)
    assert np.allclose(beta1, beta0, atol=1e-12, rtol=0)
    assert np.allclose(gamma1, gamma0, atol=1e-12, rtol=0)


def test_independent_radiation_keeps_events_finite():
    mu1, mu2 = _pair()
    out1, out2 = fsr.dress_pair(mu1, mu2, np.array([0.9, 1.0]),
                                np.array([1.0, 0.8]))
    m = fsr.pair_mass(out1, out2)
    assert np.all(np.isfinite(m))
    assert np.all(m > 0)


def test_kernel_sampler_reproduces_quantiles():
    # A two-point kernel puts 50% of the mass below the median, so the sampled
    # inverse CDF must bracket the unit point.
    kernel = {"constant_one": {"quantile_grid": [0.0, 1.0], "x": [1.0, 1.0]},
              "regions": {"jpsi": {"quantile_grid": [0.0, 0.5, 1.0],
                                   "x": [0.9, 1.0, 1.0]}}}
    rng = np.random.default_rng(7)
    x = fsr.sample_x(kernel, "jpsi", 50_000, rng)
    assert x.min() >= 0.9 - 1e-12
    assert x.max() <= 1.0 + 1e-12
    assert abs(np.mean(x < 1.0) - 0.5) < 0.01
