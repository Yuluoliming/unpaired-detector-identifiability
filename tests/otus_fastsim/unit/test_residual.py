# -*- coding: utf-8 -*-
"""Residual definition and its inverse map."""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim import residual as R


def test_r_k_definition():
    pt_gen = np.array([5.0, 40.0])
    pt_reco = np.array([5.2, 39.0])
    assert R.r_k(pt_gen, pt_reco) == pytest.approx(pt_gen / pt_reco - 1.0)


def test_round_trip_residuals():
    pt_gen = np.array([5.0, 20.0, 120.0])
    eta_gen = np.array([0.2, -1.0, 2.0])
    phi_gen = np.array([0.0, 3.0, -3.0])
    rk = np.array([0.01, -0.05, 0.2])
    de = np.array([0.001, -0.002, 0.003])
    dp = np.array([0.0005, -0.001, 0.002])

    reco = R.reco_from_residuals(pt_gen, eta_gen, phi_gen, rk, de, dp)
    back = R.residuals(pt_gen, eta_gen, phi_gen, reco["pt_reco"], reco["eta_reco"], reco["phi_reco"])

    assert back["r_k"] == pytest.approx(rk, rel=1e-12, abs=1e-12)
    assert back["d_eta"] == pytest.approx(de, abs=1e-12)
    assert back["d_phi"] == pytest.approx(dp, abs=1e-12)


def test_inverse_map_values():
    reco = R.reco_from_residuals(10.0, 0.5, 1.0, np.array([0.0]), np.array([0.0]), np.array([0.0]))
    assert reco["pt_reco"][0] == pytest.approx(10.0)
    assert reco["eta_reco"][0] == pytest.approx(0.5)
    assert reco["phi_reco"][0] == pytest.approx(1.0)
    reco = R.reco_from_residuals(10.0, 0.5, 1.0, np.array([0.25]), np.array([0.1]), np.array([0.2]))
    assert reco["pt_reco"][0] == pytest.approx(8.0)
    assert reco["eta_reco"][0] == pytest.approx(0.6)
    assert reco["phi_reco"][0] == pytest.approx(1.2)


def test_invalid_convention():
    assert R.INVALID_R_K_MAX == -1.0
    rk = np.array([-1.0, -1.5, -0.999])
    assert R.invalid_r_k(rk).tolist() == [True, True, False]
    reco = R.reco_from_residuals(
        np.array([10.0, 10.0, 10.0]), np.zeros(3), np.zeros(3), rk, np.zeros(3), np.zeros(3)
    )
    assert reco["pt_reco"][:2].tolist() == [0.0, 0.0]
    assert np.all(np.isfinite(reco["pt_reco"]))
    assert reco["pt_reco"][2] == pytest.approx(10.0 / 0.001, rel=1e-12)


def test_d_phi_is_folded():
    assert R.d_phi(0.0, 3.0 * np.pi) == pytest.approx(np.pi)
    assert R.d_phi(0.0, -3.0 * np.pi) == pytest.approx(np.pi)
    assert R.d_phi(3.0, -3.0) == pytest.approx(2.0 * np.pi - 6.0, abs=1e-12)
