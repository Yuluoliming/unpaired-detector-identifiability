# -*- coding: utf-8 -*-
"""Unit tests for the U5 peak/sideband embedding selection."""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim.truth import embed
from otus_fastsim.truth.rebuild import MASSES


def test_sideband_weights_from_window_widths():
    assert embed.SPECS["jpsi"].sideband_weight() == pytest.approx(-1.0)
    assert embed.SPECS["psi2s"].sideband_weight() == pytest.approx(-1.0)
    assert embed.SPECS["ups1s"].sideband_weight() == pytest.approx(-4.0 / 3.0)
    assert embed.SPECS["z"].sideband_weight() == 0.0
    # variation windows: peak 4 sigma, sidebands 6 sigma total
    assert embed.VARIANT_SPECS["jpsi"].sideband_weight() == pytest.approx(-2.0 / 3.0)
    assert embed.VARIANT_SPECS["ups1s"].sideband_weight() == pytest.approx(-5.0 / 3.0)


def test_classify_jpsi_nominal_windows():
    mass = MASSES["jpsi"]
    sigma = 0.025
    m = np.array([mass, mass - 2 * sigma, mass - 6 * sigma,
                  mass + 6 * sigma, mass - 4 * sigma, mass + 20 * sigma])
    out = embed.classify(m, "jpsi", sigma)
    assert out["in_peak"].tolist() == [True, True, False, False, False, False]
    assert out["in_sideband"].tolist() == [False, False, True, True, False, False]
    assert out["sideband_weight"] == pytest.approx(-1.0)


def test_classify_jpsi_variation_windows():
    mass = MASSES["jpsi"]
    sigma = 0.025
    m = np.array([mass + 1.5 * sigma, mass + 2.5 * sigma,
                  mass + 4.5 * sigma, mass + 6.5 * sigma])
    out = embed.classify(m, "jpsi", sigma, variant="variation")
    assert out["in_peak"].tolist() == [True, False, False, False]
    assert out["in_sideband"].tolist() == [False, False, True, True]


def test_classify_upsilon_low_side_only():
    mass = MASSES["ups1s"]
    sigma = 0.1
    m = np.array([mass + 6 * sigma, mass - 6 * sigma, mass + 1.5 * sigma])
    out = embed.classify(m, "ups1s", sigma)
    assert out["in_sideband"].tolist() == [False, True, False]
    assert out["in_peak"].tolist() == [False, False, True]
    assert out["sideband_weight"] == pytest.approx(-4.0 / 3.0)


def test_classify_z_fixed_peak_no_sideband():
    m = np.array([80.0, 81.0, 95.0, 101.0, 105.0])
    out = embed.classify(m, "z", 1.0)
    assert out["in_peak"].tolist() == [False, True, True, False, False]
    assert not out["in_sideband"].any()
    assert out["sideband_weight"] == 0.0
    out2 = embed.classify(np.array([87.0, 95.0, 97.0]), "z", 1.0, variant="variation")
    assert out2["in_peak"].tolist() == [True, True, False]


def test_classify_rejects_unknown_region_and_variant():
    with pytest.raises(KeyError):
        embed.classify(np.array([3.0]), "phi", 0.01)
    with pytest.raises(ValueError):
        embed.classify(np.array([3.0]), "jpsi", 0.01, variant="other")


def test_select_deterministic_keeps_smallest_keys():
    keys = np.array([50, 10, 30, 20, 40])
    idx = np.arange(5)
    kept = embed.select_deterministic(idx, keys, n_max=3)
    assert sorted(kept.tolist()) == [1, 2, 3]  # keys 10, 20, 30
    assert sorted(embed.select_deterministic(idx, keys, n_max=10).tolist()) == [0, 1, 2, 3, 4]
    # independent of the input order
    order = np.array([4, 2, 0, 3, 1])
    kept2 = embed.select_deterministic(idx[order], keys[order], n_max=3)
    assert sorted(kept2.tolist()) == [1, 2, 3]


def test_scale_sideband_weights():
    assert embed.scale_sideband_weights(10, 40) == pytest.approx(0.25)
    assert embed.scale_sideband_weights(0, 40) == 0.0
    assert embed.scale_sideband_weights(0, 0) == 0.0
    with pytest.raises(ValueError):
        embed.scale_sideband_weights(41, 40)