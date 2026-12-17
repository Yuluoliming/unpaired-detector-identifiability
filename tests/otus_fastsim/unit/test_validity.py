# -*- coding: utf-8 -*-
"""The io_v1 flag byte: one bit per applicability condition."""
from __future__ import annotations

import numpy as np

from otus_fastsim import validity as V


def test_bit_values():
    assert V.bit_values() == {
        "pt_below_min": 1,
        "pt_above_max": 2,
        "eta_outside": 4,
        "invalid": 8,
    }
    assert V.N_BITS == 4


def test_each_bit_triggerable():
    cases = [
        (np.array([3.0]), np.array([0.0]), 1),
        (np.array([201.0]), np.array([0.0]), 2),
        (np.array([10.0]), np.array([2.4]), 4),
        (np.array([10.0]), np.array([0.0]), 8),
    ]
    for pt, eta, bit in cases:
        kwargs = {"r_k": np.array([-1.0])} if bit == 8 else {}
        flags = V.compute_flags(pt, eta, **kwargs)
        assert int(flags[0]) == bit
        assert V.describe(flags)[0] == [V.EXPECTED_NAMES[b] for b in range(4) if bit & (1 << b)]


def test_combination_of_bits():
    flags = V.compute_flags(np.array([250.0]), np.array([3.0]))
    assert int(flags[0]) == (2 | 4)
    assert V.describe(flags)[0] == ["pt_above_max", "eta_outside"]


def test_valid_region_has_zero_flags():
    flags = V.compute_flags(np.array([3.5, 40.0, 200.0]), np.array([0.0, 1.5, -2.399]))
    assert flags.tolist() == [0, 0, 0]


def test_boundaries():
    assert int(V.compute_flags([3.4999], [0.0])[0]) == 1
    assert int(V.compute_flags([200.0001], [0.0])[0]) == 2
    assert int(V.compute_flags([10.0], [-2.4])[0]) == 4


def test_invalid_argument():
    flags = V.compute_flags(np.array([10.0]), np.array([0.0]), invalid=np.array([True]))
    assert int(flags[0]) == 8
    flags = V.compute_flags(np.array([10.0]), np.array([0.0]), r_k=np.array([np.nan]))
    assert int(flags[0]) == 8
    flags = V.compute_flags(np.array([10.0]), np.array([0.0]), r_k=np.array([-1.5]))
    assert int(flags[0]) == 8


def test_within_validity_mask():
    mask = V.is_within_validity(np.array([3.4, 3.5, 200.0, 200.1]), np.array([0.0, 0.0, 0.0, 0.0]))
    assert mask.tolist() == [False, True, True, False]
    mask = V.is_within_validity(np.array([10.0, 10.0]), np.array([2.3999, 2.4]))
    assert mask.tolist() == [True, False]
