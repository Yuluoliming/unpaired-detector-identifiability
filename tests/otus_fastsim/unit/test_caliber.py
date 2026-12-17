# -*- coding: utf-8 -*-
"""Unit tests for the single-source-of-truth caliber definitions (T7b S1)."""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim import caliber


def test_caliber_ids_and_default():
    assert caliber.caliber_ids() == ("A", "B", "Aprime", "Bprime")
    assert caliber.DEFAULT_CALIBER == "Bprime"
    assert caliber.DR_MAX_PRIME == 0.01


@pytest.mark.parametrize(
    "name, expected",
    [
        ("A", "A"),
        ("a", "A"),
        ("B", "B"),
        ("Aprime", "Aprime"),
        ("A'", "Aprime"),
        ("A_PRIME", "Aprime"),
        ("a prime", "Aprime"),
        ("Bprime", "Bprime"),
        ("B'", "Bprime"),
        (" B_PRIME ", "Bprime"),
        ("bPrimE", "Bprime"),
    ],
)
def test_normalise_accepts_spellings(name, expected):
    assert caliber.normalise(name) == expected


@pytest.mark.parametrize("name", ["", "C", "B2", "B''", "prime"])
def test_normalise_rejects_unknown(name):
    with pytest.raises(ValueError):
        caliber.normalise(name)


def test_normalise_rejects_non_string():
    with pytest.raises(TypeError):
        caliber.normalise(1)  # type: ignore[arg-type]


def test_mask_a_and_b_ignore_dr():
    dR = np.array([0.001, 0.02, np.nan, 0.5], dtype=np.float32)
    pass_dxy = np.array([1, 0, 1, 1], dtype=np.uint8)
    assert caliber.mask("A", dR=dR, pass_dxy=pass_dxy).tolist() == [True, True, True, True]
    assert caliber.mask("B", dR=dR, pass_dxy=pass_dxy).tolist() == [True, False, True, True]


def test_mask_prime_applies_dr_threshold():
    dR = np.array([0.0, 0.0099, 0.01, 0.0101, np.nan], dtype=np.float32)
    pass_dxy = np.ones(5, dtype=np.uint8)
    # float32(0.01) == 0.00999999977648258 in float64, which is strictly below 0.01
    assert caliber.mask("Aprime", dR=dR).tolist() == [True, True, True, False, False]
    assert caliber.mask("Bprime", dR=dR, pass_dxy=pass_dxy).tolist() == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert caliber.mask("Bprime", dR=dR, pass_dxy=np.array([1, 1, 1, 1, 0])).tolist() == [
        True,
        True,
        True,
        False,
        False,
    ]


def test_mask_requires_columns_for_prime():
    pass_dxy = np.ones(3, dtype=np.uint8)
    with pytest.raises(ValueError, match="dR"):
        caliber.mask("Aprime", pass_dxy=pass_dxy)
    with pytest.raises(ValueError, match="pass_dxy"):
        caliber.mask("Bprime", dR=np.zeros(3))


def test_mask_from_mapping_uses_data_columns():
    data = {
        "event": np.arange(4),
        "dR": np.array([0.001, 0.02, 0.005, 0.5], dtype=np.float32),
        "pass_dxy": np.array([1, 1, 0, 1], dtype=np.uint8),
    }
    assert caliber.mask_from_mapping(data, "Bprime").tolist() == [True, False, False, False]
    assert caliber.mask_from_mapping(data, "Aprime").tolist() == [True, False, True, False]
    assert caliber.mask_from_mapping(data, "B").tolist() == [True, True, False, True]


def test_mask_from_mapping_missing_column():
    data = {"event": np.arange(3), "dR": np.zeros(3, dtype=np.float32)}
    with pytest.raises(KeyError, match="pass_dxy"):
        caliber.mask_from_mapping(data, "Bprime")


def test_mask_length_mismatch():
    with pytest.raises(ValueError, match="lengths differ"):
        caliber.mask("A", dR=np.zeros(3), pass_dxy=np.zeros(4))


def test_n_removed_by_prime():
    dR = np.array([0.001, 0.02, 0.005, 0.5], dtype=np.float32)
    pass_dxy = np.array([1, 1, 0, 1], dtype=np.uint8)
    counts = caliber.n_removed_by_prime(dR=dR, pass_dxy=pass_dxy, base_caliber="B")
    assert counts == {
        "base_caliber": "B",
        "prime_caliber": "Bprime",
        "n_base": 3,
        "n_prime": 1,
        "n_removed": 2,
    }
    with pytest.raises(ValueError):
        caliber.n_removed_by_prime(dR=dR, pass_dxy=pass_dxy, base_caliber="Bprime")


def test_describe_records_comparison():
    spec = caliber.describe("B'")
    assert spec["id"] == "Bprime"
    assert spec["dR_max"] == 0.01
    assert spec["pass_dxy"] is True
    assert "dR < 0.01" in spec["mask_rule"]
    assert spec["dR_comparison"] == "float64(dR) < 0.01"
    assert caliber.describe("B")["dR_comparison"] is None
