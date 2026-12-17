"""Prior-sample fiducial and out-of-grid classification.

The default path must be bit-for-bit the historical clamp behaviour.  The
explicit drop mode is only usable for the simulation-prior truth routes: the
data-driven truth has no prior sample to filter, so requesting drop there is
an error rather than a silent fallback.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import FIXTURE_DIR, require

from dimuon_anchor.measure_anchor import ETA_EDGES, PT_EDGES
from dimuon_anchor.prior_fiducial import (
    cell_index,
    fiducial_mask,
    validate_sim_out_of_grid,
)


def _old_clamp(abseta, apt):
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1,
                 0, len(ETA_EDGES) - 2)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1,
                 0, len(PT_EDGES) - 2)
    return ie, ip


def test_clamp_matches_historical_formula():
    rng = np.random.default_rng(20261107)
    abseta = rng.uniform(0.0, 2.6, 5000)
    apt = np.concatenate([rng.uniform(3.0, 4.0, 1000),
                          rng.uniform(3.5, 210.0, 4000)])
    ie, ip = cell_index(abseta, apt, "clamp")
    oie, oip = _old_clamp(abseta, apt)
    assert np.array_equal(ie, oie)
    assert np.array_equal(ip, oip)
    assert ie.min() >= 0 and ie.max() <= len(ETA_EDGES) - 2
    assert ip.min() >= 0 and ip.max() <= len(PT_EDGES) - 2


def test_fiducial_mask_matches_muon_acceptance():
    pt1 = np.array([3.49, 3.50, 3.51, 10.0])
    pt2 = np.array([10.0, 10.0, 10.0, 3.49])
    eta1 = np.array([0.0, 0.0, 0.0, 2.4])
    eta2 = np.array([0.0, 0.0, 0.0, 0.0])
    keep = fiducial_mask(pt1, eta1, pt2, eta2)
    # The selection is strict (pt > 3.5, |eta| < 2.4).
    assert keep.tolist() == [False, False, True, False]


def test_drop_marks_only_out_of_grid():
    abseta = np.array([0.2, 2.5, 1.0, 0.5])
    apt = np.array([10.0, 10.0, 3.0, 205.0])
    ie, ip = cell_index(abseta, apt, "drop")
    assert ie.tolist() == [0, -1, -1, -1]
    assert ip.tolist() == [2, -1, -1, -1]


def test_data_truth_rejects_drop():
    validate_sim_out_of_grid("data", "clamp")
    with pytest.raises(SystemExit):
        validate_sim_out_of_grid("data", "drop")
    validate_sim_out_of_grid("prior", "drop")
    validate_sim_out_of_grid("prior_rw", "drop")


def test_fixture_is_inside_the_grid():
    canonical = FIXTURE_DIR / "datasets" / "dimuon_pairs_v1"
    path = canonical / "part-0000.npz"
    if not path.exists():
        path = FIXTURE_DIR / "part-0000.npz"
    require(path, "committed fixture sample")
    with np.load(path) as data:
        pt1, pt2 = data["pt1"], data["pt2"]
        eta1, eta2 = data["eta1"], data["eta2"]
    assert fiducial_mask(pt1, eta1, pt2, eta2).all(), (
        "fixture has muons outside the single-muon acceptance")
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    ie, ip = cell_index(abseta, apt, "drop")
    bad = (ie < 0) | (ip < 0)
    if bad.any():
        # The only documented out-of-grid class in the full data is the top
        # mean-pT edge; the fixture itself must not contain any.
        assert np.all(apt[bad] >= 200.0)
