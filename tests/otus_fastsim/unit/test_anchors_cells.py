# -*- coding: utf-8 -*-
"""Unit tests for the D48 anchor grid (T8a rule R13).

The point of these tests is the rule that pairs outside the grid are DROPPED,
never clipped to an edge (the dimuon_anchor round-7 forward-cell artefact).
"""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim.anchors import cells


def test_grid_constants_match_r13():
    assert list(cells.ETA_EDGES) == [0.0, 0.6, 1.2, 1.8, 2.4]
    assert list(cells.PT_EDGES) == [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
    assert cells.N_ETA_BINS == 4
    assert cells.N_PT_BINS == 5
    assert cells.N_CELLS == 20
    assert len(cells.ONIA_CELLS) == 12
    assert len(cells.Z_CELLS) == 8
    assert set(ipt for _, ipt in cells.ONIA_CELLS) == {1, 2, 3}
    assert set(ipt for _, ipt in cells.Z_CELLS) == {3, 4}


def test_centre_of_grid_is_valid():
    out = cells.assign(np.array([10.0]), np.array([0.3]), np.array([10.0]), np.array([-0.3]))
    assert bool(out["valid"][0])
    assert int(out["ieta"][0]) == 0
    assert int(out["ipt"][0]) == 2  # pbarT = 10 GeV -> [8, 15)
    assert int(out["cell"][0]) == cells.cell_index(0, 2)


@pytest.mark.parametrize(
    "pt1,eta1,pt2,eta2,reason",
    [
        (10.0, 0.3, 10.0, -0.3, "baseline"),
        (10.0, 2.45, 10.0, -0.3, "muon |eta| >= 2.4"),
        (3.4, 0.3, 10.0, -0.3, "muon pT <= 3.5"),
        (10.0, 0.3, 10.0, -2.45, "second muon |eta| >= 2.4"),
        (500.0, 0.3, 500.0, -0.3, "pbarT >= 200"),
        (250.0, 0.3, 250.0, -0.3, "pbarT >= 200 (both)"),
    ],
)
def test_outside_grid_is_dropped_not_clipped(pt1, eta1, pt2, eta2, reason):
    out = cells.assign(np.array([pt1]), np.array([eta1]), np.array([pt2]), np.array([eta2]))
    dropped = reason != "baseline"
    assert bool(out["valid"][0]) is (not dropped), reason
    if dropped:
        assert int(out["cell"][0]) == -1
        assert int(out["ieta"][0]) == -1
        assert int(out["ipt"][0]) == -1


def test_grid_exit_without_muon_selection():
    """Even with the muon selection off, a pbarT above the grid is dropped."""
    out = cells.assign(
        np.array([250.0]),
        np.array([0.3]),
        np.array([250.0]),
        np.array([-0.3]),
        apply_muon_selection=False,
    )
    assert not bool(out["valid"][0])
    assert int(out["cell"][0]) == -1


def test_low_pt_outside_without_muon_selection():
    out = cells.assign(
        np.array([2.0]), np.array([0.3]), np.array([2.0]), np.array([-0.3]),
        apply_muon_selection=False,
    )
    assert not bool(out["valid"][0])
    assert int(out["ipt"][0]) == -1


def test_edges_are_half_open():
    # pbarT exactly on an interior edge belongs to the upper bin.
    out = cells.assign(np.array([5.0]), np.array([0.3]), np.array([5.0]), np.array([-0.3]))
    assert int(out["ipt"][0]) == 1
    out = cells.assign(np.array([4.999]), np.array([0.3]), np.array([4.999]), np.array([-0.3]))
    assert int(out["ipt"][0]) == 0
    # abseta_bar exactly 0.6 belongs to ieta 1; 0.5999 to ieta 0.
    out = cells.assign(np.array([10.0]), np.array([0.6]), np.array([10.0]), np.array([0.6]))
    assert int(out["ieta"][0]) == 1
    out = cells.assign(np.array([10.0]), np.array([0.5999]), np.array([10.0]), np.array([0.5999]))
    assert int(out["ieta"][0]) == 0
    # abseta_bar exactly 2.4 is outside (grid closed at the top edge).
    out = cells.assign(np.array([10.0]), np.array([2.4]), np.array([10.0]), np.array([2.4]))
    assert not bool(out["valid"][0])


def test_abseta_bar_uses_absolute_value_and_mean():
    out = cells.assign(
        np.array([10.0]), np.array([-1.3]), np.array([10.0]), np.array([0.1])
    )
    assert bool(out["valid"][0])
    assert int(out["ieta"][0]) == 1  # mean(|eta|) = 0.7 -> [0.6, 1.2)
    assert abs(float(out["abseta_bar"][0]) - 0.7) < 1e-12


def test_no_spectator_rows_are_clipped():
    """A mixed batch: invalid rows must not shift the valid rows' cells."""
    rng = np.random.default_rng(20261107)
    n = 500
    pt1 = rng.uniform(1.0, 300.0, n)
    pt2 = rng.uniform(1.0, 300.0, n)
    eta1 = rng.uniform(-3.0, 3.0, n)
    eta2 = rng.uniform(-3.0, 3.0, n)
    out = cells.assign(pt1, eta1, pt2, eta2)
    pbar = 0.5 * (pt1 + pt2)
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    expect = (
        (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4)
        & (pbar < 200.0) & (abseta < 2.4) & (pbar >= 3.5)
    )
    assert np.array_equal(out["valid"], expect)
    assert np.all(out["cell"][~expect] == -1)
    # every valid row's flat cell decodes back to its (ieta, ipt)
    for i in np.flatnonzero(expect):
        ieta, ipt = cells.cell_from_index(int(out["cell"][i]))
        assert (ieta, ipt) == (int(out["ieta"][i]), int(out["ipt"][i]))


def test_count_in_cells_separates_valid_from_outside():
    out = cells.assign(
        np.array([10.0, 250.0]), np.array([0.3, 0.3]), np.array([10.0, 250.0]), np.array([-0.3, -0.3])
    )
    cnt = cells.count_in_cells(out, "onia")
    assert cnt["n_valid"] == 1
    assert cnt["n_outside"] == 1
    assert cnt["cells"]["e0_p2"] == 1


def test_cell_label_round_trip():
    for ieta in range(cells.N_ETA_BINS):
        for ipt in range(cells.N_PT_BINS):
            idx = cells.cell_index(ieta, ipt)
            assert cells.cell_from_index(idx) == (ieta, ipt)
            assert cells.cell_label(ieta, ipt) == "e%d_p%d" % (ieta, ipt)


def test_cell_index_rejects_out_of_range():
    with pytest.raises(ValueError):
        cells.cell_index(4, 0)
    with pytest.raises(ValueError):
        cells.cell_index(0, 5)
    with pytest.raises(ValueError):
        cells.cells_for("zprime")
