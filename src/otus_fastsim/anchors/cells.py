# -*- coding: utf-8 -*-
"""Anchor cell grid (T8a rule R13, PLAN D48).

The grid is defined once here and used by both data and simulation.  Cells are
indexed by two integers:

* ``ieta``: bin of the mean absolute pseudorapidity of the two muons,
  edges ``ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]`` (4 bins, 0-3);
* ``ipt``: bin of the mean pT of the two muons,
  edges ``PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]`` (5 bins, 0-4).

Before binning, every muon must satisfy pT > 3.5 GeV and |eta| < 2.4.  Pairs
that fall outside the grid (either muon fails the per-muon selection, or the
pair mean lands outside the edges) are **dropped**, never clipped to an edge
(cf. the dimuon_anchor round-7 artefact documented in
``docs/UPSTREAM_dimuon_anchor_round7_2026-11-07.md``).

Anchor cells (R13):

* onia: ieta 0-3 x ipt 1-3 -> 12 cells (pbarT 5-40 GeV; D42 drops the
  40-200 GeV row);
* Z: ieta 0-3 x ipt 3-4 -> 8 cells (pbarT 15-200 GeV).

Binning is half-open, ``[lo, hi)``, and the grid is closed at the top:
pbarT >= 200 GeV is outside.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "ETA_EDGES",
    "PT_EDGES",
    "MUON_PT_MIN",
    "MUON_ABS_ETA_MAX",
    "N_ETA_BINS",
    "N_PT_BINS",
    "N_CELLS",
    "ONIA_CELLS",
    "Z_CELLS",
    "assign",
    "cell_index",
    "cell_from_index",
    "cell_label",
    "cells_for",
    "count_in_cells",
    "describe_grid",
]

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4], dtype=np.float64)
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0], dtype=np.float64)

MUON_PT_MIN = float(PT_EDGES[0])
MUON_ABS_ETA_MAX = float(ETA_EDGES[-1])

N_ETA_BINS = int(ETA_EDGES.size - 1)
N_PT_BINS = int(PT_EDGES.size - 1)
N_CELLS = N_ETA_BINS * N_PT_BINS

#: (ieta, ipt) tuples of the 12 onia anchor cells, in ieta-major order.
ONIA_CELLS: tuple[tuple[int, int], ...] = tuple(
    (ieta, ipt) for ieta in range(N_ETA_BINS) for ipt in (1, 2, 3)
)
#: (ieta, ipt) tuples of the 8 Z anchor cells, in ieta-major order.
Z_CELLS: tuple[tuple[int, int], ...] = tuple(
    (ieta, ipt) for ieta in range(N_ETA_BINS) for ipt in (3, 4)
)


def _bin(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Half-open bin index; -1 outside [edges[0], edges[-1])."""
    values = np.asarray(values, dtype=np.float64)
    idx = np.searchsorted(edges, values, side="right") - 1
    return np.where((values >= edges[0]) & (values < edges[-1]), idx, -1)


def assign(
    pt1: Any,
    eta1: Any,
    pt2: Any,
    eta2: Any,
    *,
    apply_muon_selection: bool = True,
) -> dict[str, np.ndarray]:
    """Bin pairs on the D48 grid.

    Parameters
    ----------
    pt1, eta1, pt2, eta2:
        Per-muon kinematics (broadcast to a common shape), GeV and radians.
    apply_muon_selection:
        When true (the production setting, R13) each muon must satisfy
        ``pt > 3.5`` and ``|eta| < 2.4`` before binning.  Set it to false only
        for diagnostics that deliberately test the pure grid edges; the returned
        ``valid`` mask always marks grid-exit pairs.

    Returns
    -------
    dict with arrays of the common shape:

    ``pbar_t`` (mean pT), ``abseta_bar`` (mean |eta|), ``ieta``, ``ipt``
    (>= 0 where valid, -1 elsewhere), ``valid`` (bool), ``cell``
    (flat index ieta * N_PT_BINS + ipt, -1 where invalid).
    """
    pt1 = np.asarray(pt1, dtype=np.float64)
    eta1 = np.asarray(eta1, dtype=np.float64)
    pt2 = np.asarray(pt2, dtype=np.float64)
    eta2 = np.asarray(eta2, dtype=np.float64)
    pt1, eta1, pt2, eta2 = np.broadcast_arrays(pt1, eta1, pt2, eta2)

    pbar_t = 0.5 * (pt1 + pt2)
    abseta_bar = 0.5 * (np.abs(eta1) + np.abs(eta2))

    muon_ok = np.ones(pt1.shape, dtype=bool)
    if apply_muon_selection:
        muon_ok = (
            (pt1 > MUON_PT_MIN)
            & (pt2 > MUON_PT_MIN)
            & (np.abs(eta1) < MUON_ABS_ETA_MAX)
            & (np.abs(eta2) < MUON_ABS_ETA_MAX)
        )

    ieta = _bin(abseta_bar, ETA_EDGES)
    ipt = _bin(pbar_t, PT_EDGES)
    valid = muon_ok & (ieta >= 0) & (ipt >= 0)
    cell = np.where(valid, ieta * N_PT_BINS + ipt, -1)
    return {
        "pbar_t": pbar_t,
        "abseta_bar": abseta_bar,
        "ieta": np.where(valid, ieta, -1),
        "ipt": np.where(valid, ipt, -1),
        "valid": valid,
        "cell": cell,
    }


def cell_index(ieta: int, ipt: int) -> int:
    """Flat index of one (ieta, ipt) cell."""
    ieta = int(ieta)
    ipt = int(ipt)
    if not (0 <= ieta < N_ETA_BINS):
        raise ValueError(f"ieta must be in [0, {N_ETA_BINS}), got {ieta}")
    if not (0 <= ipt < N_PT_BINS):
        raise ValueError(f"ipt must be in [0, {N_PT_BINS}), got {ipt}")
    return ieta * N_PT_BINS + ipt


def cell_from_index(cell: int) -> tuple[int, int]:
    """(ieta, ipt) of a flat cell index."""
    cell = int(cell)
    if not (0 <= cell < N_CELLS):
        raise ValueError(f"cell must be in [0, {N_CELLS}), got {cell}")
    return divmod(cell, N_PT_BINS)


def cell_label(ieta: int, ipt: int) -> str:
    """Stable human-readable cell label, e.g. ``e1_p2``."""
    return "e%d_p%d" % (int(ieta), int(ipt))


def cells_for(region: str) -> tuple[tuple[int, int], ...]:
    """Anchor cell list for a region: ``"onia"`` or ``"z"``."""
    key = str(region).strip().lower()
    if key == "onia":
        return ONIA_CELLS
    if key == "z":
        return Z_CELLS
    raise ValueError(f"unknown anchor region {region!r}; expected 'onia' or 'z'")


def count_in_cells(assigned: Mapping[str, np.ndarray], region: str) -> dict[str, Any]:
    """Per-cell counts of an ``assign`` result, restricted to a region.

    Returns ``{"cells": {label: n}, "n_valid": int, "n_outside": int,
    "region": str}`` where ``n_valid`` counts only the region's cells.
    """
    cell = np.asarray(assigned["cell"], dtype=np.int64)
    valid = np.asarray(assigned["valid"], dtype=bool)
    wanted = {cell_index(i, j) for i, j in cells_for(region)}
    counts = {cell_label(*cell_from_index(c)): 0 for c in sorted(wanted)}
    for c in np.unique(cell[valid]):
        if int(c) in wanted:
            counts[cell_label(*cell_from_index(int(c)))] = int(np.count_nonzero(cell == c))
    return {
        "region": str(region),
        "cells": counts,
        "n_valid": int(sum(counts.values())),
        "n_outside": int(np.count_nonzero(~valid)),
    }


def describe_grid() -> dict[str, Any]:
    """Machine-readable grid summary for manifests and verify JSON."""
    return {
        "eta_edges": [float(v) for v in ETA_EDGES],
        "pt_edges": [float(v) for v in PT_EDGES],
        "n_eta_bins": N_ETA_BINS,
        "n_pt_bins": N_PT_BINS,
        "n_cells": N_CELLS,
        "muon_pt_min": MUON_PT_MIN,
        "muon_abs_eta_max": MUON_ABS_ETA_MAX,
        "binning": "half-open [lo, hi); grid closes at 200 GeV, outside pairs are dropped",
        "onia_cells": [list(c) for c in ONIA_CELLS],
        "z_cells": [list(c) for c in Z_CELLS],
        "rule": "T8a R13 / PLAN D48",
    }
