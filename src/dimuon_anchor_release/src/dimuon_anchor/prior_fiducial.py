"""Acceptance and cell-grid treatment shared by the prior chain.

The data chain applies the single-muon acceptance in code/make_pairs.py and
then clamps every pair into the 20-cell anchor grid.  Previously the prior
chain did neither: generator pairs outside |eta| < 2.4 or pT > 3.5 were kept,
and pairs beyond the cell grid were folded into the edge cells.  This module
holds the two pieces so the prior-side fix and the data-side behaviour cannot
drift apart.

Defaults are the old (clamping, no acceptance) behaviour.  The drop modes are
opt-in and are only used for the prior chain.
"""
from __future__ import annotations

import numpy as np

from dimuon_anchor.make_pairs import ETA_MAX, PT_MIN

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1


def fiducial_mask(pt1, eta1, pt2, eta2):
    """Exactly the single-muon selection of make_pairs.py line 116."""
    pt1 = np.asarray(pt1)
    eta1 = np.asarray(eta1)
    pt2 = np.asarray(pt2)
    eta2 = np.asarray(eta2)
    return ((pt1 > PT_MIN) & (np.abs(eta1) < ETA_MAX) &
            (pt2 > PT_MIN) & (np.abs(eta2) < ETA_MAX))


def cell_index(abseta, apt, mode="clamp"):
    """Pair -> (ieta, ipt); mode='drop' marks out-of-grid entries with -1."""
    abseta = np.asarray(abseta, dtype=np.float64)
    apt = np.asarray(apt, dtype=np.float64)
    ie = np.searchsorted(ETA_EDGES, abseta, side="right") - 1
    ip = np.searchsorted(PT_EDGES, apt, side="right") - 1
    if mode == "clamp":
        return np.clip(ie, 0, N_ETA - 1), np.clip(ip, 0, N_PT - 1)
    if mode != "drop":
        raise ValueError(f"unknown cell mode: {mode}")
    # ETA_EDGES[-1] is the open upper edge of the last cell; PT_EDGES[0] and
    # PT_EDGES[-1] are the lower and open upper edges of the pT range.
    out = ((abseta >= ETA_EDGES[-1]) | (apt < PT_EDGES[0]) |
           (apt >= PT_EDGES[-1]) | (abseta < 0.0))
    ie = np.where(out, -1, np.clip(ie, 0, N_ETA - 1))
    ip = np.where(out, -1, np.clip(ip, 0, N_PT - 1))
    return ie, ip


def build_rw_grid(data_pt, mode="legacy", legacy_max=30.0):
    """Reweighting grid in pair pT.

    legacy: uniform 1 GeV bins from 0 to legacy_max (the delivered choice).
    wide:   1 GeV bins below 30 GeV, then doubling widths, ending at the
            99.9th percentile of the data pair pT (or 30 GeV, whichever is
            larger).  The last bin is deliberately open-ended.
    """
    data_pt = np.asarray(data_pt, dtype=np.float64)
    if mode == "legacy":
        return np.linspace(0.0, float(legacy_max), int(round(legacy_max)) + 1)
    if mode != "wide":
        raise ValueError(f"unknown rw grid: {mode}")
    top = max(30.0, float(np.quantile(data_pt, 0.999)))
    edges = list(np.arange(0.0, 30.0 + 1e-9, 1.0))
    width = 2.0
    while edges[-1] < top:
        edges.append(edges[-1] + width)
        if len(edges) % 4 == 0:
            width *= 2.0
    return np.asarray(edges, dtype=np.float64)


def validate_sim_out_of_grid(truth_source, sim_out_of_grid):
    """A data truth cannot be asked to drop simulated out-of-grid pairs."""
    if sim_out_of_grid == "drop" and truth_source not in ("prior", "prior_rw"):
        raise SystemExit(
            "--sim-out-of-grid drop is only defined for generator truth "
            f"(--truth-source prior or prior_rw); got {truth_source}. "
            "The data-truth binning is fixed by the delivered chain.")
