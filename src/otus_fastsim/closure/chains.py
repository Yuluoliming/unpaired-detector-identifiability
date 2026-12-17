# -*- coding: utf-8 -*-
"""Histogram accumulators for the T8a closure chains (U6).

A chain turns a per-event pair sample into per-cell mass histograms.  The
accumulator keeps, for every accepted reco copy, its cell, mass bin and parent
event index, so an event-level bootstrap (multinomial multiplicities) becomes
one weighted bincount per bootstrap and can be applied identically to the O and
E chains (task book U6: synchronous resampling).
"""
from __future__ import annotations

import numpy as np

from ..anchors import cells as cellgrid
from .pseudo import acceptance_mask, iter_b0_copies
from ..truth.rebuild import mass_of, muons_from_kinematics

__all__ = [
    "CELL_REGIONS",
    "ChainAccumulator",
    "cell_labels",
    "run_b0_chain",
    "window_edges",
]

CELL_REGIONS = ("jpsi", "psi2s", "ups", "z")


def window_edges(region: str) -> np.ndarray:
    """Fit-window bin edges for one resonance (T4c section 2.1 bin widths)."""
    from ..anchors.fit import WINDOWS

    lo, hi, width = WINDOWS[region]
    n = int(round((hi - lo) / width))
    return lo + width * np.arange(n + 1, dtype=np.float64)


def mass_from_kin(pt1, eta1, phi1, pt2, eta2, phi2):
    """Invariant mass of two muons given their kinematics."""
    mu1 = muons_from_kinematics(pt1, eta1, phi1)
    mu2 = muons_from_kinematics(pt2, eta2, phi2)
    return mass_of({k: mu1[k] + mu2[k] for k in ("px", "py", "pz", "e")})


def cell_labels(pt1, eta1, pt2, eta2):
    """D48 grid label per pair; -1 for pairs outside the grid (dropped)."""
    g = cellgrid.assign(pt1, eta1, pt2, eta2)
    return np.where(g["valid"], g["cell"], -1)


class ChainAccumulator:
    """Collects (cell, bin, event, weight) entries for one chain and region."""

    def __init__(self, region: str, n_cells: int = 20):
        if region not in CELL_REGIONS:
            raise KeyError(region)
        self.region = region
        self.edges = window_edges(region)
        self.n_bins = self.edges.size - 1
        self.n_cells = n_cells
        self._glob = []
        self._ev = []
        self._w = []

    def add(self, m, cell, weight, event_index):
        m = np.asarray(m, dtype=np.float64)
        cell = np.asarray(cell, dtype=np.int64)
        weight = np.asarray(weight, dtype=np.float64)
        ev = np.asarray(event_index, dtype=np.int64)
        lo, hi = self.edges[0], self.edges[-1]
        keep = (cell >= 0) & (m >= lo) & (m < hi)
        if not np.any(keep):
            return 0
        idx = np.searchsorted(self.edges, m[keep], side="right") - 1
        glob = cell[keep] * self.n_bins + idx
        self._glob.append(glob.astype(np.int32))
        self._ev.append(ev[keep])
        self._w.append(weight[keep])
        return int(keep.sum())

    def finish(self):
        """Return arrays: global_bin (cell*n_bins+bin), event_index, weight."""
        if not self._glob:
            return {"global_bin": np.zeros(0, np.int32),
                    "event_index": np.zeros(0, np.int64),
                    "weight": np.zeros(0, np.float64)}
        return {"global_bin": np.concatenate(self._glob),
                "event_index": np.concatenate(self._ev),
                "weight": np.concatenate(self._w)}

    def histogram(self, multiplicity=None):
        """Per-cell binned histogram (n_cells, n_bins); optional event weights."""
        d = self.finish()
        w = d["weight"]
        if multiplicity is not None:
            w = w * np.asarray(multiplicity, dtype=np.float64)[d["event_index"]]
        flat = np.bincount(d["global_bin"], weights=w,
                           minlength=self.n_cells * self.n_bins)
        return flat.reshape(self.n_cells, self.n_bins)

    def sumw2_histogram(self, multiplicity=None):
        """Per-cell histogram of squared weights (for the weighted chi-square)."""
        d = self.finish()
        w = d["weight"]
        if multiplicity is not None:
            w = w * np.asarray(multiplicity, dtype=np.float64)[d["event_index"]]
        flat = np.bincount(d["global_bin"], weights=w * w,
                           minlength=self.n_cells * self.n_bins)
        return flat.reshape(self.n_cells, self.n_bins)


def run_b0_chain(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, weight, *,
                 n_os: int, rng: np.random.Generator, model=None,
                 regions=CELL_REGIONS, chunk: int = 100_000, max_copies=None):
    """K_sim chain: generator-level pair -> B0 copies -> acceptance -> hist.

    Returns dict region -> ChainAccumulator (finished arrays).  Each event i
    contributes n_os independent copies; weights are copied per event.
    """
    if model is None:
        from .pseudo import load_b0

        model = load_b0()
    accs = {r: ChainAccumulator(r) for r in regions}
    n = np.asarray(pt1).size
    ev = np.arange(n, dtype=np.int64)
    gen1 = iter_b0_copies(pt1, eta1, phi1, q1, n_os=n_os, rng=rng,
                          model=model, chunk=chunk)
    gen2 = iter_b0_copies(pt2, eta2, phi2, q2, n_os=n_os, rng=rng,
                          model=model, chunk=chunk)
    done = 0
    for a, b in zip(gen1, gen2):
        acc = acceptance_mask(a["pt"], a["eta"], b["pt"], b["eta"])
        if not np.any(acc):
            done += a["pt"].size
            continue
        t = a["truth_index"][acc]
        c = cell_labels(a["pt"][acc], a["eta"][acc], b["pt"][acc], b["eta"][acc])
        m = mass_from_kin(a["pt"][acc], a["eta"][acc], a["phi"][acc],
                          b["pt"][acc], b["eta"][acc], b["phi"][acc])
        w = np.asarray(weight, dtype=np.float64)[t]
        for r in regions:
            accs[r].add(m, c, w, t)
        done += a["pt"].size
        if max_copies is not None and done >= max_copies:
            break
    return accs