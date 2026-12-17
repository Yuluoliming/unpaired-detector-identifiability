# -*- coding: utf-8 -*-
"""Simulation-only closure machinery for T8a (U6)."""
from __future__ import annotations

from .compare import (
    bootstrap_compare,
    cell_ids,
    compare_fits,
    fit_accumulator,
    peak_width,
)
from .chains import (
    CELL_REGIONS,
    ChainAccumulator,
    cell_labels,
    mass_from_kin,
    run_b0_chain,
    window_edges,
)
from .pseudo import (
    MUON_ABS_ETA_MAX,
    MUON_PT_MIN,
    acceptance_mask,
    bootstrap_multiplicities,
    hist_1d,
    iter_b0_copies,
    load_b0,
    merge_hists,
)

__all__ = [
    "CELL_REGIONS",
    "bootstrap_compare",
    "cell_ids",
    "compare_fits",
    "fit_accumulator",
    "peak_width",
    "ChainAccumulator",
    "MUON_ABS_ETA_MAX",
    "cell_labels",
    "mass_from_kin",
    "run_b0_chain",
    "window_edges",
    "MUON_PT_MIN",
    "acceptance_mask",
    "bootstrap_multiplicities",
    "hist_1d",
    "iter_b0_copies",
    "load_b0",
    "merge_hists",
]