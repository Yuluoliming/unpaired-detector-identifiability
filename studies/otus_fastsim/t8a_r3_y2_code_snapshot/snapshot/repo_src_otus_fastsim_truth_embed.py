# -*- coding: utf-8 -*-
"""Peak / sideband embedding selection (T8a U5, task book section 2 U5).

Definitions fixed in advance (R4) and used by both the data embedding (U5) and
the closure pseudo-data (U6):

* onia (J/psi, psi(2S)): peak = m_PDG +- 3 sigma_cell, sidebands
  [m - 8 sigma, m - 5 sigma] U [m + 5 sigma, m + 8 sigma];
* Upsilon(1S): peak = m_PDG +- 2 sigma_cell, sideband only on the low side,
  [m - 8 sigma, m - 5 sigma];
* Z: peak = 81-101 GeV, no sideband subtraction (the U4 window background
  fraction is reported instead);
* variation windows: onia peak +- 2 sigma with sidebands [4 sigma, 7 sigma];
  Upsilon peak +- 2.5 sigma with sidebands [4 sigma, 7 sigma]; Z 86-96 GeV.

The sideband normalisation weight follows the linear-background assumption
evaluated on window *widths*, not on counts:

    two-sided:  w = -(peak width) / (sum of both sideband widths)
    one-sided:  w = -(peak width) / (sideband width)

so for the nominal onia window (6 sigma peak, two 3 sigma sidebands) w = -1,
for the nominal Upsilon window (4 sigma peak, one 3 sigma sideband) w = -4/3.

The peak pairs are subsampled deterministically to at most MAX_PAIRS per cell
and resonance (smallest event ids first).  The sideband weights of that cell are
scaled by the same kept/total fraction, so the sideband estimate keeps matching
the peak sample actually used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

__all__ = [
    "MAX_PAIRS",
    "SPECS",
    "VARIANT_SPECS",
    "WindowSpec",
    "classify",
    "select_deterministic",
    "scale_sideband_weights",
]

#: Maximum number of peak pairs per cell and resonance (U5).
MAX_PAIRS = 1_000_000


@dataclass(frozen=True)
class WindowSpec:
    """Mass-window definition of one resonance."""

    peak_n_sigma: float
    sb_in_sigma: float
    sb_out_sigma: float
    sides: str = "both"  # "both" | "low"
    subtract_sideband: bool = True
    fixed_peak: tuple | None = None  # (lo, hi) in GeV, e.g. Z

    def window_widths(self) -> tuple:
        """(peak width, total sideband width) in units of sigma (or GeV)."""
        if self.fixed_peak is not None:
            lo, hi = self.fixed_peak
            return (hi - lo, 0.0)
        peak = 2.0 * self.peak_n_sigma
        one_side = self.sb_out_sigma - self.sb_in_sigma
        total = one_side * (2 if self.sides == "both" else 1)
        return (peak, total)

    def sideband_weight(self) -> float:
        """Linear-background sideband weight w (negative)."""
        if not self.subtract_sideband:
            return 0.0
        peak, side = self.window_widths()
        if side <= 0:
            raise ValueError("sideband width is zero: cannot define a weight")
        return float(-peak / side)


SPECS = {
    "jpsi": WindowSpec(3.0, 5.0, 8.0),
    "psi2s": WindowSpec(3.0, 5.0, 8.0),
    "ups1s": WindowSpec(2.0, 5.0, 8.0, sides="low"),
    "z": WindowSpec(0.0, 0.0, 0.0, subtract_sideband=False, fixed_peak=(81.0, 101.0)),
}

VARIANT_SPECS = {
    "jpsi": WindowSpec(2.0, 4.0, 7.0),
    "psi2s": WindowSpec(2.0, 4.0, 7.0),
    "ups1s": WindowSpec(2.5, 4.0, 7.0, sides="low"),
    "z": WindowSpec(0.0, 0.0, 0.0, subtract_sideband=False, fixed_peak=(86.0, 96.0)),
}


def _region_spec(region: str, variant: str) -> WindowSpec:
    region = region.lower()
    if region not in SPECS:
        raise KeyError("unknown region %r" % region)
    if variant == "nominal":
        return SPECS[region]
    if variant == "variation":
        return VARIANT_SPECS[region]
    raise ValueError("unknown variant %r (expected 'nominal' or 'variation')" % variant)


def classify(m, region: str, sigma, *, variant: str = "nominal",
             mass: float | None = None) -> dict:
    """Classify pair masses into the peak and sideband windows of one cell.

    Parameters
    ----------
    m : array-like
        Reconstructed pair mass in GeV.
    region : str
        "jpsi", "psi2s", "ups1s" or "z".
    sigma : float or array-like
        Per-cell Gaussian width of the new anchor fit (U4), in GeV.
    variant : str
        "nominal" or "variation" (the pre-registered window variation).
    mass : float, optional
        Resonance mass; defaults to the PDG value stored in truth.rebuild.

    Returns
    -------
    dict with boolean masks in_peak and in_sideband (sideband mask is all-False
    when the region does not subtract sidebands) and the scalar
    sideband_weight w applied to the sideband pairs.
    """
    from .rebuild import MASSES

    spec = _region_spec(region, variant)
    m = np.asarray(m, dtype=np.float64)
    if spec.fixed_peak is not None:
        lo, hi = spec.fixed_peak
        in_peak = (m >= lo) & (m < hi)
        in_sb = np.zeros_like(in_peak)
        return {"in_peak": in_peak, "in_sideband": in_sb, "sideband_weight": 0.0}
    if mass is None:
        mass = MASSES[region.lower()]
    s = np.asarray(sigma, dtype=np.float64) * np.ones_like(m)
    m_lo = mass - spec.peak_n_sigma * s
    m_hi = mass + spec.peak_n_sigma * s
    in_peak = (m >= m_lo) & (m < m_hi)
    sb_lo_out = mass - spec.sb_out_sigma * s
    sb_lo_in = mass - spec.sb_in_sigma * s
    low = (m >= sb_lo_out) & (m < sb_lo_in)
    if spec.sides == "both":
        sb_hi_out = mass + spec.sb_out_sigma * s
        sb_hi_in = mass + spec.sb_in_sigma * s
        high = (m >= sb_hi_in) & (m < sb_hi_out)
        in_sb = low | high
    else:
        in_sb = low
    return {"in_peak": in_peak, "in_sideband": in_sb,
            "sideband_weight": spec.sideband_weight()}


def select_deterministic(indices: Iterable[int], keys, n_max: int = MAX_PAIRS) -> np.ndarray:
    """Keep at most n_max indices, choosing the smallest keys (event order).

    keys is an array of sortable per-pair keys (e.g. the source event id)
    aligned with indices.  The selection is deterministic and independent of
    input order (ties broken by the index value).
    """
    idx = np.asarray(list(indices), dtype=np.int64)
    k = np.asarray(keys)
    if idx.size != k.size:
        raise ValueError("indices and keys have different sizes")
    if idx.size <= n_max:
        return idx[np.argsort(k, kind="stable")]
    order = np.lexsort((idx, k))
    return idx[order[:n_max]]


def scale_sideband_weights(kept: int, total: int) -> float:
    """Factor that keeps the sideband estimate matched to the subsampled peak."""
    if total < 0 or kept < 0 or kept > total:
        raise ValueError("invalid kept/total: %r/%r" % (kept, total))
    return float(kept) / float(total) if total else 0.0
