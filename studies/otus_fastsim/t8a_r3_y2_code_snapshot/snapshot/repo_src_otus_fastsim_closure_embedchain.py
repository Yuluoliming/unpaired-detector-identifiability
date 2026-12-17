# -*- coding: utf-8 -*-
"""Embedding chain for the T8a closure (U6 E-chain) and data embedding (U5).

The embedding method turns *observed* dimuon pairs into generator-level truth
pairs:

1. classify every pair into the pre-registered peak window / sidebands of its
   D48 cell (``truth.embed.classify``);
2. keep the peak pairs (deterministic subsample of at most ``MAX_PAIRS`` per
   cell and resonance, smallest event keys first) and add the sideband pairs
   with the negative linear-background weight;
3. rebuild each selected pair exactly at the resonance mass with
   ``truth.rebuild.rebuild_at_mass_4vec`` (keeps the pair direction and the
   rest-frame decay angles, rescales the magnitude);
4. optionally apply the Pythia FSR kernel in the pair rest frame (U3);
5. hand the generator-level pairs, with their weights, to the K_sim chain
   (``closure.chains.run_b0_chain``).

For the Z the mass is not fixed: each pair draws its mass from the U3 line
shape table (``mass_sampler``), and no sideband subtraction is done (U5).

The module is deterministic given an explicit numpy Generator.
"""
from __future__ import annotations

import numpy as np

from ..truth.embed import MAX_PAIRS, classify, select_deterministic
from ..truth.rebuild import (
    MASSES,
    kin_from_muons,
    mass_of,
    rebuild_at_mass_4vec,
)
from .chains import mass_from_kin

__all__ = [
    "EmbeddedSample",
    "embed_pairs",
    "sigma_lookup",
]

REGION_MASS_KEYS = {
    "jpsi": "jpsi",
    "psi2s": "psi2s",
    "ups1s": "ups1s",
    "ups": "ups1s",
    "z": "z",
}

FOUR = ("px", "py", "pz", "e")


def sigma_lookup(sigma_by_cell, cells):
    """Per-pair sigma taken from a per-cell table.

    Parameters
    ----------
    sigma_by_cell : dict | array-like | float
        Either a mapping ``{cell_index: sigma_GeV}`` (D48 cell index
        ``ieta*5+ipt``), a length-20 array indexed by cell, or a scalar.
    cells : ndarray
        Per-pair D48 cell index (``-1`` outside the grid).

    Returns
    -------
    ndarray of per-pair sigmas (float64).  Raises ValueError when a used cell
    has no entry, so a silently wrong window can never happen.
    """
    cells = np.asarray(cells, dtype=np.int64)
    if np.isscalar(sigma_by_cell):
        return np.full(cells.shape, float(sigma_by_cell), dtype=np.float64)
    if isinstance(sigma_by_cell, dict):
        out = np.full(cells.shape, np.nan, dtype=np.float64)
        for cell, sigma in sigma_by_cell.items():
            out[cells == int(cell)] = float(sigma)
        missing = int(np.count_nonzero((cells >= 0) & ~np.isfinite(out)))
        if missing:
            raise ValueError("%d pair(s) in cells without a sigma entry" % missing)
        return out
    table = np.asarray(sigma_by_cell, dtype=np.float64)
    if table.ndim != 1:
        raise ValueError("sigma table must be one-dimensional")
    out = np.full(cells.shape, np.nan, dtype=np.float64)
    good = (cells >= 0) & (cells < table.size)
    out[good] = table[cells[good]]
    missing = int(np.count_nonzero((cells >= 0) & ~np.isfinite(out)))
    if missing:
        raise ValueError("%d pair(s) outside the sigma table" % missing)
    return out


class EmbeddedSample:
    """Container for the embedded truth pairs (all arrays aligned)."""

    __slots__ = (
        "region", "variant", "keys", "weight", "cell", "event_index",
        "truth_pt1", "truth_eta1", "truth_phi1", "truth_q1",
        "truth_pt2", "truth_eta2", "truth_phi2", "truth_q2",
        "mass_reco", "mass_truth", "onia_pt", "rebuild_mass_dev",
        "diag",
    )

    def __init__(self, **kw):
        for name in self.__slots__:
            setattr(self, name, kw.get(name))

    def __len__(self):
        return int(np.asarray(self.weight).size)

    def __getitem__(self, name):
        if name not in self.__slots__:
            raise KeyError(name)
        return getattr(self, name)

    def arrays(self):
        """Dict of the arrays needed by ``run_b0_chain`` plus bookkeeping."""
        return {
            "pt1": self.truth_pt1, "eta1": self.truth_eta1,
            "phi1": self.truth_phi1, "q1": self.truth_q1,
            "pt2": self.truth_pt2, "eta2": self.truth_eta2,
            "phi2": self.truth_phi2, "q2": self.truth_q2,
            "weight": self.weight, "cell": self.cell,
            "event_index": self.event_index,
        }


def _apply_fsr(fsr, mu1, mu2, onia_pt, rng, variant):
    """Apply an FSR kernel object through its documented call form.

    The kernel exposes ``apply(mu_plus, mu_minus, onia_pt, rng,
    variant="nominal")`` and returns the two dressed four-vector dicts (U3).
    """
    if fsr is None:
        return mu1, mu2
    if not hasattr(fsr, "apply"):
        raise TypeError("fsr kernel must expose an apply() method")
    import inspect

    # The U3 kernel works on (N, 4) arrays ordered (E, px, py, pz); the rest of
    # this module passes four-vectors as dicts of component arrays.
    v1 = _four_to_array(mu1)
    v2 = _four_to_array(mu2)
    params = inspect.signature(fsr.apply).parameters
    if "variant" in params:
        out = fsr.apply(v1, v2, onia_pt, rng, variant=variant)
    else:
        # U3 kernels carry their variant at load time (FsrKernel.load(..., variant=...))
        out = fsr.apply(v1, v2, onia_pt, rng)
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        raise TypeError("fsr.apply must return (mu_plus, mu_minus)")
    return _array_to_four(out[0]), _array_to_four(out[1])


def _four_to_array(mu):
    """dict of component arrays -> (N, 4) array ordered (E, px, py, pz)."""
    return np.stack([np.asarray(mu["e"], dtype=np.float64),
                     np.asarray(mu["px"], dtype=np.float64),
                     np.asarray(mu["py"], dtype=np.float64),
                     np.asarray(mu["pz"], dtype=np.float64)], axis=-1)


def _array_to_four(v):
    """(N, 4) array ordered (E, px, py, pz) -> dict of component arrays."""
    v = np.asarray(v, dtype=np.float64)
    return {"px": v[:, 1], "py": v[:, 2], "pz": v[:, 3], "e": v[:, 0]}


def embed_pairs(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, *, region,
                sigma_by_cell, rng, fsr=None, variant="nominal",
                fsr_variant="nominal", mass=None, mass_sampler=None,
                max_pairs=MAX_PAIRS, event_keys=None,
                apply_muon_selection=False):
    """Build the embedded truth sample from observed pairs (U5 definition).

    Parameters
    ----------
    pt1, eta1, phi1, q1, pt2, eta2, phi2, q2 : array-like
        Observed pair kinematics (GeV, rad, charge +-1); one entry per pair.
    region : str
        "jpsi", "psi2s", "ups1s" or "z".
    sigma_by_cell : dict | ndarray | float
        Per-cell Gaussian width of the new anchor fit (U4), GeV.
    rng : numpy.random.Generator
        Source of all randomness (FSR entries, Z mass sampling).
    fsr : optional
        FSR kernel (U3).  ``None`` leaves the rebuilt pair unchanged.
    variant : str
        "nominal" or "variation" (pre-registered window variation).
    fsr_variant : str
        Kernel variant passed to fsr.apply ("nominal", "single", "nompi");
        independent of the window variant so the two systematics do not mix.
    mass : float, optional
        Fixed resonance mass; defaults to the PDG value.
    mass_sampler : callable, optional
        ``mass_sampler(rng, n) -> ndarray`` drawing n masses; required for
        ``region == "z"`` (U3 line shape), forbidden otherwise.
    max_pairs : int
        Maximum peak pairs per cell and resonance (U5: 1e6).
    event_keys : array-like, optional
        Per-pair sortable key (event order); defaults to the pair index.
    apply_muon_selection : bool
        Apply the R13 muon selection before assigning cells; the pair dataset
        is already selected, so this defaults to False (the grid function is
        still used, and out-of-grid pairs are dropped, never clipped).

    Returns
    -------
    EmbeddedSample
    """
    region = region.lower()
    if region not in REGION_MASS_KEYS:
        raise KeyError("unknown region %r" % region)
    pt1, eta1, phi1, q1 = (np.asarray(a, dtype=np.float64) for a in (pt1, eta1, phi1, q1))
    pt2, eta2, phi2, q2 = (np.asarray(a, dtype=np.float64) for a in (pt2, eta2, phi2, q2))
    n = pt1.size
    if any(np.asarray(x).size != n for x in (eta1, phi1, q1, pt2, eta2, phi2, q2)):
        raise ValueError("inconsistent pair array sizes")
    if n == 0:
        raise ValueError("empty pair sample")

    mass_key = REGION_MASS_KEYS[region]
    if mass is None:
        mass = MASSES[mass_key]
    if region == "z":
        if mass_sampler is None:
            raise ValueError("region 'z' needs a mass_sampler (U3 line shape)")
    elif mass_sampler is not None:
        raise ValueError("mass_sampler is only used for region 'z'")

    m_reco = np.asarray(mass_from_kin(pt1, eta1, phi1, pt2, eta2, phi2), dtype=np.float64)
    from ..anchors import cells as cellgrid

    grid = cellgrid.assign(pt1, eta1, pt2, eta2,
                          apply_muon_selection=apply_muon_selection)
    # U5 works inside the region's anchor cells only (onia: ipt 1-3, Z: ipt 3-4);
    # pairs in other D48 cells are outside the grid for this region and dropped.
    region_cells = cellgrid.cells_for("z" if region == "z" else "onia")
    allowed = np.asarray([cellgrid.cell_index(i, j) for i, j in region_cells], dtype=np.int64)
    in_region_cell = np.isin(np.where(grid["valid"], grid["cell"], -1).astype(np.int64), allowed)
    cells = np.where(grid["valid"] & in_region_cell, grid["cell"], -1).astype(np.int64)
    n_outside_region_cells = int(np.count_nonzero(grid["valid"] & ~in_region_cell))
    sigma = sigma_lookup(sigma_by_cell, cells)

    sel = classify(m_reco, region, sigma, variant=variant, mass=mass)
    in_peak = sel["in_peak"]
    in_sb = sel["in_sideband"]
    w_sb = float(sel["sideband_weight"])

    if event_keys is None:
        event_keys = np.arange(n, dtype=np.int64)
    event_keys = np.asarray(event_keys)
    if event_keys.size != n:
        raise ValueError("event_keys must align with the pairs")

    keep = np.zeros(n, dtype=bool)
    weight = np.zeros(n, dtype=np.float64)
    diag_cells = {}
    for cell in range(cellgrid.N_CELLS):
        cmask = cells == cell
        if not np.any(cmask):
            continue
        peak_idx = np.flatnonzero(cmask & in_peak)
        sb_idx = np.flatnonzero(cmask & in_sb)
        chosen = (select_deterministic(peak_idx, event_keys[peak_idx], n_max=max_pairs)
                  if peak_idx.size else np.zeros(0, dtype=np.int64))
        scale = float(chosen.size) / float(peak_idx.size) if peak_idx.size else 0.0
        keep[chosen] = True
        weight[chosen] = 1.0
        if sb_idx.size and w_sb != 0.0 and scale > 0.0:
            keep[sb_idx] = True
            weight[sb_idx] = w_sb * scale
        diag_cells[str(cell)] = {
            "n_peak": int(peak_idx.size),
            "n_peak_kept": int(chosen.size),
            "n_sideband": int(sb_idx.size),
            "peak_scale": scale,
            "sum_weight": float(weight[cmask].sum()),
        }

    idx = np.flatnonzero(keep)
    if idx.size == 0:
        raise ValueError("no pair survived the window selection")

    # the data-measured pair pT is the onium pT proxy; it selects the FSR bin
    onia_pt = np.hypot(
        pt1[idx] * np.cos(phi1[idx]) + pt2[idx] * np.cos(phi2[idx]),
        pt1[idx] * np.sin(phi1[idx]) + pt2[idx] * np.sin(phi2[idx]),
    )

    if region == "z":
        m0 = np.asarray(mass_sampler(rng, idx.size), dtype=np.float64)
        if m0.size != idx.size:
            raise ValueError("mass_sampler returned %d masses for %d pairs"
                             % (m0.size, idx.size))
        if not np.all(np.isfinite(m0)) or m0.min() <= 2.0 * 0.1056583755:
            raise ValueError("mass_sampler produced invalid masses")
    else:
        m0 = float(mass)

    mu1, mu2 = rebuild_at_mass_4vec(pt1[idx], eta1[idx], phi1[idx],
                                    pt2[idx], eta2[idx], phi2[idx], m0)
    m_built = np.asarray(mass_of({k: mu1[k] + mu2[k] for k in FOUR}), dtype=np.float64)
    target = np.asarray(m0) * np.ones(idx.size, dtype=np.float64)
    rebuild_dev = float(np.max(np.abs(m_built - target)))

    mu1, mu2 = _apply_fsr(fsr, mu1, mu2, onia_pt, rng, fsr_variant)

    k1 = kin_from_muons(mu1)
    k2 = kin_from_muons(mu2)
    m_truth = np.asarray(mass_of({k: mu1[k] + mu2[k] for k in FOUR}), dtype=np.float64)

    return EmbeddedSample(
        region=region, variant=variant, keys=event_keys[idx],
        weight=weight[idx], cell=cells[idx], event_index=idx,
        truth_pt1=np.asarray(k1["pt"]), truth_eta1=np.asarray(k1["eta"]),
        truth_phi1=np.asarray(k1["phi"]), truth_q1=q1[idx],
        truth_pt2=np.asarray(k2["pt"]), truth_eta2=np.asarray(k2["eta"]),
        truth_phi2=np.asarray(k2["phi"]), truth_q2=q2[idx],
        mass_reco=m_reco[idx], mass_truth=m_truth, onia_pt=onia_pt,
        rebuild_mass_dev=rebuild_dev,
        diag={
            "n_pairs": int(n),
            "n_selected": int(idx.size),
            "n_peak": int(np.count_nonzero(keep & in_peak & (cells >= 0))),
            "n_sideband": int(np.count_nonzero(keep & in_sb)),
            "sideband_weight": w_sb,
            "n_out_of_grid": int(np.count_nonzero(cells < 0)),
            "n_outside_region_cells": n_outside_region_cells,
            "region_cells": ["%d_%d" % c for c in region_cells],
            "n_peak_in_window_all": int(np.count_nonzero(in_peak & (cells >= 0))),
            "n_sideband_in_window_all": int(np.count_nonzero(in_sb & (cells >= 0))),
            "sum_weight": float(weight[idx].sum()),
            "cells": diag_cells,
            "fsr_applied": fsr is not None,
            "mass_sampled": region == "z",
        },
    )
