# -*- coding: utf-8 -*-
"""Comparison layer for the T8a closure (U6): fit per cell, merged fits, and
event-level paired bootstrap of the (E - O)/O ratios.

The O and E chains both end in U4 fits.  O samples are unweighted copies
(Poisson likelihood); E samples carry the sideband-subtraction weights, so they
use the weighted chi-square of U4.  All comparisons share the same fitter
settings as the data anchor table (D51).
"""
from __future__ import annotations

import numpy as np

from ..anchors import cells as cellgrid
from ..anchors import fit as fitmod

__all__ = [
    "bootstrap_compare",
    "cell_ids",
    "compare_fits",
    "fit_accumulator",
    "peak_width",
]

NOISE_SEED = 20261107
BOOTSTRAP_SEED = 20271501


def cell_ids(region: str) -> list[int]:
    """Numeric D48 cell indices used by one resonance (12 onia / 8 Z).

    The mass-fit region names (jpsi, psi2s, ups, z) map onto the two anchor cell
    lists of the D48 grid (onia / z).
    """
    grid_region = "z" if region == "z" else "onia"
    pairs = cellgrid.cells_for(grid_region)
    return [cellgrid.cell_index(ie, ip) for ie, ip in pairs]


def peak_width(result: fitmod.FitResult, region: str):
    """(peak position, width) from a U4 fit result."""
    p = np.asarray(result.params, dtype=np.float64)
    if region == "ups":
        return float(p[3]), float(p[4])
    if region == "z":
        return float(p[1]), float(p[2])
    return float(p[1]), float(p[2])


def _hist(acc, multiplicity, cells, merged):
    h = acc.histogram(multiplicity)
    h2 = acc.sumw2_histogram(multiplicity)
    if merged:
        return h[np.array(cells)].sum(axis=0), h2[np.array(cells)].sum(axis=0)
    return h, h2


def fit_accumulator(acc, region: str, *, alpha=None, n=None, weighted=False,
                    cell=None, cells=None, merged=False, multiplicity=None,
                    fit_range=None) -> fitmod.FitResult:
    """Fit one accumulator: one cell (cell=...) or the merged histogram."""
    if merged:
        if cells is None:
            cells = cell_ids(region)
        counts, sumw2 = _hist(acc, multiplicity, cells, True)
    else:
        if cell is None:
            raise ValueError("cell= is required unless merged=True")
        counts = acc.histogram(multiplicity)[cell]
        sumw2 = acc.sumw2_histogram(multiplicity)[cell]
    if region == "ups":
        return fitmod.fit_upsilon_joint(counts, alpha=float(alpha), n=float(n),
                                        sumw2=sumw2 if weighted else None,
                                        fit_range=fit_range)
    if weighted:
        return fitmod.fit_weighted_sim(counts, sumw2, region, alpha=alpha, n=n,
                                       fit_range=fit_range)
    return fitmod.fit_poisson_data(counts, region, alpha=alpha, n=n,
                                   fit_range=fit_range)


def compare_fits(fit_e, fit_o, region: str) -> dict:
    """(E - O) / O for peak position and width, in percent."""
    mu_e, sig_e = peak_width(fit_e, region)
    mu_o, sig_o = peak_width(fit_o, region)
    return {
        "mu_E": mu_e, "mu_O": mu_o, "sig_E": sig_e, "sig_O": sig_o,
        "rel_mu_pct": 100.0 * (mu_e - mu_o) / mu_o,
        "rel_sigma_pct": 100.0 * (sig_e - sig_o) / sig_o,
    }


def bootstrap_compare(acc_e, acc_o, region: str, *, n_events: int,
                      alpha=None, n=None, n_boot: int = 100,
                      seed: int = BOOTSTRAP_SEED, cells=None,
                      include_cells: bool = True) -> dict:
    """Paired event bootstrap of the merged (and per-cell) closure ratios.

    One multinomial multiplicity vector is drawn per replication and applied to
    both chains, so the O and E samples are resampled together (task book U6).
    """
    if cells is None:
        cells = cell_ids(region)
    rng = np.random.default_rng(seed)
    merged = []
    per_cell = {c: [] for c in cells}
    for _ in range(n_boot):
        mult = rng.multinomial(n_events, np.full(n_events, 1.0 / n_events))
        fe = fit_accumulator(acc_e, region, alpha=alpha, n=n, weighted=True,
                             merged=True, cells=cells, multiplicity=mult)
        fo = fit_accumulator(acc_o, region, alpha=alpha, n=n, weighted=False,
                             merged=True, cells=cells, multiplicity=mult)
        if fe.converged and fo.converged:
            merged.append(compare_fits(fe, fo, region))
        if include_cells:
            for c in cells:
                fe_c = fit_accumulator(acc_e, region, alpha=alpha, n=n,
                                       weighted=True, cell=c, multiplicity=mult)
                fo_c = fit_accumulator(acc_o, region, alpha=alpha, n=n,
                                       weighted=False, cell=c, multiplicity=mult)
                if fe_c.converged and fo_c.converged:
                    per_cell[c].append(compare_fits(fe_c, fo_c, region))
    out = {"n_boot": n_boot, "seed": seed, "merged": _summarise(merged)}
    if include_cells:
        out["cells"] = {str(c): _summarise(v) for c, v in per_cell.items()}
    return out


def _summarise(rows: list[dict]) -> dict:
    if not rows:
        return {"n_ok": 0}
    mu = np.array([r["rel_mu_pct"] for r in rows], dtype=np.float64)
    sg = np.array([r["rel_sigma_pct"] for r in rows], dtype=np.float64)
    return {
        "n_ok": int(mu.size),
        "rel_mu_pct_mean": float(mu.mean()),
        "rel_mu_pct_err": float(mu.std(ddof=1)) if mu.size > 1 else float("nan"),
        "rel_sigma_pct_mean": float(sg.mean()),
        "rel_sigma_pct_err": float(sg.std(ddof=1)) if sg.size > 1 else float("nan"),
        "rel_mu_pct_q16": float(np.quantile(mu, 0.16)),
        "rel_mu_pct_q84": float(np.quantile(mu, 0.84)),
        "rel_sigma_pct_q16": float(np.quantile(sg, 0.16)),
        "rel_sigma_pct_q84": float(np.quantile(sg, 0.84)),
    }