# -*- coding: utf-8 -*-
"""Shared machinery for the T8a simulation-only closure (U6).

The closure compares an "O" chain (generator-level muons -> K_sim -> acceptance)
with an "E" chain (pseudo-data reco pair -> mass peak window -> rebuild to the
resonance mass -> Pythia FSR kernel -> K_sim -> acceptance) on the same
generator-level events.  K_sim is the B0 placeholder (B0Gauss with
artifacts/b0_gauss_params_v2.json) until G2 freezes the final model.

Everything here is deterministic given an explicit numpy Generator: the task
book fixes the seeds, so no module-level randomness is used.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "acceptance_mask",
    "bootstrap_multiplicities",
    "hist_1d",
    "iter_b0_copies",
    "load_b0",
    "merge_hists",
]

MUON_PT_MIN = 3.5
MUON_ABS_ETA_MAX = 2.4


def load_b0(params_path=None, *, device: str = "cpu"):
    """Load the B0 placeholder model (b0_gauss_params_v2.json)."""
    from pathlib import Path

    from ..models.b0_gauss import B0Gauss
    from ..paths import repo_root

    if params_path is None:
        params_path = repo_root() / "artifacts" / "b0_gauss_params_v2.json"
    model = B0Gauss.from_params_json(Path(params_path))
    return model.to(device).eval()


def iter_b0_copies(pt, eta, phi, q, *, n_os: int, rng: np.random.Generator,
                   model=None, chunk: int = 200_000):
    """Yield B0 reco copies of generator-level muons in fixed-size chunks.

    One truth muon is smeared n_os independent times (fresh standard-normal
    z per copy).  Yields dicts with:

    truth_index : int64 index into the input arrays
    copy_index  : int64 0..n_os-1
    pt, eta, phi, q : reco quantities
    flags       : B0 applicability bits (uint8)
    """
    import torch

    if model is None:
        model = load_b0()
    # B0Gauss stores everything in buffers (no nn.Parameter members)
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = next(model.buffers()).device
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    n = pt.size
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        sl = slice(start, stop)
        m = stop - start
        z = rng.standard_normal((m * n_os, 3))
        t_pt = np.repeat(pt[sl], n_os)
        t_eta = np.repeat(eta[sl], n_os)
        t_phi = np.repeat(phi[sl], n_os)
        t_q = np.repeat(q[sl], n_os)
        t_idx = np.repeat(np.arange(start, stop, dtype=np.int64), n_os)
        with torch.no_grad():
            out = model(
                q=torch.as_tensor(t_q, dtype=torch.float32),
                pt=torch.as_tensor(t_pt, dtype=torch.float32),
                eta=torch.as_tensor(t_eta, dtype=torch.float32),
                phi=torch.as_tensor(t_phi, dtype=torch.float32),
                z=torch.as_tensor(z, dtype=torch.float32),
            )
        yield {
            "truth_index": t_idx,
            "copy_index": np.tile(np.arange(n_os, dtype=np.int64), m),
            "pt": out["pt_reco"].cpu().numpy().astype(np.float64),
            "eta": out["eta_reco"].cpu().numpy().astype(np.float64),
            "phi": out["phi_reco"].cpu().numpy().astype(np.float64),
            "q": out["q_reco"].cpu().numpy().astype(np.int8),
            "flags": out["flags"].cpu().numpy().astype(np.uint8),
        }


def acceptance_mask(pt1, eta1, pt2, eta2) -> np.ndarray:
    """Per-pair muon acceptance applied by the data selection (R13)."""
    pt1 = np.asarray(pt1, dtype=np.float64)
    eta1 = np.asarray(eta1, dtype=np.float64)
    pt2 = np.asarray(pt2, dtype=np.float64)
    eta2 = np.asarray(eta2, dtype=np.float64)
    return (
        (pt1 > MUON_PT_MIN) & (np.abs(eta1) < MUON_ABS_ETA_MAX)
        & (pt2 > MUON_PT_MIN) & (np.abs(eta2) < MUON_ABS_ETA_MAX)
    )


def bootstrap_multiplicities(n_events: int, rng: np.random.Generator) -> np.ndarray:
    """Nonparametric event bootstrap as multinomial multiplicities.

    Sums to n_events; each event enters 0, 1, 2, ... times.  O and E must use
    the same multiplicities (task book U6: synchronous resampling).
    """
    if n_events < 0:
        raise ValueError("n_events must be >= 0")
    if n_events == 0:
        return np.zeros(0, dtype=np.int64)
    return rng.multinomial(n_events, np.full(n_events, 1.0 / n_events))


def hist_1d(values, weights, edges) -> np.ndarray:
    """Weighted histogram with numpy's fixed-edge semantics."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    return np.histogram(values, bins=np.asarray(edges, dtype=np.float64), weights=weights)[0]


def merge_hists(hists) -> np.ndarray:
    """Sum several per-cell histograms (all with the same binning)."""
    arrs = [np.asarray(h, dtype=np.float64) for h in hists]
    if not arrs:
        raise ValueError("no histograms to merge")
    return np.sum(arrs, axis=0)