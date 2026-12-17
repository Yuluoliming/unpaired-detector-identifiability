"""Metrics for the T6 H2 comparison (numpy/scipy only; no torch import).

The public API and the cell-numbering convention are frozen in
docs/T6_INTERFACES.md.  All functions accept ordinary numpy arrays and return
JSON-serialisable objects (plain Python numbers / lists / dicts).  The
residuals function is the one exception: it returns numpy arrays, as specified.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as _scipy_stats
from scipy.spatial.distance import cdist, pdist

__all__ = [
    "SEED_DEFAULT",
    "COMPONENTS",
    "GridSpec",
    "GRID_D4",
    "GRID_FINE",
    "cell_index",
    "residuals",
    "sample_stats",
    "cell_stats",
    "ks_1d",
    "mmd2",
    "mmd2_3d",
    "compare_cells",
    "bootstrap_perfect_model",
    "zero_reference",
    "profiles",
    "pair_metrics",
    # v2 (T7a J3) additions; all v1 names above are unchanged.
    "G2_HALF_MODULO",
    "G2_HALF_A_VALUE",
    "G2_HALF_B_VALUE",
    "G2_N_PHI_BINS",
    "G2_Z_THRESHOLD",
    "G2_C2_MAX_CHI2_PER_NDF",
    "G2_MMD_MAX_POINTS",
    "G2_N_BOOT",
    "G2_PHI_RULE",
    "half_selection",
    "event_identity",
    "phi_bin_index",
    "cell_eta_charge",
    "mmd2_unbiased",
    "g2_tail_core",
    "g2_phi_structure",
    "g2_mmd_cells",
    "g2_evaluate",
    "g2_speed_verdict",
]

SEED_DEFAULT = 20261106
COMPONENTS = ("r_k", "d_eta", "d_phi")
# Cap used when estimating the Gaussian-kernel median heuristic.  A full
# pairwise-distance matrix for 20k points needs more than 1.6 GB; a
# deterministic subsample bounds memory and run time.
BANDWIDTH_MAX_POINTS = 4096


# ---------------------------------------------------------------------------
# Grid definition and frozen cell numbering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridSpec:
    """A (|eta|, pT, charge) binning grid.

    Parameters
    ----------
    name:
        Grid name used in JSON output.
    eta_edges:
        Strictly increasing |eta| edges, starting at 0.
    pt_edges:
        Strictly increasing pT edges in GeV.
    """

    name: str
    eta_edges: tuple[float, ...]
    pt_edges: tuple[float, ...]

    def __post_init__(self) -> None:
        eta = np.asarray(self.eta_edges, dtype=np.float64)
        pt = np.asarray(self.pt_edges, dtype=np.float64)
        if eta.ndim != 1 or eta.size < 2:
            raise ValueError("eta_edges must be a 1-D sequence with >= 2 entries")
        if pt.ndim != 1 or pt.size < 2:
            raise ValueError("pt_edges must be a 1-D sequence with >= 2 entries")
        if not np.all(np.isfinite(eta)) or not np.all(np.isfinite(pt)):
            raise ValueError("grid edges must be finite")
        if np.any(np.diff(eta) <= 0.0):
            raise ValueError("eta_edges must be strictly increasing")
        if np.any(np.diff(pt) <= 0.0):
            raise ValueError("pt_edges must be strictly increasing")
        if eta[0] < 0.0:
            raise ValueError("eta_edges must start at >= 0")
        if pt[0] <= 0.0:
            raise ValueError("pt_edges must be positive")
        object.__setattr__(self, "eta_edges", tuple(float(x) for x in eta))
        object.__setattr__(self, "pt_edges", tuple(float(x) for x in pt))

    # -- read-only geometry -------------------------------------------------
    @property
    def n_eta(self) -> int:
        return len(self.eta_edges) - 1

    @property
    def n_pt(self) -> int:
        return len(self.pt_edges) - 1

    @property
    def n_base(self) -> int:
        return self.n_eta * self.n_pt

    @property
    def n_cells(self) -> int:
        return 2 * self.n_base

    @property
    def outside_index(self) -> int:
        return self.n_cells

    def eta_range(self, eta_bin: int) -> list[float]:
        i = int(eta_bin)
        return [float(self.eta_edges[i]), float(self.eta_edges[i + 1])]

    def pt_range(self, pt_bin: int) -> list[float]:
        j = int(pt_bin)
        return [float(self.pt_edges[j]), float(self.pt_edges[j + 1])]

    def cell_label(self, cell: int) -> str:
        c = int(cell)
        base = c // 2
        q_bit = c % 2
        eta_bin = base // self.n_pt
        pt_bin = base % self.n_pt
        suffix = "p" if q_bit == 0 else "m"
        return "eta" + str(eta_bin) + "_pt" + str(pt_bin) + "_q" + suffix

    def cell_labels(self) -> list[str]:
        return [self.cell_label(c) for c in range(self.n_cells)]

    def describe(self) -> dict[str, Any]:
        """JSON-friendly description used by verify/T6/H2_metrics_spec.json."""
        return {
            "name": self.name,
            "eta_edges": [float(x) for x in self.eta_edges],
            "pt_edges": [float(x) for x in self.pt_edges],
            "n_eta_bins": self.n_eta,
            "n_pt_bins": self.n_pt,
            "n_base_cells": self.n_base,
            "n_cells": self.n_cells,
            "outside_index": self.outside_index,
            "cell_index": "(eta_bin * n_pt_bins + pt_bin) * 2 + q_bit",
            "q_bit": "0 if q == +1 else 1",
            "charge_order": [1, -1],
        }


GRID_D4 = GridSpec(
    "d4",
    (0.0, 0.6, 1.2, 1.8, 2.4),
    (3.5, 5.0, 8.0, 15.0, 40.0, 200.0),
)

GRID_FINE = GridSpec(
    "fine",
    tuple(0.2 * i for i in range(13)),
    tuple(float(x) for x in np.geomspace(3.5, 200.0, 13)),
)


def cell_index(pt: Any, eta: Any, q: Any, grid: GridSpec) -> np.ndarray:
    """Frozen cell index (eta_bin * n_pt + pt_bin) * 2 + q_bit.

    The eta/pt bins use searchsorted(edges[1:-1], value, "right"); anything
    outside the grid maps to grid.outside_index.  Scalars and arrays are
    accepted; the result is an int64 array with the broadcast shape (0-d for
    scalar input).
    """
    pt_b, eta_b, q_b = np.broadcast_arrays(
        np.asarray(pt, dtype=np.float64),
        np.asarray(eta, dtype=np.float64),
        np.asarray(q),
    )
    eta_abs = np.abs(eta_b)
    eta_edges = np.asarray(grid.eta_edges, dtype=np.float64)
    pt_edges = np.asarray(grid.pt_edges, dtype=np.float64)
    eta_bin = np.searchsorted(eta_edges[1:-1], eta_abs, side="right")
    pt_bin = np.searchsorted(pt_edges[1:-1], pt_b, side="right")
    outside = (~np.isfinite(pt_b)) | (~np.isfinite(eta_abs))
    outside |= (eta_abs >= eta_edges[-1]) | (eta_abs < eta_edges[0])
    outside |= (pt_b < pt_edges[0]) | (pt_b >= pt_edges[-1])
    q_bit = np.where(q_b == 1, 0, 1).astype(np.int64)
    cell = (eta_bin.astype(np.int64) * grid.n_pt + pt_bin.astype(np.int64)) * 2 + q_bit
    cell = np.where(outside, grid.outside_index, cell).astype(np.int64)
    return cell


# ---------------------------------------------------------------------------
# Residuals and one-sample statistics (T3 definitions)
# ---------------------------------------------------------------------------


def _fold_phi(phi: Any) -> np.ndarray:
    folded = np.mod(np.asarray(phi, dtype=np.float64) + np.pi, 2.0 * np.pi) - np.pi
    return np.where(folded <= -np.pi, np.pi, folded)


def residuals(
    gen_pt: Any,
    gen_eta: Any,
    gen_phi: Any,
    reco_pt: Any,
    reco_eta: Any,
    reco_phi: Any,
) -> dict[str, np.ndarray]:
    """Return r_k = gen_pt / reco_pt - 1, d_eta, and d_phi (folded to (-pi, pi])."""
    gen_pt_a = np.asarray(gen_pt, dtype=np.float64)
    gen_eta_a = np.asarray(gen_eta, dtype=np.float64)
    gen_phi_a = np.asarray(gen_phi, dtype=np.float64)
    reco_pt_a = np.asarray(reco_pt, dtype=np.float64)
    reco_eta_a = np.asarray(reco_eta, dtype=np.float64)
    reco_phi_a = np.asarray(reco_phi, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_k = gen_pt_a / reco_pt_a - 1.0
    d_eta = reco_eta_a - gen_eta_a
    d_phi = _fold_phi(reco_phi_a - gen_phi_a)
    return {"r_k": r_k, "d_eta": d_eta, "d_phi": d_phi}


def _as_1d_float(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1)


def _finite_1d(values: Any) -> np.ndarray:
    arr = _as_1d_float(values)
    return arr[np.isfinite(arr)]


def _empty_stats() -> dict[str, Any]:
    return {
        "N": 0,
        "med": None,
        "sigma68": None,
        "sigma_IQR": None,
        "f3": None,
        "f5": None,
    }


def _stats_from_finite(values: np.ndarray) -> dict[str, Any]:
    """T3 statistics for an already finite 1-D array."""
    n = int(values.size)
    if n == 0:
        return _empty_stats()
    med = float(np.percentile(values, 50.0))
    q16, q25, q75, q84 = (
        float(x) for x in np.percentile(values, [16.0, 25.0, 75.0, 84.0])
    )
    sigma68 = (q84 - q16) / 2.0
    sigma_IQR = (q75 - q25) / 1.349
    if sigma68 > 0.0:
        deviations = np.abs(values - med)
        f3 = float(np.mean(deviations > 3.0 * sigma68))
        f5 = float(np.mean(deviations > 5.0 * sigma68))
    else:
        f3 = 0.0
        f5 = 0.0
    return {
        "N": n,
        "med": med,
        "sigma68": float(sigma68),
        "sigma_IQR": float(sigma_IQR),
        "f3": f3,
        "f5": f5,
    }


def sample_stats(values: Any) -> dict[str, Any]:
    """T3 sample statistics (median, sigma68, sigma_IQR, f3, f5)."""
    return _stats_from_finite(_finite_1d(values))


# ---------------------------------------------------------------------------
# Per-cell statistics
# ---------------------------------------------------------------------------


def cell_stats(values: Any, cells: Any, grid: GridSpec) -> dict[str, Any]:
    """Per-cell T3 statistics plus an explicit out-of-grid bucket."""
    vals = _as_1d_float(values)
    cell_arr = np.asarray(cells, dtype=np.float64).reshape(-1)
    if vals.size != cell_arr.size:
        raise ValueError("values and cells must have the same length")

    finite = np.isfinite(vals)
    in_grid = (
        finite & np.isfinite(cell_arr) & (cell_arr >= 0) & (cell_arr < grid.n_cells)
    )
    cell_int = np.where(in_grid, cell_arr, -1.0).astype(np.int64)
    n_nonfinite_dropped = int(np.count_nonzero(~finite))
    n_used = int(np.count_nonzero(in_grid))

    entries: list[dict[str, Any]] = []
    for cell in range(grid.n_cells):
        base = cell // 2
        q_bit = cell % 2
        eta_bin = base // grid.n_pt
        pt_bin = base % grid.n_pt
        stats = _stats_from_finite(vals[cell_int == cell])
        entries.append(
            {
                "cell": cell,
                "label": grid.cell_label(cell),
                "eta_bin": eta_bin,
                "pt_bin": pt_bin,
                "q": 1 if q_bit == 0 else -1,
                "eta_range": grid.eta_range(eta_bin),
                "pt_range": grid.pt_range(pt_bin),
                **stats,
            }
        )

    outside_vals = vals[finite & ~in_grid]
    outside = {
        "cell": grid.outside_index,
        "label": "outside",
        "eta_bin": None,
        "pt_bin": None,
        "q": None,
        "eta_range": None,
        "pt_range": None,
        **_stats_from_finite(outside_vals),
    }
    return {
        "cells": entries,
        "outside": outside,
        "n_used": n_used,
        "n_nonfinite_dropped": n_nonfinite_dropped,
    }


# ---------------------------------------------------------------------------
# One-dimensional KS
# ---------------------------------------------------------------------------


def ks_1d(a: Any, b: Any) -> dict[str, Any]:
    """Two-sample KS test; empty input yields None rather than an error."""
    a_vals = _finite_1d(a)
    b_vals = _finite_1d(b)
    n_a = int(a_vals.size)
    n_b = int(b_vals.size)
    if n_a == 0 or n_b == 0:
        return {"statistic": None, "pvalue": None, "n_a": n_a, "n_b": n_b}
    result = _scipy_stats.ks_2samp(
        a_vals, b_vals, alternative="two-sided", method="auto"
    )
    return {
        "statistic": float(result.statistic),
        "pvalue": float(result.pvalue),
        "n_a": n_a,
        "n_b": n_b,
    }


# ---------------------------------------------------------------------------
# MMD^2 with a Gaussian kernel (biased estimator)
# ---------------------------------------------------------------------------


def _prepare_mmd_points(points: Any, max_points: int, rng: np.random.Generator) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.size == 0:
        if arr.ndim == 2:
            return arr.reshape(0, arr.shape[1])
        return np.empty((0, 0), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("MMD input must be an [N, D] array")
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    n = int(arr.shape[0])
    if n > max_points:
        idx = rng.choice(n, size=int(max_points), replace=False)
        idx.sort()
        arr = arr[idx]
    return arr


def _bandwidth_estimate(points: np.ndarray, rng: np.random.Generator) -> tuple[float, int]:
    """Median pairwise Euclidean distance of a deterministic point subsample."""
    n = int(points.shape[0])
    if n < 2:
        return 0.0, n
    if n > BANDWIDTH_MAX_POINTS:
        idx = rng.choice(n, size=BANDWIDTH_MAX_POINTS, replace=False)
        idx.sort()
        points = points[idx]
    distances = pdist(points, metric="euclidean")
    if distances.size == 0:
        return 0.0, int(points.shape[0])
    return float(np.median(distances)), int(points.shape[0])


def _mean_kernel(x: np.ndarray, y: np.ndarray, bandwidth: float, chunk: int) -> float:
    """Mean of k(x_i, y_j) over all pairs, k = exp(-d^2 / (2 bw^2))."""
    m = int(x.shape[0])
    n = int(y.shape[0])
    if m == 0 or n == 0:
        return 0.0
    x2 = np.einsum("ij,ij->i", x, x)
    y2 = np.einsum("ij,ij->i", y, y)
    chunk = max(1, int(chunk))
    total = 0.0
    if bandwidth > 0.0:
        factor = -0.5 / (bandwidth * bandwidth)
        for start in range(0, m, chunk):
            xb = x[start : start + chunk]
            d2 = x2[start : start + chunk, None] + y2[None, :] - 2.0 * (xb @ y.T)
            np.maximum(d2, 0.0, out=d2)
            d2 *= factor
            np.exp(d2, out=d2)
            total += float(d2.sum())
    else:
        # Degenerate bandwidth: the kernel collapses to the identity.
        for start in range(0, m, chunk):
            xb = x[start : start + chunk]
            d2 = cdist(xb, y, metric="sqeuclidean")
            total += float(np.count_nonzero(d2 == 0.0))
    return total / (m * n)


def _mean_kernel_bb(b: np.ndarray, bandwidth: float, chunk: int) -> float:
    """Mean K(b_i, b_j); cached by the bootstrap for a fixed reference."""
    return _mean_kernel(b, b, bandwidth, chunk)


def _mmd2_from_samples(
    a: np.ndarray, b: np.ndarray, bandwidth: float, chunk: int
) -> float:
    mean_aa = _mean_kernel(a, a, bandwidth, chunk)
    mean_bb = _mean_kernel(b, b, bandwidth, chunk)
    mean_ab = _mean_kernel(a, b, bandwidth, chunk)
    return float(mean_aa + mean_bb - 2.0 * mean_ab)


def _empty_mmd2(
    dim: int, seed: int, bandwidth: float | None, n_a: int, n_b: int
) -> dict[str, Any]:
    return {
        "mmd2": None,
        "bandwidth": bandwidth,
        "n_a": int(n_a),
        "n_b": int(n_b),
        "estimator": "biased",
        "kernel": "gaussian",
        "seed": int(seed),
        "bandwidth_n": 0,
        "dim": int(dim),
    }


def mmd2(
    a: Any,
    b: Any,
    *,
    seed: int,
    max_points: int = 20000,
    chunk: int = 2048,
) -> dict[str, Any]:
    """Biased MMD^2 with a Gaussian kernel for arbitrary [N, D] arrays.

    The bandwidth is the median pairwise Euclidean distance of the truth-side
    (b) subsample.  When more than max_points points are supplied the arrays
    are subsampled without replacement using default_rng(seed); the same seed
    therefore gives the same result.
    """
    if int(max_points) < 1:
        raise ValueError("max_points must be >= 1")
    rng = np.random.default_rng(seed)
    a_arr = _prepare_mmd_points(a, int(max_points), rng)
    b_arr = _prepare_mmd_points(b, int(max_points), rng)
    n_a = int(a_arr.shape[0])
    n_b = int(b_arr.shape[0])
    dim = int(b_arr.shape[1]) if b_arr.ndim == 2 else 0
    if n_a > 0 and int(a_arr.shape[1]) != dim:
        raise ValueError("a and b must have the same number of columns")
    if n_a == 0 or n_b == 0:
        return _empty_mmd2(dim, int(seed), None, n_a, n_b)
    bandwidth, bandwidth_n = _bandwidth_estimate(b_arr, rng)
    value = _mmd2_from_samples(a_arr, b_arr, bandwidth, int(chunk))
    return {
        "mmd2": value,
        "bandwidth": bandwidth,
        "n_a": n_a,
        "n_b": n_b,
        "estimator": "biased",
        "kernel": "gaussian",
        "seed": int(seed),
        "bandwidth_n": int(bandwidth_n),
        "dim": dim,
    }


def mmd2_3d(
    a: Any,
    b: Any,
    *,
    seed: int,
    max_points: int = 20000,
    chunk: int = 2048,
) -> dict[str, Any]:
    """Thin wrapper of mmd2 that requires three columns."""
    result = mmd2(a, b, seed=seed, max_points=max_points, chunk=chunk)
    if result["dim"] not in (0, 3):
        raise ValueError("mmd2_3d expects arrays with exactly 3 columns")
    return result


# ---------------------------------------------------------------------------
# Comparison of cell populations
# ---------------------------------------------------------------------------


def _components(values: Any, n_expected: int | None = None) -> tuple[dict[str, np.ndarray], int]:
    """Normalise the residual container to a dict of r_k/d_eta/d_phi arrays."""
    if isinstance(values, Mapping):
        missing = [key for key in COMPONENTS if key not in values]
        if missing:
            raise KeyError("missing residual components: " + repr(missing))
        out = {key: _as_1d_float(values[key]) for key in COMPONENTS}
    elif isinstance(values, (tuple, list)) and len(values) == 3:
        out = {key: _as_1d_float(component) for key, component in zip(COMPONENTS, values)}
    else:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 3:
            out = {key: arr[:, i] for i, key in enumerate(COMPONENTS)}
        else:
            raise TypeError(
                "residuals must be a mapping with keys r_k/d_eta/d_phi, "
                "a sequence of three arrays, or an [N, 3] array"
            )
    lengths = {int(component.size) for component in out.values()}
    if len(lengths) != 1:
        raise ValueError("residual components must have the same length")
    n = lengths.pop()
    if n_expected is not None and n != int(n_expected):
        raise ValueError("residual arrays and cells must have the same length")
    return out, n


def _cell_float(cells: Any) -> np.ndarray:
    return np.asarray(cells, dtype=np.float64).reshape(-1)


def _finite_masks(components: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: np.isfinite(components[key]) for key in COMPONENTS}


def _cloud(
    components: Mapping[str, np.ndarray],
    mask: np.ndarray,
    finite_masks: Mapping[str, np.ndarray],
) -> np.ndarray:
    keep = mask.copy()
    for key in COMPONENTS:
        keep &= finite_masks[key]
    if not np.any(keep):
        return np.empty((0, len(COMPONENTS)), dtype=np.float64)
    return np.column_stack([components[key][keep] for key in COMPONENTS])


def _median_max_min(values: Sequence[float | None]) -> dict[str, float | None]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"median": None, "max": None, "min": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
    }


def _median_max(values: Sequence[float | None]) -> dict[str, float | None]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"median": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {"median": float(np.median(arr)), "max": float(np.max(arr))}


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def compare_cells(
    model_res: Any,
    truth_res: Any,
    model_cells: Any,
    truth_cells: Any,
    grid: GridSpec,
    *,
    seed: int,
    mmd_max_points: int = 20000,
) -> dict[str, Any]:
    """Compare model and truth residuals cell by cell (single MMD^2 per cell)."""
    model, n_model = _components(model_res)
    truth, n_truth = _components(truth_res)
    model_cell = _cell_float(model_cells)
    truth_cell = _cell_float(truth_cells)
    if model_cell.size != n_model:
        raise ValueError("model_cells must match model residual length")
    if truth_cell.size != n_truth:
        raise ValueError("truth_cells must match truth residual length")

    model_finite = _finite_masks(model)
    truth_finite = _finite_masks(truth)

    entries: list[dict[str, Any]] = []
    offsets: list[float | None] = []
    widths: list[float | None] = []
    d_f3s: list[float | None] = []
    d_f5s: list[float | None] = []
    ks_by_component: dict[str, list[float | None]] = {key: [] for key in COMPONENTS}
    mmd_values: list[float | None] = []

    for cell in range(grid.n_cells):
        truth_mask = truth_cell == float(cell)
        truth_n = int(np.count_nonzero(truth_mask & truth_finite["r_k"]))
        if truth_n == 0:
            continue
        model_mask = model_cell == float(cell)
        model_n = int(np.count_nonzero(model_mask & model_finite["r_k"]))

        truth_stats = {
            key: _stats_from_finite(truth[key][truth_mask]) for key in COMPONENTS
        }
        model_stats = {
            key: _stats_from_finite(model[key][model_mask]) for key in COMPONENTS
        }

        truth_rk = truth_stats["r_k"]
        model_rk = model_stats["r_k"]
        if (
            model_rk["med"] is not None
            and truth_rk["med"] is not None
            and truth_rk["sigma68"] is not None
            and truth_rk["sigma68"] > 0.0
        ):
            offset = float((model_rk["med"] - truth_rk["med"]) / truth_rk["sigma68"])
            width = float(model_rk["sigma68"] / truth_rk["sigma68"])
        else:
            offset = None
            width = None

        if model_rk["f3"] is not None and truth_rk["f3"] is not None:
            d_f3 = float(model_rk["f3"] - truth_rk["f3"])
            d_f5 = float(model_rk["f5"] - truth_rk["f5"])
        else:
            d_f3 = None
            d_f5 = None

        ks: dict[str, Any] = {}
        for key in COMPONENTS:
            ks[key] = ks_1d(model[key][model_mask], truth[key][truth_mask])
            ks_by_component[key].append(ks[key]["statistic"])

        model_cloud = _cloud(model, model_mask, model_finite)
        truth_cloud = _cloud(truth, truth_mask, truth_finite)
        mmd = mmd2(model_cloud, truth_cloud, seed=seed, max_points=mmd_max_points)
        mmd_values.append(mmd["mmd2"])

        offsets.append(offset)
        widths.append(width)
        d_f3s.append(d_f3)
        d_f5s.append(d_f5)

        entries.append(
            {
                "cell": cell,
                "label": grid.cell_label(cell),
                "N_truth": truth_n,
                "N_model": model_n,
                "offset": offset,
                "width": width,
                "d_f3": d_f3,
                "d_f5": d_f5,
                "ks": ks,
                "mmd2": mmd,
            }
        )

    summary = {
        "offset": _median_max_min(offsets),
        "width": _median_max_min(widths),
        "d_f3": _median_max_min(d_f3s),
        "d_f5": _median_max_min(d_f5s),
        "ks_mean": {key: _mean_or_none(ks_by_component[key]) for key in COMPONENTS},
        "mmd2": _median_max(mmd_values),
    }
    return {"grid": grid.name, "cells": entries, "summary": summary}


# ---------------------------------------------------------------------------
# Bootstrap / zero reference
# ---------------------------------------------------------------------------


def _mean_std(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def _median_or_none(values: Sequence[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.median(np.asarray(vals, dtype=np.float64)))


def _bootstrap_distribution(
    reference_res: Any,
    reference_cells: Any,
    source_res: Any,
    source_cells: Any,
    grid: GridSpec,
    *,
    n_boot: int,
    seed: int,
    event_key: Any | None,
    mmd_max_points: int,
) -> dict[str, Any]:
    """Event-level (or row-level) bootstrap with a fixed reference sample."""
    reference, n_reference = _components(reference_res)
    source, n_source = _components(source_res)
    ref_cell = _cell_float(reference_cells)
    src_cell = _cell_float(source_cells)
    if ref_cell.size != n_reference:
        raise ValueError("reference cells must match reference residual length")
    if src_cell.size != n_source:
        raise ValueError("source cells must match source residual length")
    if int(n_boot) < 1:
        raise ValueError("n_boot must be >= 1")

    if event_key is None:
        resampling_unit = "row"
        n_events = n_source
        inverse = np.arange(n_source, dtype=np.int64)
    else:
        event_arr = np.asarray(event_key).reshape(-1)
        if event_arr.size != n_source:
            raise ValueError("event_key must match source residual length")
        _, inverse = np.unique(event_arr, return_inverse=True)
        inverse = inverse.astype(np.int64)
        n_events = int(inverse.max()) + 1 if inverse.size else 0
        resampling_unit = "event"

    ref_finite = _finite_masks(reference)
    src_finite = _finite_masks(source)

    present_cells = [
        cell
        for cell in range(grid.n_cells)
        if np.count_nonzero((ref_cell == float(cell)) & ref_finite["r_k"]) > 0
    ]

    ref_rows: dict[int, dict[str, np.ndarray]] = {}
    src_rows: dict[int, dict[str, np.ndarray]] = {}
    ref_stats: dict[int, dict[str, dict[str, Any]]] = {}
    ref_clouds: dict[int, np.ndarray] = {}
    ref_bandwidth: dict[int, float | None] = {}
    ref_mean_bb: dict[int, float | None] = {}
    ref_mmd_n: dict[int, int] = {}
    src_clouds: dict[int, np.ndarray] = {}
    src_cloud_events: dict[int, np.ndarray] = {}

    for cell in present_cells:
        ref_mask = ref_cell == float(cell)
        src_mask = src_cell == float(cell)
        ref_rows[cell] = {
            key: np.flatnonzero(ref_mask & ref_finite[key]) for key in COMPONENTS
        }
        src_rows[cell] = {
            key: np.flatnonzero(src_mask & src_finite[key]) for key in COMPONENTS
        }
        ref_stats[cell] = {
            key: _stats_from_finite(reference[key][ref_rows[cell][key]])
            for key in COMPONENTS
        }

        cloud_mask = (
            ref_mask
            & ref_finite["r_k"]
            & ref_finite["d_eta"]
            & ref_finite["d_phi"]
        )
        cloud_rows = np.flatnonzero(cloud_mask)
        if cloud_rows.size > 0:
            cloud = np.column_stack(
                [reference[key][cloud_rows] for key in COMPONENTS]
            )
            bw_rng = np.random.default_rng([int(seed), int(cell), 0])
            bandwidth, _ = _bandwidth_estimate(cloud, bw_rng)
            n_keep = min(int(cloud.shape[0]), int(mmd_max_points))
            if int(cloud.shape[0]) > n_keep:
                idx = bw_rng.choice(int(cloud.shape[0]), size=n_keep, replace=False)
                idx.sort()
                cloud = cloud[idx]
            ref_clouds[cell] = cloud
            ref_bandwidth[cell] = bandwidth
            ref_mmd_n[cell] = int(cloud.shape[0])
            ref_mean_bb[cell] = _mean_kernel_bb(cloud, bandwidth, 2048)
        else:
            ref_clouds[cell] = np.empty((0, len(COMPONENTS)), dtype=np.float64)
            ref_bandwidth[cell] = None
            ref_mean_bb[cell] = None
            ref_mmd_n[cell] = 0

        src_cloud_mask = (
            src_mask
            & src_finite["r_k"]
            & src_finite["d_eta"]
            & src_finite["d_phi"]
        )
        src_cloud_rows = np.flatnonzero(src_cloud_mask)
        if src_cloud_rows.size > 0:
            src_clouds[cell] = np.column_stack(
                [source[key][src_cloud_rows] for key in COMPONENTS]
            )
            src_cloud_events[cell] = inverse[src_cloud_rows]
        else:
            src_clouds[cell] = np.empty((0, len(COMPONENTS)), dtype=np.float64)
            src_cloud_events[cell] = np.empty(0, dtype=np.int64)

    src_values: dict[int, dict[str, np.ndarray]] = {}
    src_events: dict[int, dict[str, np.ndarray]] = {}
    for cell in present_cells:
        src_values[cell] = {}
        src_events[cell] = {}
        for key in COMPONENTS:
            rows = src_rows[cell][key]
            src_values[cell][key] = source[key][rows]
            src_events[cell][key] = inverse[rows]

    pvals = (
        np.full(n_events, 1.0 / n_events, dtype=np.float64)
        if n_events
        else np.empty(0, dtype=np.float64)
    )
    rng = np.random.default_rng(seed)

    per_cell_values: dict[int, dict[str, list[float | None]]] = {
        cell: {
            "offset": [],
            "width": [],
            "d_f3": [],
            "d_f5": [],
            "ks_r_k": [],
            "ks_d_eta": [],
            "ks_d_phi": [],
            "mmd2": [],
            "n_a": [],
        }
        for cell in present_cells
    }
    per_metric_values: dict[str, list[float | None]] = {
        key: []
        for key in (
            "offset",
            "width",
            "d_f3",
            "d_f5",
            "ks_mean_r_k",
            "ks_mean_d_eta",
            "ks_mean_d_phi",
            "mmd2",
        )
    }

    for boot in range(int(n_boot)):
        counts = (
            rng.multinomial(n_events, pvals)
            if n_events
            else np.empty(0, dtype=np.int64)
        )
        boot_offsets: list[float | None] = []
        boot_widths: list[float | None] = []
        boot_f3: list[float | None] = []
        boot_f5: list[float | None] = []
        boot_ks: dict[str, list[float | None]] = {key: [] for key in COMPONENTS}
        boot_mmd: list[float | None] = []

        for cell in present_cells:
            bootstrap_stats: dict[str, dict[str, Any]] = {}
            for key in COMPONENTS:
                repeats = counts[src_events[cell][key]]
                values = np.repeat(src_values[cell][key], repeats)
                bootstrap_stats[key] = _stats_from_finite(values)

            reference_rk = ref_stats[cell]["r_k"]
            boot_rk = bootstrap_stats["r_k"]
            if (
                boot_rk["med"] is not None
                and reference_rk["med"] is not None
                and reference_rk["sigma68"] is not None
                and reference_rk["sigma68"] > 0.0
            ):
                offset = float(
                    (boot_rk["med"] - reference_rk["med"]) / reference_rk["sigma68"]
                )
                width = float(boot_rk["sigma68"] / reference_rk["sigma68"])
            else:
                offset = None
                width = None
            if boot_rk["f3"] is not None and reference_rk["f3"] is not None:
                d_f3 = float(boot_rk["f3"] - reference_rk["f3"])
                d_f5 = float(boot_rk["f5"] - reference_rk["f5"])
            else:
                d_f3 = None
                d_f5 = None

            for key in COMPONENTS:
                ks = ks_1d(
                    np.repeat(src_values[cell][key], counts[src_events[cell][key]]),
                    reference[key][ref_rows[cell][key]],
                )
                boot_ks[key].append(ks["statistic"])

            mmd_value: float | None = None
            n_a = 0
            cloud = src_clouds[cell]
            if cloud.shape[0] > 0 and ref_mmd_n[cell] > 0:
                cloud_boot = np.repeat(cloud, counts[src_cloud_events[cell]], axis=0)
                if cloud_boot.shape[0] > 0:
                    n_keep = min(int(cloud_boot.shape[0]), int(mmd_max_points))
                    if int(cloud_boot.shape[0]) > n_keep:
                        sample_rng = np.random.default_rng(
                            [int(seed), int(cell), int(boot) + 1]
                        )
                        idx = sample_rng.choice(
                            int(cloud_boot.shape[0]), size=n_keep, replace=False
                        )
                        idx.sort()
                        cloud_boot = cloud_boot[idx]
                    n_a = int(cloud_boot.shape[0])
                    bandwidth = ref_bandwidth[cell]
                    mean_bb = ref_mean_bb[cell]
                    if bandwidth is not None and mean_bb is not None:
                        mean_aa = _mean_kernel(cloud_boot, cloud_boot, bandwidth, 2048)
                        mean_ab = _mean_kernel(
                            cloud_boot, ref_clouds[cell], bandwidth, 2048
                        )
                        mmd_value = float(mean_aa + mean_bb - 2.0 * mean_ab)

            per_cell_values[cell]["offset"].append(offset)
            per_cell_values[cell]["width"].append(width)
            per_cell_values[cell]["d_f3"].append(d_f3)
            per_cell_values[cell]["d_f5"].append(d_f5)
            per_cell_values[cell]["ks_r_k"].append(boot_ks["r_k"][-1])
            per_cell_values[cell]["ks_d_eta"].append(boot_ks["d_eta"][-1])
            per_cell_values[cell]["ks_d_phi"].append(boot_ks["d_phi"][-1])
            per_cell_values[cell]["mmd2"].append(mmd_value)
            per_cell_values[cell]["n_a"].append(float(n_a))

            boot_offsets.append(offset)
            boot_widths.append(width)
            boot_f3.append(d_f3)
            boot_f5.append(d_f5)
            boot_mmd.append(mmd_value)

        per_metric_values["offset"].append(_median_or_none(boot_offsets))
        per_metric_values["width"].append(_median_or_none(boot_widths))
        per_metric_values["d_f3"].append(_median_or_none(boot_f3))
        per_metric_values["d_f5"].append(_median_or_none(boot_f5))
        per_metric_values["ks_mean_r_k"].append(_mean_or_none(boot_ks["r_k"]))
        per_metric_values["ks_mean_d_eta"].append(_mean_or_none(boot_ks["d_eta"]))
        per_metric_values["ks_mean_d_phi"].append(_mean_or_none(boot_ks["d_phi"]))
        per_metric_values["mmd2"].append(_median_or_none(boot_mmd))

    per_metric: dict[str, Any] = {}
    for key, values in per_metric_values.items():
        mean, std = _mean_std(values)
        per_metric[key] = {"mean": mean, "std": std, "values": values}

    per_cell: list[dict[str, Any]] = []
    for cell in present_cells:
        entry: dict[str, Any] = {"cell": cell, "label": grid.cell_label(cell)}
        for key in ("offset", "width", "d_f3", "d_f5"):
            mean, std = _mean_std(per_cell_values[cell][key])
            entry[key] = {"mean": mean, "std": std}
        entry["ks_mean"] = {}
        for key in COMPONENTS:
            mean, std = _mean_std(per_cell_values[cell]["ks_" + key])
            entry["ks_mean"][key] = {"mean": mean, "std": std}
        mmd_mean, mmd_std = _mean_std(per_cell_values[cell]["mmd2"])
        n_a_mean, _ = _mean_std(per_cell_values[cell]["n_a"])
        entry["mmd2"] = {
            "mean": mmd_mean,
            "std": mmd_std,
            "n_a_mean": n_a_mean,
            "n_b": ref_mmd_n[cell],
        }
        per_cell.append(entry)

    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "resampling_unit": resampling_unit,
        "per_metric": per_metric,
        "per_cell": per_cell,
        "mmd_max_points": int(mmd_max_points),
        "bandwidth_max_points": BANDWIDTH_MAX_POINTS,
        "n_events": int(n_events),
        "n_rows_source": int(n_source),
        "n_rows_reference": int(n_reference),
    }


def bootstrap_perfect_model(
    truth_values: Any,
    truth_cells: Any,
    grid: GridSpec,
    *,
    n_boot: int = 50,
    seed: int,
    event_key: Any | None = None,
    mmd_max_points: int = 5000,
) -> dict[str, Any]:
    """Perfect-model bootstrap: resample truth, compare against fixed truth."""
    return _bootstrap_distribution(
        truth_values,
        truth_cells,
        truth_values,
        truth_cells,
        grid,
        n_boot=n_boot,
        seed=seed,
        event_key=event_key,
        mmd_max_points=mmd_max_points,
    )


def zero_reference(
    truth_a: Any,
    truth_b: Any,
    cells_a: Any,
    cells_b: Any,
    grid: GridSpec,
    *,
    n_boot: int = 50,
    seed: int,
    event_key_a: Any | None = None,
    event_key_b: Any | None = None,
    mmd_max_points: int = 5000,
) -> dict[str, Any]:
    """Two-half zero reference plus an event-level perfect-model bootstrap.

    a_to_b is compare_cells(truth_a, truth_b) (a treated as model, b as
    reference); b_to_a is the reverse.  The bootstrap resamples truth_b events
    and compares them against the fixed truth_a sample.
    """
    del event_key_a  # only the resampled source needs event keys
    halves = {
        "a_to_b": compare_cells(
            truth_a,
            truth_b,
            cells_a,
            cells_b,
            grid,
            seed=seed,
            mmd_max_points=mmd_max_points,
        ),
        "b_to_a": compare_cells(
            truth_b,
            truth_a,
            cells_b,
            cells_a,
            grid,
            seed=seed,
            mmd_max_points=mmd_max_points,
        ),
    }
    bootstrap = _bootstrap_distribution(
        truth_a,
        cells_a,
        truth_b,
        cells_b,
        grid,
        n_boot=n_boot,
        seed=seed,
        event_key=event_key_b,
        mmd_max_points=mmd_max_points,
    )
    split_rule = (
        "val is defined by event % 10 == 1; within val event % 2 is constant in "
        "sim12353 (all events odd), so the two halves are defined by "
        "(event % 20) < 10 (event % 20 == 1) versus (event % 20) >= 10 "
        "(event % 20 == 11); bootstrap resamples events of truth_b with "
        "replacement and compares them against the fixed truth_a sample."
    )
    return {
        "halves": halves,
        "bootstrap": bootstrap,
        "seeds": {
            "seed": int(seed),
            "halves": int(seed),
            "bootstrap": int(seed),
            "mmd": int(seed),
        },
        "split_rule": split_rule,
    }


# ---------------------------------------------------------------------------
# Conditional profiles
# ---------------------------------------------------------------------------


def _valid_cells(cells: Any, grid: GridSpec) -> tuple[np.ndarray, np.ndarray]:
    cell_float = _cell_float(cells)
    valid = np.isfinite(cell_float) & (cell_float >= 0) & (cell_float < grid.n_cells)
    return cell_float, valid


def profiles(
    values: Any,
    cells: Any,
    grid: GridSpec,
    *,
    phi: Any,
    eta_edges: Any,
    n_phi_bins: int = 12,
) -> dict[str, Any]:
    """Conditional profiles of values versus gen pT, gen |eta| and gen phi.

    pt uses the grid pT bins split by charge, eta the grid |eta| bins split by
    charge, and phi the n_phi_bins phi bins split by the eta_edges main |eta|
    bins and charge.
    """
    vals = _as_1d_float(values)
    cell_float, valid = _valid_cells(cells, grid)
    phi_vals = _as_1d_float(phi)
    if not (vals.size == cell_float.size == phi_vals.size):
        raise ValueError("values, cells and phi must have the same length")
    edges = np.asarray(eta_edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("eta_edges must be a strictly increasing 1-D sequence")
    if int(n_phi_bins) < 1:
        raise ValueError("n_phi_bins must be >= 1")

    keep = valid & np.isfinite(vals) & np.isfinite(phi_vals)
    vals = vals[keep]
    cell_int = cell_float[keep].astype(np.int64)
    phi_vals = phi_vals[keep]

    base = cell_int // 2
    eta_bin = base // grid.n_pt
    pt_bin = base % grid.n_pt
    charge = np.where(cell_int % 2 == 0, 1, -1).astype(np.int64)

    pt_entries: list[dict[str, Any]] = []
    for q in (1, -1):
        for j in range(grid.n_pt):
            mask = (charge == q) & (pt_bin == j)
            pt_entries.append(
                {
                    "bin": j,
                    "range": grid.pt_range(j),
                    "q": int(q),
                    **_stats_from_finite(vals[mask]),
                }
            )

    eta_entries: list[dict[str, Any]] = []
    for q in (1, -1):
        for i in range(grid.n_eta):
            mask = (charge == q) & (eta_bin == i)
            eta_entries.append(
                {
                    "bin": i,
                    "range": grid.eta_range(i),
                    "q": int(q),
                    **_stats_from_finite(vals[mask]),
                }
            )

    phi_edges = np.linspace(-np.pi, np.pi, int(n_phi_bins) + 1)
    phi_folded = _fold_phi(phi_vals)
    phi_bin = np.searchsorted(phi_edges[1:-1], phi_folded, side="right")

    grid_eta = np.asarray(grid.eta_edges, dtype=np.float64)
    midpoints = 0.5 * (grid_eta[:-1] + grid_eta[1:])
    main_eta_bin = np.searchsorted(edges[1:-1], midpoints, side="right")
    main_eta_bin = np.where(
        (midpoints >= edges[0]) & (midpoints < edges[-1]), main_eta_bin, -1
    )
    cell_main_eta = (
        main_eta_bin[eta_bin] if eta_bin.size else np.empty(0, dtype=np.int64)
    )

    phi_entries: list[dict[str, Any]] = []
    for eta_main in range(edges.size - 1):
        for q in (1, -1):
            for b in range(int(n_phi_bins)):
                mask = (cell_main_eta == eta_main) & (charge == q) & (phi_bin == b)
                phi_entries.append(
                    {
                        "eta_bin": eta_main,
                        "q": int(q),
                        "bin": b,
                        "range": [float(phi_edges[b]), float(phi_edges[b + 1])],
                        **_stats_from_finite(vals[mask]),
                    }
                )

    return {"pt": pt_entries, "eta": eta_entries, "phi": phi_entries}


# ---------------------------------------------------------------------------
# Two-muon pair metrics
# ---------------------------------------------------------------------------


def pair_metrics(
    r_k: Any,
    pair_i: Any,
    pair_j: Any,
    *,
    seed: int,
    mmd_max_points: int = 20000,
    reference_r_k: Any | None = None,
) -> dict[str, Any]:
    """Pearson correlation and optional 2-D MMD^2 for paired muons.

    pair_i/pair_j are row indices of an already built pair list (i != j).
    n_pairs counts candidate pairs, n_used the pairs with finite r_k (and
    finite reference, when supplied) on both sides.
    """
    values = _as_1d_float(r_k)
    i_arr = np.asarray(pair_i, dtype=np.int64).reshape(-1)
    j_arr = np.asarray(pair_j, dtype=np.int64).reshape(-1)
    if i_arr.size != j_arr.size:
        raise ValueError("pair_i and pair_j must have the same length")
    reference = None
    if reference_r_k is not None:
        reference = _as_1d_float(reference_r_k)
        if reference.size != values.size:
            raise ValueError("reference_r_k must match r_k length")

    candidate = (
        (i_arr != j_arr)
        & (i_arr >= 0)
        & (i_arr < values.size)
        & (j_arr >= 0)
        & (j_arr < values.size)
    )
    i_c = i_arr[candidate]
    j_c = j_arr[candidate]
    finite = np.isfinite(values[i_c]) & np.isfinite(values[j_c])
    if reference is not None:
        finite &= np.isfinite(reference[i_c]) & np.isfinite(reference[j_c])
    i_used = i_c[finite]
    j_used = j_c[finite]
    n_pairs = int(candidate.sum())
    n_used = int(i_used.size)

    pearson: float | None = None
    if n_used >= 2:
        x = values[i_used]
        y = values[j_used]
        if np.std(x) > 0.0 and np.std(y) > 0.0:
            pearson = float(np.corrcoef(x, y)[0, 1])

    mmd_result: dict[str, Any] | None = None
    if reference is not None and n_used > 0:
        model_cloud = np.column_stack([values[i_used], values[j_used]])
        reference_cloud = np.column_stack([reference[i_used], reference[j_used]])
        mmd_result = mmd2(
            model_cloud,
            reference_cloud,
            seed=seed,
            max_points=mmd_max_points,
        )
        mmd_result["dim"] = 2

    return {
        "n_pairs": n_pairs,
        "n_used": n_used,
        "seed": int(seed),
        "pearson": pearson,
        "mmd2": mmd_result,
    }

# ---------------------------------------------------------------------------
# v2 (T7a J3): symmetric zero reference and the G2 metric suite
#
# PREREG_G2.md sections 4.1/4.2 define the G2 metrics on a symmetric split: the
# model is applied to the A half of the events and compared with the B half of
# the truth, while the zero reference compares A-half truth with B-half truth.
# Both halves are resampled by event in the bootstrap, so the zero reference
# carries the same two-sample variance as the model comparison.
#
# The v1 API above is frozen and unchanged.  Everything below is numpy/scipy
# only (no torch import); event bootstrap draws are shared between the model
# and zero-reference metrics of one bootstrap stream.
# ---------------------------------------------------------------------------

G2_HALF_MODULO = 20
G2_HALF_A_VALUE = 1
G2_HALF_B_VALUE = 11
G2_N_PHI_BINS = 12
G2_Z_THRESHOLD = 3.0
G2_C2_MAX_CHI2_PER_NDF = 2.0
G2_MMD_MAX_POINTS = 5000
G2_N_BOOT = 50
G2_MMD_BLOCK = 1024
G2_TAIL_KS = (3.0, 5.0)
G2_PHI_RULE = (
    "12 equal-width bins covering [-pi, pi): edges = linspace(-pi, pi, 13); "
    "phi is folded with _fold_phi (result in (-pi, pi]) and +pi is mapped to "
    "-pi, so every bin is left-closed; "
    "index = searchsorted(edges, phi, side='right') - 1"
)


def half_selection(
    event: Any,
    *,
    modulo: int = G2_HALF_MODULO,
    a_value: int = G2_HALF_A_VALUE,
    b_value: int = G2_HALF_B_VALUE,
) -> dict[str, Any]:
    """Split rows into the A/B event halves (PREREG_G2 4.1).

    The split is by the literal event number: A = event % modulo == a_value,
    B = event % modulo == b_value.  It does not depend on the dataset split
    column, which is what the cross-process sets need.  The residue values
    actually present in each half are reported so that every evaluation JSON
    records the realised split.
    """
    ev = np.asarray(event, dtype=np.int64).reshape(-1)
    residue = np.mod(ev, int(modulo))
    mask_a = residue == int(a_value)
    mask_b = residue == int(b_value)
    values_a = np.unique(residue[mask_a]).astype(np.int64).tolist()
    values_b = np.unique(residue[mask_b]).astype(np.int64).tolist()
    return {
        "modulo": int(modulo),
        "a_value": int(a_value),
        "b_value": int(b_value),
        "mask_a": mask_a,
        "mask_b": mask_b,
        "n_rows": int(ev.size),
        "n_a": int(mask_a.sum()),
        "n_b": int(mask_b.sum()),
        "residues_present_a": [int(x) for x in values_a],
        "residues_present_b": [int(x) for x in values_b],
        "realised_split": bool(
            values_a == [int(a_value)] and values_b == [int(b_value)]
        ),
        "rule": (
            "A: event %% %d == %d; B: event %% %d == %d (literal event number, "
            "independent of the dataset split column)"
            % (int(modulo), int(a_value), int(modulo), int(b_value))
        ),
    }


def event_identity(
    run: Any,
    luminosity_block: Any,
    event: Any,
) -> dict[str, Any]:
    """Compact bootstrap event key from the unique (run, lumi, event) triple.

    The event number alone can repeat across runs/luminosity blocks, so the
    bootstrap resampling unit is the triple.  Returns an int64 event_key per
    row (0 .. n_events-1), the number of unique triples, the number of event
    numbers that map to more than one triple, and the row multiplicity
    statistics.  The event % 20 splitting still uses the literal event number.
    """
    run_a = np.asarray(run, dtype=np.int64).reshape(-1)
    lum_a = np.asarray(luminosity_block, dtype=np.int64).reshape(-1)
    ev_a = np.asarray(event, dtype=np.int64).reshape(-1)
    if not (run_a.size == lum_a.size == ev_a.size):
        raise ValueError("run, luminosityBlock and event must have equal length")
    n = int(run_a.size)
    if n == 0:
        return {
            "event_key": np.zeros(0, dtype=np.int64),
            "n_rows": 0,
            "n_events": 0,
            "n_unique_event_numbers": 0,
            "n_event_numbers_with_multiple_keys": 0,
            "n_rows_in_multi_key_event_numbers": 0,
            "max_rows_per_event": 0,
            "n_events_with_multiple_rows": 0,
            "mean_rows_per_event": 0.0,
            "collision_fraction": 0.0,
            "identity": "(run, luminosityBlock, event)",
        }
    order = np.lexsort((ev_a, lum_a, run_a))
    r_s = run_a[order]
    l_s = lum_a[order]
    e_s = ev_a[order]
    new = np.ones(n, dtype=bool)
    new[1:] = (r_s[1:] != r_s[:-1]) | (l_s[1:] != l_s[:-1]) | (e_s[1:] != e_s[:-1])
    n_events = int(new.sum())
    event_key = np.empty(n, dtype=np.int64)
    event_key[order] = np.cumsum(new, dtype=np.int64) - 1
    e_u = e_s[new]
    ev_numbers, ev_counts = np.unique(e_u, return_counts=True)
    multi = ev_counts > 1
    n_multi = int(multi.sum())
    if n_multi:
        rows_in_multi = int(np.isin(ev_a, ev_numbers[multi]).sum())
    else:
        rows_in_multi = 0
    rows_per_event = np.bincount(event_key, minlength=n_events)
    return {
        "event_key": event_key,
        "n_rows": n,
        "n_events": n_events,
        "n_unique_event_numbers": int(ev_numbers.size),
        "n_event_numbers_with_multiple_keys": n_multi,
        "n_rows_in_multi_key_event_numbers": rows_in_multi,
        "max_rows_per_event": int(rows_per_event.max()),
        "n_events_with_multiple_rows": int((rows_per_event > 1).sum()),
        "mean_rows_per_event": float(n / n_events),
        "collision_fraction": (
            float(n_multi / ev_numbers.size) if ev_numbers.size else 0.0
        ),
        "identity": "(run, luminosityBlock, event)",
        "split_note": (
            "event % 20 halves use the literal event number; the bootstrap "
            "resamples by event_key"
        ),
    }


def phi_bin_index(phi: Any, *, n_bins: int = G2_N_PHI_BINS) -> dict[str, Any]:
    """12 equal-width phi bins in [-pi, pi) (PREREG_G2 4.2 C2).

    Returns bin indices (-1 for non-finite phi) plus the frozen edge list and
    a textual rule, so every output can record the binning.
    """
    nb = int(n_bins)
    if nb < 1:
        raise ValueError("n_bins must be >= 1")
    folded = _fold_phi(phi)
    folded = np.where(folded >= np.pi, -np.pi, folded)
    edges = np.linspace(-np.pi, np.pi, nb + 1)
    index = np.searchsorted(edges, folded, side="right") - 1
    index = np.clip(index, 0, nb - 1)
    index = np.where(np.isfinite(folded), index, -1).astype(np.int64)
    return {
        "index": index,
        "edges": [float(x) for x in edges],
        "n_bins": nb,
        "rule": G2_PHI_RULE,
    }


def cell_eta_charge(cells: Any, grid: GridSpec) -> dict[str, Any]:
    """|eta| main bin and charge from a frozen cell index (0..n_cells-1)."""
    c = np.asarray(cells, dtype=np.int64).reshape(-1)
    inside = (c >= 0) & (c < grid.n_cells)
    safe = np.where(inside, c, 0)
    q = np.where(safe % 2 == 0, 1, -1)
    eta_bin = (safe // 2) // grid.n_pt
    return {
        "eta_bin": np.where(inside, eta_bin, -1).astype(np.int64),
        "pt_bin": np.where(inside, (safe // 2) % grid.n_pt, -1).astype(np.int64),
        "q": np.where(inside, q, 0).astype(np.int64),
        "inside": inside,
    }


def _mmd2_unbiased_core(
    a: np.ndarray,
    b: np.ndarray,
    bandwidth: float,
    *,
    block: int = G2_MMD_BLOCK,
) -> float | None:
    """Unbiased MMD^2 U-statistic with a Gaussian kernel (float32, blocked).

    k(x, y) = exp(-||x-y||^2 / (2 * bandwidth^2)), the same kernel as mmd2.
    Within-side terms use the 1/(n(n-1)) normalisation and remove the unit
    diagonal, i.e. the estimator is unbiased for MMD^2.  Memory stays
    O(block^2) independent of n.
    """
    a32 = np.ascontiguousarray(a, dtype=np.float32)
    b32 = np.ascontiguousarray(b, dtype=np.float32)
    if a32.ndim != 2 or b32.ndim != 2 or a32.shape[1] != b32.shape[1]:
        raise ValueError("a and b must be 2-D and have the same dimension")
    n_a = int(a32.shape[0])
    n_b = int(b32.shape[0])
    if n_a < 2 or n_b < 2:
        return None
    bw = float(bandwidth)
    if not math.isfinite(bw) or bw <= 0.0:
        return None
    inv = np.float32(-0.5 / (bw * bw))
    blk = int(block)
    if blk < 1:
        raise ValueError("block must be >= 1")

    sum_aa = 0.0
    for i in range(0, n_a, blk):
        xa = a32[i : i + blk]
        xa2 = np.einsum("ij,ij->i", xa, xa)
        for j in range(0, n_a, blk):
            xb = a32[j : j + blk]
            xb2 = np.einsum("ij,ij->i", xb, xb)
            d2 = xa2[:, None] + xb2[None, :]
            d2 -= 2.0 * (xa @ xb.T)
            np.maximum(d2, 0.0, out=d2)
            np.multiply(d2, inv, out=d2)
            np.exp(d2, out=d2)
            sum_aa += float(d2.sum(dtype=np.float64))

    sum_bb = 0.0
    for i in range(0, n_b, blk):
        xa = b32[i : i + blk]
        xa2 = np.einsum("ij,ij->i", xa, xa)
        for j in range(0, n_b, blk):
            xb = b32[j : j + blk]
            xb2 = np.einsum("ij,ij->i", xb, xb)
            d2 = xa2[:, None] + xb2[None, :]
            d2 -= 2.0 * (xa @ xb.T)
            np.maximum(d2, 0.0, out=d2)
            np.multiply(d2, inv, out=d2)
            np.exp(d2, out=d2)
            sum_bb += float(d2.sum(dtype=np.float64))

    sum_ab = 0.0
    for i in range(0, n_a, blk):
        xa = a32[i : i + blk]
        xa2 = np.einsum("ij,ij->i", xa, xa)
        for j in range(0, n_b, blk):
            xb = b32[j : j + blk]
            xb2 = np.einsum("ij,ij->i", xb, xb)
            d2 = xa2[:, None] + xb2[None, :]
            d2 -= 2.0 * (xa @ xb.T)
            np.maximum(d2, 0.0, out=d2)
            np.multiply(d2, inv, out=d2)
            np.exp(d2, out=d2)
            sum_ab += float(d2.sum(dtype=np.float64))

    h_aa = (sum_aa - n_a) / (n_a * (n_a - 1))
    h_bb = (sum_bb - n_b) / (n_b * (n_b - 1))
    h_ab = sum_ab / (n_a * n_b)
    value = float(h_aa + h_bb - 2.0 * h_ab)
    return value if math.isfinite(value) else None


def _median_pairwise_distance(points: np.ndarray) -> float:
    """Median pairwise Euclidean distance (the Gaussian median heuristic)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 0.0
    distances = pdist(pts, metric="euclidean")
    if distances.size == 0:
        return 0.0
    return float(np.median(distances))


def _subsample_rows(points: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    n = int(points.shape[0])
    if max_points <= 0 or n <= int(max_points):
        return points
    idx = rng.choice(n, size=int(max_points), replace=False)
    idx.sort()
    return points[idx]


def mmd2_unbiased(
    a: Any,
    b: Any,
    *,
    bandwidth: float | None = None,
    seed: int = SEED_DEFAULT,
    max_points: int = G2_MMD_MAX_POINTS,
    block: int = G2_MMD_BLOCK,
) -> dict[str, Any]:
    """Unbiased MMD^2 (PREREG_G2 4.2 C4) with a Gaussian kernel.

    bandwidth: shared kernel bandwidth.  When None it is estimated as the
    median pairwise distance of the reference side b (after the deterministic
    max_points subsample, so the number of points is bounded).  Callers
    comparing a model cloud with a zero-reference cloud must pass the same
    bandwidth to both calls.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape[1] != b_arr.shape[1]:
        raise ValueError("a and b must be 2-D arrays with the same dimension")
    dim = int(a_arr.shape[1])
    a_use = a_arr[np.all(np.isfinite(a_arr), axis=1)]
    b_use = b_arr[np.all(np.isfinite(b_arr), axis=1)]
    rng = np.random.default_rng(int(seed))
    a_use = _subsample_rows(a_use, int(max_points), rng)
    b_use = _subsample_rows(b_use, int(max_points), rng)
    bw = float(bandwidth) if bandwidth is not None else _median_pairwise_distance(b_use)
    value = _mmd2_unbiased_core(a_use, b_use, bw, block=block)
    return {
        "mmd2": value,
        "bandwidth": float(bw),
        "n_a": int(a_use.shape[0]),
        "n_b": int(b_use.shape[0]),
        "dim": dim,
        "estimator": "unbiased",
        "kernel": "gaussian",
        "seed": int(seed),
        "block": int(block),
        "max_points": int(max_points),
    }


def _sorted_context(values: Any, events: Any) -> dict[str, Any]:
    """Sorted (value, event) context used by the weighted bootstrap."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=np.int64).reshape(-1)
    if v.size != e.size:
        raise ValueError("values and events must have equal length")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")
    order = np.argsort(v, kind="stable")
    return {"values": v[order], "events": e[order], "n": int(v.size)}


def _weighted_quantile(
    cumulative: np.ndarray, values: np.ndarray, q: float, total: float
) -> float | None:
    if total <= 0.0 or values.size == 0:
        return None
    k = int(np.searchsorted(cumulative, float(q) * total, side="left"))
    if k >= values.size:
        k = values.size - 1
    return float(values[k])


def _weighted_stats(
    context: Mapping[str, Any],
    counts: np.ndarray,
    *,
    ref: tuple[float | None, float | None] | None = None,
) -> dict[str, Any]:
    """Bootstrap statistics of one side for one cell / phi bin.

    counts: multiplicity per compact event id (float64, length n_events).
    ref: (median, sigma68) used for the f3/f5 tails; None means the side's own
    median/sigma68.  PREREG_G2 4.2 C1 references the B-half truth statistics.
    """
    n = int(context["n"])
    if n == 0:
        return {"med": None, "sigma68": None, "f3": None, "f5": None, "n_eff": 0.0}
    w = np.asarray(counts, dtype=np.float64)[context["events"]]
    total = float(w.sum())
    if total <= 0.0:
        return {"med": None, "sigma68": None, "f3": None, "f5": None, "n_eff": 0.0}
    cumulative = np.cumsum(w)
    med = _weighted_quantile(cumulative, context["values"], 0.50, total)
    q16 = _weighted_quantile(cumulative, context["values"], 0.16, total)
    q84 = _weighted_quantile(cumulative, context["values"], 0.84, total)
    if med is None or q16 is None or q84 is None:
        return {"med": None, "sigma68": None, "f3": None, "f5": None, "n_eff": total}
    sigma68 = 0.5 * (q84 - q16)
    if ref is None:
        med_ref, sigma_ref = med, sigma68
    else:
        med_ref, sigma_ref = ref
    f3 = 0.0
    f5 = 0.0
    if (
        med_ref is not None
        and sigma_ref is not None
        and math.isfinite(float(sigma_ref))
        and float(sigma_ref) > 0.0
    ):
        deviation = np.abs(context["values"] - float(med_ref))
        f3 = float(w[deviation > 3.0 * float(sigma_ref)].sum() / total)
        f5 = float(w[deviation > 5.0 * float(sigma_ref)].sum() / total)
    return {
        "med": float(med),
        "sigma68": float(sigma68),
        "f3": float(f3),
        "f5": float(f5),
        "n_eff": float(total),
    }


def _series_moments(values: Sequence[float | None]) -> dict[str, Any]:
    """Mean / std (ddof=1) of a bootstrap series, ignoring non-finite entries."""
    arr = np.asarray(
        [v for v in values if v is not None and math.isfinite(float(v))],
        dtype=np.float64,
    )
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _series_values(values: Sequence[float | None]) -> list[float | None]:
    return [None if v is None else float(v) for v in values]


def _zscore(value: float | None, mu0: float | None, s0: float | None) -> float | None:
    if value is None or mu0 is None or s0 is None:
        return None
    s = float(s0)
    if not math.isfinite(s) or s <= 0.0:
        return None
    return float((float(value) - float(mu0)) / s)


def _cell_contexts(
    values: Any,
    cells: Any,
    event_key: Any,
    n_cells: int,
) -> list[dict[str, Any]]:
    """Per-cell sorted contexts; non-finite values and out-of-grid rows drop."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    c = np.asarray(cells, dtype=np.int64).reshape(-1)
    e = np.asarray(event_key, dtype=np.int64).reshape(-1)
    if not (v.size == c.size == e.size):
        raise ValueError("values, cells and event_key must have equal length")
    keep = np.isfinite(v) & (c >= 0) & (c < int(n_cells))
    v = v[keep]
    c = c[keep]
    e = e[keep]
    order = np.argsort(c, kind="stable")
    v = v[order]
    c = c[order]
    e = e[order]
    bounds = np.searchsorted(c, np.arange(int(n_cells) + 1))
    contexts: list[dict[str, Any]] = []
    for cell in range(int(n_cells)):
        lo = int(bounds[cell])
        hi = int(bounds[cell + 1])
        if hi <= lo:
            contexts.append({"values": np.zeros(0), "events": np.zeros(0, np.int64), "n": 0})
            continue
        sub_v = v[lo:hi]
        sub_e = e[lo:hi]
        local = np.argsort(sub_v, kind="stable")
        contexts.append({"values": sub_v[local], "events": sub_e[local], "n": int(hi - lo)})
    return contexts

def _weighted_median(context: Mapping[str, Any], counts: np.ndarray) -> float | None:
    """Event-weighted median of one bootstrap replicate (C2 uses it)."""
    if int(context["n"]) == 0:
        return None
    w = np.asarray(counts, dtype=np.float64)[context["events"]]
    total = float(w.sum())
    if total <= 0.0:
        return None
    return _weighted_quantile(np.cumsum(w), context["values"], 0.50, total)


def _combine_s0(s0_boot: float | None, floor: float | None) -> float | None:
    """PREREG_G2 4.1 f3/f5 rule: s0 = max(bootstrap sd, binomial floor)."""
    candidates = [
        float(x)
        for x in (s0_boot, floor)
        if x is not None and math.isfinite(float(x))
    ]
    if not candidates:
        return None
    return float(max(candidates))


def _value_distribution(values: Sequence[float | None]) -> dict[str, Any]:
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None,
                "min": None, "max": None, "q05": None, "q95": None}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "q05": float(np.percentile(arr, 5.0)),
        "q95": float(np.percentile(arr, 95.0)),
    }


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def g2_tail_core(
    model_res: Mapping[str, Any],
    truth_a_res: Mapping[str, Any],
    truth_b_res: Mapping[str, Any],
    cells_a: Any,
    cells_b: Any,
    event_key_a: Any,
    event_key_b: Any,
    grid: GridSpec = GRID_D4,
    *,
    seed: int = SEED_DEFAULT,
    n_boot: int = G2_N_BOOT,
    stream: int = 1,
) -> dict[str, Any]:
    """C1 (tails) and C3 (core offset/width) with a symmetric zero reference.

    model_res holds the model residuals on the A half; truth_a_res the truth
    residuals on the same rows; truth_b_res the truth residuals on the B half.
    Only r_k is used (C1/C3 are defined on r_k).

    Definitions (PREREG_G2 4.2, literal reading):
      f3/f5 of a side are computed relative to the B-half truth median and
      sigma68 of the same cell (truth-referenced); the B-half truth f3/f5 is
      the T3 R4 self-referenced value from metrics._stats_from_finite.
      delta = model_f - truth_b_f; offset = (med_model - med_b)/sigma68_b;
      width = sigma68_model / sigma68_b.
    Each bootstrap draw resamples the A half by event (both the model and the
    A-half truth values follow their events) and the B half by event; the
    zero-reference delta/offset/width are computed on the same draw.  mu0/s0
    are the mean/std (ddof=1) of that zero-reference series.  For f3/f5
    s0 = max(bootstrap sd, sqrt(f(1-f)(1/n_A+1/n_B))) with f the pooled
    truth fraction of the cell (PREREG_G2 4.1).
    """
    rk_m = _as_1d_float(model_res["r_k"])
    rk_a = _as_1d_float(truth_a_res["r_k"])
    rk_b = _as_1d_float(truth_b_res["r_k"])
    cell_a = np.asarray(cells_a, dtype=np.int64).reshape(-1)
    cell_b = np.asarray(cells_b, dtype=np.int64).reshape(-1)
    ev_a = np.asarray(event_key_a, dtype=np.int64).reshape(-1)
    ev_b = np.asarray(event_key_b, dtype=np.int64).reshape(-1)
    if not (rk_m.size == rk_a.size == cell_a.size == ev_a.size):
        raise ValueError(
            "model_res, truth_a_res, cells_a and event_key_a must have equal length"
        )
    if not (rk_b.size == cell_b.size == ev_b.size):
        raise ValueError("truth_b_res, cells_b and event_key_b must have equal length")
    n_cells = int(grid.n_cells)
    context_m = _cell_contexts(rk_m, cell_a, ev_a, n_cells)
    context_a = _cell_contexts(rk_a, cell_a, ev_a, n_cells)
    context_b = _cell_contexts(rk_b, cell_b, ev_b, n_cells)
    n_events_a = int(ev_a.max()) + 1 if ev_a.size else 0
    n_events_b = int(ev_b.max()) + 1 if ev_b.size else 0

    observed: list[dict[str, Any]] = []
    for cell in range(n_cells):
        vb = context_b[cell]["values"]
        va = context_a[cell]["values"]
        vm = context_m[cell]["values"]
        st_b = _stats_from_finite(vb)
        st_a = _stats_from_finite(va)
        st_m = _stats_from_finite(vm)
        med_b = st_b["med"]
        s_b = st_b["sigma68"]
        if vb.size and s_b is not None and math.isfinite(float(s_b)) and float(s_b) > 0.0:
            ref_b = (float(med_b), float(s_b))
        else:
            ref_b = None

        def _tails(values: np.ndarray, ref: tuple[float, float] | None) -> tuple[float | None, float | None]:
            if values.size == 0:
                return None, None
            if ref is None:
                return 0.0, 0.0
            dev = np.abs(values - ref[0])
            return (
                float(np.mean(dev > 3.0 * ref[1])),
                float(np.mean(dev > 5.0 * ref[1])),
            )

        f3_m, f5_m = _tails(vm, ref_b)
        f3_a, f5_a = _tails(va, ref_b)
        d_f3 = None if (f3_m is None or st_b["f3"] is None) else float(f3_m - st_b["f3"])
        d_f5 = None if (f5_m is None or st_b["f5"] is None) else float(f5_m - st_b["f5"])
        if ref_b is not None:
            offset = (
                None
                if (st_m["med"] is None or med_b is None)
                else float((st_m["med"] - med_b) / s_b)
            )
            width = (
                None
                if st_m["sigma68"] is None
                else float(st_m["sigma68"] / s_b)
            )
            zero_offset = (
                None
                if (st_a["med"] is None or med_b is None)
                else float((st_a["med"] - med_b) / s_b)
            )
            zero_width = (
                None
                if st_a["sigma68"] is None
                else float(st_a["sigma68"] / s_b)
            )
        else:
            offset = width = zero_offset = zero_width = None

        floor3 = floor5 = None
        if va.size > 0 and vb.size > 0:
            pooled = np.concatenate([va, vb])
            st_pooled = _stats_from_finite(pooled)
            scale = 1.0 / float(va.size) + 1.0 / float(vb.size)
            f3p = st_pooled["f3"]
            f5p = st_pooled["f5"]
            if f3p is not None:
                floor3 = math.sqrt(max(float(f3p) * (1.0 - float(f3p)) * scale, 0.0))
            if f5p is not None:
                floor5 = math.sqrt(max(float(f5p) * (1.0 - float(f5p)) * scale, 0.0))

        observed.append(
            {
                "cell": int(cell),
                "label": grid.cell_label(cell),
                "q": 1 if cell % 2 == 0 else -1,
                "eta_bin": int(cell // (2 * grid.n_pt)),
                "pt_bin": int((cell // 2) % grid.n_pt),
                "eta_range": [float(x) for x in grid.eta_range(cell // (2 * grid.n_pt))],
                "pt_range": [float(x) for x in grid.pt_range((cell // 2) % grid.n_pt)],
                "n_a_model": int(vm.size),
                "n_a_truth": int(va.size),
                "n_b_truth": int(vb.size),
                "f3_model": _finite_or_none(f3_m),
                "f5_model": _finite_or_none(f5_m),
                "f3_truth": _finite_or_none(st_b["f3"]),
                "f5_truth": _finite_or_none(st_b["f5"]),
                "f3_truth_a": _finite_or_none(f3_a),
                "f5_truth_a": _finite_or_none(f5_a),
                "f3_model_self": _finite_or_none(st_m["f3"]),
                "f5_model_self": _finite_or_none(st_m["f5"]),
                "delta_f3": _finite_or_none(d_f3),
                "delta_f5": _finite_or_none(d_f5),
                "med_truth": _finite_or_none(med_b),
                "sigma68_truth": _finite_or_none(s_b),
                "med_model": _finite_or_none(st_m["med"]),
                "sigma68_model": _finite_or_none(st_m["sigma68"]),
                "offset": _finite_or_none(offset),
                "width_ratio": _finite_or_none(width),
                "zero_observed": {
                    "offset": _finite_or_none(zero_offset),
                    "width_ratio": _finite_or_none(zero_width),
                    "delta_f3": (
                        None
                        if (f3_a is None or st_b["f3"] is None)
                        else float(f3_a - st_b["f3"])
                    ),
                    "delta_f5": (
                        None
                        if (f5_a is None or st_b["f5"] is None)
                        else float(f5_a - st_b["f5"])
                    ),
                },
                "s0_floor_d_f3": _finite_or_none(floor3),
                "s0_floor_d_f5": _finite_or_none(floor5),
                "prereg_ref": "PREREG_G2 4.1/4.2 C1+C3",
            }
        )

    series_names = (
        "zero_d_f3",
        "zero_d_f5",
        "zero_offset",
        "zero_width",
        "model_d_f3",
        "model_d_f5",
        "model_offset",
        "model_width",
    )
    series = {
        name: np.full((n_cells, int(n_boot)), np.nan, dtype=np.float64)
        for name in series_names
    }
    if int(n_boot) > 0 and n_events_a > 0 and n_events_b > 0:
        for boot in range(int(n_boot)):
            children = np.random.SeedSequence([int(seed), int(stream), int(boot)]).spawn(2)
            counts_a = np.bincount(
                np.random.default_rng(children[0]).integers(0, n_events_a, n_events_a),
                minlength=n_events_a,
            ).astype(np.float64)
            counts_b = np.bincount(
                np.random.default_rng(children[1]).integers(0, n_events_b, n_events_b),
                minlength=n_events_b,
            ).astype(np.float64)
            for cell in range(n_cells):
                if context_b[cell]["n"] == 0:
                    continue
                st_b = _weighted_stats(context_b[cell], counts_b)
                if st_b["med"] is None or st_b["sigma68"] is None:
                    continue
                ref = (st_b["med"], st_b["sigma68"])
                st_a = _weighted_stats(context_a[cell], counts_a, ref=ref)
                st_m = _weighted_stats(context_m[cell], counts_a, ref=ref)
                if st_a["f3"] is not None and st_b["f3"] is not None:
                    series["zero_d_f3"][cell, boot] = float(st_a["f3"] - st_b["f3"])
                    series["model_d_f3"][cell, boot] = float(st_m["f3"] - st_b["f3"])
                if st_a["f5"] is not None and st_b["f5"] is not None:
                    series["zero_d_f5"][cell, boot] = float(st_a["f5"] - st_b["f5"])
                    series["model_d_f5"][cell, boot] = float(st_m["f5"] - st_b["f5"])
                if st_b["sigma68"] > 0.0:
                    if st_a["med"] is not None:
                        series["zero_offset"][cell, boot] = float(
                            (st_a["med"] - st_b["med"]) / st_b["sigma68"]
                        )
                    if st_a["sigma68"] is not None:
                        series["zero_width"][cell, boot] = float(
                            st_a["sigma68"] / st_b["sigma68"]
                        )
                    if st_m["med"] is not None:
                        series["model_offset"][cell, boot] = float(
                            (st_m["med"] - st_b["med"]) / st_b["sigma68"]
                        )
                    if st_m["sigma68"] is not None:
                        series["model_width"][cell, boot] = float(
                            st_m["sigma68"] / st_b["sigma68"]
                        )

    cells_out: list[dict[str, Any]] = []
    for cell, entry in enumerate(observed):
        zero_f3 = _series_moments(series["zero_d_f3"][cell].tolist())
        zero_f5 = _series_moments(series["zero_d_f5"][cell].tolist())
        zero_off = _series_moments(series["zero_offset"][cell].tolist())
        zero_wid = _series_moments(series["zero_width"][cell].tolist())
        model_f3 = _series_moments(series["model_d_f3"][cell].tolist())
        model_f5 = _series_moments(series["model_d_f5"][cell].tolist())
        model_off = _series_moments(series["model_offset"][cell].tolist())
        model_wid = _series_moments(series["model_width"][cell].tolist())
        s0_f3 = _combine_s0(zero_f3["std"], entry["s0_floor_d_f3"])
        s0_f5 = _combine_s0(zero_f5["std"], entry["s0_floor_d_f5"])
        z_f3 = _zscore(entry["delta_f3"], zero_f3["mean"], s0_f3)
        z_f5 = _zscore(entry["delta_f5"], zero_f5["mean"], s0_f5)
        s0_off = _finite_or_none(zero_off["std"])
        s0_wid = _finite_or_none(zero_wid["std"])
        z_off = _zscore(entry["offset"], zero_off["mean"], s0_off)
        z_wid = _zscore(entry["width_ratio"], zero_wid["mean"], s0_wid)
        entry["zero_reference"] = {
            "d_f3": {
                "mu0": _finite_or_none(zero_f3["mean"]),
                "s0_bootstrap": _finite_or_none(zero_f3["std"]),
                "s0_floor": entry["s0_floor_d_f3"],
                "s0": s0_f3,
                "n_boot_valid": zero_f3["n"],
                "s0_zero": bool(s0_f3 is None or s0_f3 <= 0.0),
            },
            "d_f5": {
                "mu0": _finite_or_none(zero_f5["mean"]),
                "s0_bootstrap": _finite_or_none(zero_f5["std"]),
                "s0_floor": entry["s0_floor_d_f5"],
                "s0": s0_f5,
                "n_boot_valid": zero_f5["n"],
                "s0_zero": bool(s0_f5 is None or s0_f5 <= 0.0),
            },
            "offset": {
                "mu0": _finite_or_none(zero_off["mean"]),
                "s0": s0_off,
                "n_boot_valid": zero_off["n"],
                "s0_zero": bool(s0_off is None or s0_off <= 0.0),
            },
            "width_ratio": {
                "mu0": _finite_or_none(zero_wid["mean"]),
                "s0": s0_wid,
                "n_boot_valid": zero_wid["n"],
                "s0_zero": bool(s0_wid is None or s0_wid <= 0.0),
            },
        }
        entry["z_d_f3"] = _finite_or_none(z_f3)
        entry["z_d_f5"] = _finite_or_none(z_f5)
        entry["z_offset"] = _finite_or_none(z_off)
        entry["z_width"] = _finite_or_none(z_wid)
        entry["exceeds_f3"] = bool(z_f3 is not None and abs(z_f3) > G2_Z_THRESHOLD)
        entry["exceeds_f5"] = bool(z_f5 is not None and abs(z_f5) > G2_Z_THRESHOLD)
        entry["exceeds_c3"] = bool(
            (z_off is not None and abs(z_off) > G2_Z_THRESHOLD)
            or (z_wid is not None and abs(z_wid) > G2_Z_THRESHOLD)
        )
        entry["model_bootstrap"] = {
            "d_f3": model_f3,
            "d_f5": model_f5,
            "offset": model_off,
            "width_ratio": model_wid,
        }
        cells_out.append(entry)

    exceed_f3 = [c["label"] for c in cells_out if c["exceeds_f3"]]
    exceed_f5 = [c["label"] for c in cells_out if c["exceeds_f5"]]
    exceed_c3 = [c["label"] for c in cells_out if c["exceeds_c3"]]
    summary = {
        "n_cells": n_cells,
        "n_cells_exceed_f3": len(exceed_f3),
        "n_cells_exceed_f5": len(exceed_f5),
        "n_cells_exceed_c3": len(exceed_c3),
        "exceed_cells_f3": exceed_f3,
        "exceed_cells_f5": exceed_f5,
        "exceed_cells_c3": exceed_c3,
        "z_d_f3": _value_distribution([c["z_d_f3"] for c in cells_out]),
        "z_d_f5": _value_distribution([c["z_d_f5"] for c in cells_out]),
        "z_offset": _value_distribution([c["z_offset"] for c in cells_out]),
        "z_width": _value_distribution([c["z_width"] for c in cells_out]),
        "delta_f3": _value_distribution([c["delta_f3"] for c in cells_out]),
        "delta_f5": _value_distribution([c["delta_f5"] for c in cells_out]),
        "prereg_ref": "PREREG_G2 4.2 C1 (tails) and C3 (core)",
    }
    zero_reference = {
        "definition": (
            "A-half truth vs B-half truth; both halves resampled by event in "
            "each bootstrap draw and the A-half model values follow the same "
            "event draw"
        ),
        "per_cell_mu0_s0": True,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "stream": int(stream),
        "resampling_unit": "event",
        "n_events_a": n_events_a,
        "n_events_b": n_events_b,
        "s0_rule_f3_f5": (
            "s0 = max(bootstrap sd, sqrt(f*(1-f)*(1/n_A+1/n_B))), f = pooled "
            "truth f3/f5 of the cell"
        ),
        "s0_rule_offset_width": "s0 = bootstrap sd (no binomial floor)",
        "s0_d_f3_median": _finite_or_none(
            float(np.median([c["zero_reference"]["d_f3"]["s0"] for c in cells_out
                             if c["zero_reference"]["d_f3"]["s0"] is not None]))
            if any(c["zero_reference"]["d_f3"]["s0"] is not None for c in cells_out)
            else None
        ),
        "s0_offset_median": _finite_or_none(
            float(np.median([c["zero_reference"]["offset"]["s0"] for c in cells_out
                             if c["zero_reference"]["offset"]["s0"] is not None]))
            if any(c["zero_reference"]["offset"]["s0"] is not None for c in cells_out)
            else None
        ),
        "prereg_ref": "PREREG_G2 4.1",
    }
    return {
        "grid": grid.describe(),
        "zero_reference": zero_reference,
        "cells": cells_out,
        "summary": summary,
    }

def g2_phi_structure(
    model_res: Mapping[str, Any],
    truth_a_res: Mapping[str, Any],
    truth_b_res: Mapping[str, Any],
    cells_a: Any,
    cells_b: Any,
    event_key_a: Any,
    event_key_b: Any,
    phi_a: Any,
    phi_b: Any,
    grid: GridSpec = GRID_D4,
    *,
    seed: int = SEED_DEFAULT,
    n_boot: int = G2_N_BOOT,
    n_phi_bins: int = G2_N_PHI_BINS,
    stream: int = 2,
) -> dict[str, Any]:
    """C2 (phi structure, PREREG_G2 4.2).

    8 groups = |eta| main bin x charge.  In every group the r_k median is
    measured in 12 equal-width phi bins; delta_bin = med_rk(model_A) -
    med_rk(truth_B).  The zero reference is med_rk(truth_A*) - med_rk(truth_B*)
    on the same event bootstrap draw, giving mu0/s0 per phi bin; then
    chi2 = sum_bins ((delta - mu0)/s0)^2 with ndf = 12 (the frozen number of
    phi bins), and a group passes when chi2/ndf <= 2.
    """
    rk_m = _as_1d_float(model_res["r_k"])
    rk_a = _as_1d_float(truth_a_res["r_k"])
    rk_b = _as_1d_float(truth_b_res["r_k"])
    cell_a = np.asarray(cells_a, dtype=np.int64).reshape(-1)
    cell_b = np.asarray(cells_b, dtype=np.int64).reshape(-1)
    ev_a = np.asarray(event_key_a, dtype=np.int64).reshape(-1)
    ev_b = np.asarray(event_key_b, dtype=np.int64).reshape(-1)
    phi_arr_a = _as_1d_float(phi_a)
    phi_arr_b = _as_1d_float(phi_b)
    if not (rk_m.size == rk_a.size == cell_a.size == ev_a.size == phi_arr_a.size):
        raise ValueError("A-half arrays must have equal length")
    if not (rk_b.size == cell_b.size == ev_b.size == phi_arr_b.size):
        raise ValueError("B-half arrays must have equal length")
    n_phi = int(n_phi_bins)
    n_groups = int(grid.n_eta) * 2
    n_keys = n_groups * n_phi

    info_a = cell_eta_charge(cell_a, grid)
    info_b = cell_eta_charge(cell_b, grid)
    bins_a = phi_bin_index(phi_arr_a, n_bins=n_phi)
    bins_b = phi_bin_index(phi_arr_b, n_bins=n_phi)

    def _group_keys(info: Mapping[str, Any], bins: Mapping[str, Any]) -> np.ndarray:
        group = np.where(
            info["inside"] & (bins["index"] >= 0),
            info["eta_bin"] * 2 + np.where(info["q"] == 1, 0, 1),
            -1,
        )
        key = np.where(
            group >= 0,
            group * n_phi + bins["index"],
            -1,
        )
        return key.astype(np.int64)

    key_a = _group_keys(info_a, bins_a)
    key_b = _group_keys(info_b, bins_b)

    context_m = _cell_contexts(rk_m, key_a, ev_a, n_keys)
    context_a = _cell_contexts(rk_a, key_a, ev_a, n_keys)
    context_b = _cell_contexts(rk_b, key_b, ev_b, n_keys)
    n_events_a = int(ev_a.max()) + 1 if ev_a.size else 0
    n_events_b = int(ev_b.max()) + 1 if ev_b.size else 0

    def _median(values: np.ndarray) -> float | None:
        if values.size == 0:
            return None
        return float(np.percentile(values, 50.0))

    observed_med = {
        "model": [_median(context_m[k]["values"]) for k in range(n_keys)],
        "truth_a": [_median(context_a[k]["values"]) for k in range(n_keys)],
        "truth_b": [_median(context_b[k]["values"]) for k in range(n_keys)],
    }
    series_zero = np.full((n_keys, int(n_boot)), np.nan, dtype=np.float64)
    series_model = np.full((n_keys, int(n_boot)), np.nan, dtype=np.float64)
    if int(n_boot) > 0 and n_events_a > 0 and n_events_b > 0:
        for boot in range(int(n_boot)):
            children = np.random.SeedSequence([int(seed), int(stream), int(boot)]).spawn(2)
            counts_a = np.bincount(
                np.random.default_rng(children[0]).integers(0, n_events_a, n_events_a),
                minlength=n_events_a,
            ).astype(np.float64)
            counts_b = np.bincount(
                np.random.default_rng(children[1]).integers(0, n_events_b, n_events_b),
                minlength=n_events_b,
            ).astype(np.float64)
            for key in range(n_keys):
                if context_b[key]["n"] == 0:
                    continue
                med_b = _weighted_median(context_b[key], counts_b)
                if med_b is None:
                    continue
                med_a = _weighted_median(context_a[key], counts_a)
                med_m = _weighted_median(context_m[key], counts_a)
                if med_a is not None:
                    series_zero[key, boot] = float(med_a - med_b)
                if med_m is not None:
                    series_model[key, boot] = float(med_m - med_b)

    groups_out: list[dict[str, Any]] = []
    for group in range(n_groups):
        eta_bin = group // 2
        charge = 1 if group % 2 == 0 else -1
        bins_out: list[dict[str, Any]] = []
        chi2 = 0.0
        n_used = 0
        n_valid_zero = 0
        for phi_bin in range(n_phi):
            key = group * n_phi + phi_bin
            med_b = observed_med["truth_b"][key]
            med_m = observed_med["model"][key]
            delta = (
                None
                if (med_m is None or med_b is None)
                else float(med_m - med_b)
            )
            zero = _series_moments(series_zero[key].tolist())
            s0 = _finite_or_none(zero["std"])
            mu0 = _finite_or_none(zero["mean"])
            z = _zscore(delta, mu0, s0)
            if s0 is not None and s0 > 0.0:
                n_valid_zero += 1
            if z is not None:
                chi2 += float(z * z)
                n_used += 1
            bins_out.append(
                {
                    "phi_bin": int(phi_bin),
                    "phi_range": [
                        float(bins_a["edges"][phi_bin]),
                        float(bins_a["edges"][phi_bin + 1]),
                    ],
                    "n_a_model": int(context_m[key]["n"]),
                    "n_a_truth": int(context_a[key]["n"]),
                    "n_b_truth": int(context_b[key]["n"]),
                    "med_model": _finite_or_none(med_m),
                    "med_truth": _finite_or_none(med_b),
                    "delta": _finite_or_none(delta),
                    "mu0": mu0,
                    "s0": s0,
                    "z": _finite_or_none(z),
                    "s0_zero": bool(s0 is None or s0 <= 0.0),
                    "prereg_ref": "PREREG_G2 4.2 C2",
                }
            )
        chi2_per_ndf = (
            float(chi2 / float(n_phi)) if n_used == n_phi else None
        )
        groups_out.append(
            {
                "group_index": int(group),
                "eta_bin": int(eta_bin),
                "eta_range": [float(x) for x in grid.eta_range(eta_bin)],
                "charge": int(charge),
                "bins": bins_out,
                "chi2": float(chi2) if n_used == n_phi else None,
                "ndf": n_phi,
                "n_bins_used": int(n_used),
                "n_bins_with_zero_s0": int(n_phi - n_valid_zero),
                "chi2_per_ndf": chi2_per_ndf,
                "passes_chi2_le_2": bool(
                    chi2_per_ndf is not None
                    and chi2_per_ndf <= G2_C2_MAX_CHI2_PER_NDF
                ),
                "prereg_ref": "PREREG_G2 4.2 C2",
            }
        )

    passing = [
        {"eta_bin": g["eta_bin"], "charge": g["charge"], "chi2_per_ndf": g["chi2_per_ndf"]}
        for g in groups_out
        if g["passes_chi2_le_2"]
    ]
    return {
        "grid": grid.describe(),
        "phi_binning": {
            "n_bins": n_phi,
            "edges": [float(x) for x in bins_a["edges"]],
            "rule": G2_PHI_RULE,
        },
        "ndf": n_phi,
        "threshold_chi2_per_ndf": G2_C2_MAX_CHI2_PER_NDF,
        "groups": groups_out,
        "summary": {
            "n_groups": n_groups,
            "n_groups_pass": len(passing),
            "passing_groups": passing,
            "prereg_ref": "PREREG_G2 4.2 C2",
        },
        "zero_reference": {
            "definition": (
                "same event bootstrap draw as the model comparison; per phi "
                "bin mu0/s0 of med_rk(truth_A) - med_rk(truth_B)"
            ),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "stream": int(stream),
            "resampling_unit": "event",
            "n_events_a": n_events_a,
            "n_events_b": n_events_b,
        },
    }

def _select_event_subset(
    events: np.ndarray,
    max_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select whole events (rows stay correlated) up to max_points rows.

    Events are visited in a seeded random order and accumulated while the row
    count stays <= max_points; at least one event is always kept.  The same
    row mask is used for the model and the A-half truth (paired rows).
    """
    ev = np.asarray(events, dtype=np.int64).reshape(-1)
    uniq, counts = np.unique(ev, return_counts=True)
    total_rows = int(ev.size)
    if uniq.size == 0:
        return np.zeros(0, dtype=bool), {
            "n_events_available": 0,
            "n_events_selected": 0,
            "n_rows_available": total_rows,
            "n_rows_selected": 0,
            "subsampled": False,
        }
    n_events = int(uniq.max()) + 1
    perm = rng.permutation(int(uniq.size))
    cumulative = np.cumsum(counts[perm])
    take = int(np.searchsorted(cumulative, int(max_points), side="right"))
    if take < 1:
        take = 1
    selected = np.zeros(n_events, dtype=bool)
    selected[uniq[perm[:take]]] = True
    mask = selected[ev]
    return mask, {
        "n_events_available": int(uniq.size),
        "n_events_selected": int(take),
        "n_rows_available": total_rows,
        "n_rows_selected": int(mask.sum()),
        "subsampled": bool(total_rows > int(max_points)),
    }


def _mmd_cell_worker(payload: Mapping[str, Any]) -> dict[str, Any]:
    """C4 worker: one grid cell, unbiased MMD^2 plus event bootstrap (top-level
    so that ProcessPoolExecutor can pickle it on Windows spawn)."""
    cell = int(payload["cell"])
    try:
        a_model = np.asarray(payload["a_model"], dtype=np.float32)
        a_truth = np.asarray(payload["a_truth"], dtype=np.float32)
        b_truth = np.asarray(payload["b_truth"], dtype=np.float32)
        ev_a = np.asarray(payload["a_event"], dtype=np.int64)
        ev_b = np.asarray(payload["b_event"], dtype=np.int64)
        n_ev_a = int(payload["n_events_a"])
        n_ev_b = int(payload["n_events_b"])
        block = int(payload.get("block", G2_MMD_BLOCK))
        n_boot = int(payload["n_boot"])
        null_method = str(payload.get("null_method", "bootstrap"))
        bandwidth = payload.get("bandwidth")
        if bandwidth is None:
            bandwidth = _median_pairwise_distance(b_truth)
        bandwidth = float(bandwidth)
        n_a = int(a_model.shape[0])
        n_b = int(b_truth.shape[0])
        mmd_model = _mmd2_unbiased_core(a_model, b_truth, bandwidth, block=block)
        mmd_zero = _mmd2_unbiased_core(a_truth, b_truth, bandwidth, block=block)
        if null_method == "permutation":
            # Event-level permutation of the pooled A/B truth subsets: the
            # null distribution of the zero reference.  The naive event
            # bootstrap is inconsistent for the degenerate MMD^2 U-statistic
            # (it inflates s0), so the calibration uses the permutation null.
            pool_vals = np.vstack([a_truth, b_truth]).astype(np.float32)
            pool_ev = np.concatenate([ev_a, ev_b + n_ev_a]).astype(np.int64)
            n_ev_pool = n_ev_a + n_ev_b
            counts_ev = np.bincount(pool_ev, minlength=n_ev_pool).astype(np.int64)
            series = np.full(n_boot, np.nan, dtype=np.float64)
            for perm in range(n_boot):
                rng_p = np.random.default_rng(
                    np.random.SeedSequence(list(payload["seed_entropy"]) + [int(perm), 17])
                )
                ev_order = rng_p.permutation(n_ev_pool)
                rank = np.empty(n_ev_pool, dtype=np.int64)
                rank[ev_order] = np.arange(n_ev_pool, dtype=np.int64)
                row_order = np.argsort(rank[pool_ev], kind="stable")
                cum = np.cumsum(counts_ev[ev_order])
                idx = int(np.searchsorted(cum, n_a, side="left"))
                boundary = int(cum[idx]) if idx < n_ev_pool else int(pool_vals.shape[0])
                value = _mmd2_unbiased_core(
                    pool_vals[row_order[:boundary]],
                    pool_vals[row_order[boundary:]],
                    bandwidth,
                    block=block,
                )
                if value is not None:
                    series[perm] = float(value)
            null_stats = _series_moments(series.tolist())
            mu0 = _finite_or_none(null_stats["mean"])
            s0 = _finite_or_none(null_stats["std"])
            z = _zscore(mmd_model, mu0, s0)
            return {
                "cell": cell,
                "label": str(payload.get("label", "")),
                "n_a": n_a,
                "n_b": n_b,
                "n_events_a": n_ev_a,
                "n_events_b": n_ev_b,
                "bandwidth": bandwidth,
                "mmd2_model": _finite_or_none(mmd_model),
                "mmd2_zero": _finite_or_none(mmd_zero),
                "mu0": mu0,
                "s0": s0,
                "s0_zero": bool(s0 is None or s0 <= 0.0),
                "z": _finite_or_none(z),
                "null": {
                    "method": "event-level permutation of pooled A/B truth subsets",
                    "n_perm": int(n_boot),
                    "series": null_stats,
                    "series_values": _series_values(series.tolist()),
                },
                "selection": dict(payload.get("selection", {})),
                "prereg_ref": "PREREG_G2 4.2 C4",
            }
        zero_series = np.full(n_boot, np.nan, dtype=np.float64)
        model_series = np.full(n_boot, np.nan, dtype=np.float64)
        index_a = np.arange(n_a)
        index_b = np.arange(n_b)
        for boot in range(n_boot):
            children = np.random.SeedSequence(
                list(payload["seed_entropy"]) + [int(boot)]
            ).spawn(2)
            counts_a = np.bincount(
                np.random.default_rng(children[0]).integers(0, n_ev_a, n_ev_a),
                minlength=n_ev_a,
            )
            counts_b = np.bincount(
                np.random.default_rng(children[1]).integers(0, n_ev_b, n_ev_b),
                minlength=n_ev_b,
            )
            if int(counts_a.sum()) == 0:
                continue
            ia = np.repeat(index_a, counts_a[ev_a])
            ib = np.repeat(index_b, counts_b[ev_b])
            rep_model = a_model[ia]
            rep_truth = a_truth[ia]
            rep_b = b_truth[ib]
            value_model = _mmd2_unbiased_core(rep_model, rep_b, bandwidth, block=block)
            value_zero = _mmd2_unbiased_core(rep_truth, rep_b, bandwidth, block=block)
            if value_model is not None:
                model_series[boot] = value_model
            if value_zero is not None:
                zero_series[boot] = value_zero
        zero_stats = _series_moments(zero_series.tolist())
        model_stats = _series_moments(model_series.tolist())
        s0 = _finite_or_none(zero_stats["std"])
        mu0 = _finite_or_none(zero_stats["mean"])
        z = _zscore(mmd_model, mu0, s0)
        return {
            "cell": cell,
            "label": str(payload.get("label", "")),
            "n_a": n_a,
            "n_b": n_b,
            "n_events_a": n_ev_a,
            "n_events_b": n_ev_b,
            "bandwidth": bandwidth,
            "mmd2_model": _finite_or_none(mmd_model),
            "mmd2_zero": _finite_or_none(mmd_zero),
            "mu0": mu0,
            "s0": s0,
            "s0_zero": bool(s0 is None or s0 <= 0.0),
            "z": _finite_or_none(z),
            "bootstrap": {
                "zero": zero_stats,
                "model": model_stats,
            },
            "selection": dict(payload.get("selection", {})),
            "prereg_ref": "PREREG_G2 4.2 C4",
        }
    except Exception as exc:  # noqa: BLE001 - report the failure in the JSON
        return {
            "cell": cell,
            "label": str(payload.get("label", "")),
            "error": repr(exc),
        }


def _column_cloud(res: Mapping[str, Any], mask: np.ndarray) -> np.ndarray:
    r_k = np.asarray(res["r_k"], dtype=np.float64)
    d_eta = np.asarray(res["d_eta"], dtype=np.float64)
    d_phi = np.asarray(res["d_phi"], dtype=np.float64)
    return np.column_stack([r_k[mask], d_eta[mask], d_phi[mask]]).astype(np.float32)


def _finite_cloud_mask(res: Mapping[str, Any]) -> np.ndarray:
    r_k = np.asarray(res["r_k"], dtype=np.float64)
    d_eta = np.asarray(res["d_eta"], dtype=np.float64)
    d_phi = np.asarray(res["d_phi"], dtype=np.float64)
    return np.isfinite(r_k) & np.isfinite(d_eta) & np.isfinite(d_phi)


def g2_mmd_cells(
    model_res: Mapping[str, Any],
    truth_a_res: Mapping[str, Any],
    truth_b_res: Mapping[str, Any],
    cells_a: Any,
    cells_b: Any,
    event_key_a: Any,
    event_key_b: Any,
    grid: GridSpec = GRID_D4,
    *,
    seed: int = SEED_DEFAULT,
    n_boot: int = G2_N_BOOT,
    mmd_max_points: int = G2_MMD_MAX_POINTS,
    n_workers: int = 1,
    dataset_tag: int = 0,
    block: int = G2_MMD_BLOCK,
    stream: int = 3,
    null_method: str = "permutation",
) -> dict[str, Any]:
    """C4: per-cell unbiased MMD^2 of (r_k, d_eta, d_phi) with zero reference.

    Each cell keeps at most mmd_max_points rows per side by selecting whole
    events (one deterministic seed per cell, independent of n_workers), so the
    model and A-half truth share their rows.  The bandwidth is the median
    pairwise distance of the cell's B-half truth subset and is shared by the
    model and zero-reference estimators.  Each bootstrap draw resamples the A
    events (model and A truth follow the same draw) and the B events; mu0/s0
    are the mean/std of the zero-reference bootstrap MMD^2 and
    z = (MMD^2_model - mu0)/s0.

    null_method selects the zero-reference distribution: "permutation" (default,
    event-level permutation of the pooled A/B truth subsets) or "bootstrap"
    (PREREG_G2 4.1 literal event bootstrap; retained for the J4 bias
    quantification).  C1/C2/C3 always use the literal bootstrap.
    """
    null_method = str(null_method).lower()
    if null_method not in ("permutation", "bootstrap"):
        raise ValueError(
            f"null_method must be 'permutation' or 'bootstrap', got {null_method!r}"
        )
    cell_a = np.asarray(cells_a, dtype=np.int64).reshape(-1)
    cell_b = np.asarray(cells_b, dtype=np.int64).reshape(-1)
    ev_a = np.asarray(event_key_a, dtype=np.int64).reshape(-1)
    ev_b = np.asarray(event_key_b, dtype=np.int64).reshape(-1)
    n_cells = int(grid.n_cells)
    finite_m = _finite_cloud_mask(model_res)
    finite_a = _finite_cloud_mask(truth_a_res)
    finite_b = _finite_cloud_mask(truth_b_res)
    payloads: list[dict[str, Any]] = []
    for cell in range(n_cells):
        label = grid.cell_label(cell)
        mask_a = (
            (cell_a == cell) & finite_m & finite_a
        )
        mask_b = (cell_b == cell) & finite_b
        rows_a = np.flatnonzero(mask_a)
        rows_b = np.flatnonzero(mask_b)
        if rows_a.size < 2 or rows_b.size < 2:
            payloads.append(
                {
                    "cell": cell,
                    "label": label,
                    "skip": True,
                    "reason": "fewer than 2 finite rows on one side",
                    "n_rows_available_a": int(rows_a.size),
                    "n_rows_available_b": int(rows_b.size),
                }
            )
            continue
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(dataset_tag), int(cell), int(stream), 11])
        )
        subset_a, selection_a = _select_event_subset(
            ev_a[rows_a], int(mmd_max_points), rng
        )
        subset_b, selection_b = _select_event_subset(
            ev_b[rows_b], int(mmd_max_points), rng
        )
        rows_a = rows_a[subset_a]
        rows_b = rows_b[subset_b]
        ev_local_a, inverse_a = np.unique(ev_a[rows_a], return_inverse=True)
        ev_local_b, inverse_b = np.unique(ev_b[rows_b], return_inverse=True)
        keep_a = np.zeros(int(cell_a.size), dtype=bool)
        keep_a[rows_a] = True
        keep_b = np.zeros(int(cell_b.size), dtype=bool)
        keep_b[rows_b] = True
        payloads.append(
            {
                "cell": cell,
                "label": label,
                "a_model": _column_cloud(model_res, keep_a),
                "a_truth": _column_cloud(truth_a_res, keep_a),
                "b_truth": _column_cloud(truth_b_res, keep_b),
                "a_event": inverse_a.astype(np.int64),
                "b_event": inverse_b.astype(np.int64),
                "n_events_a": int(ev_local_a.size),
                "n_events_b": int(ev_local_b.size),
                "n_boot": int(n_boot),
                "null_method": null_method,
                "block": int(block),
                "bandwidth": None,
                "seed_entropy": [int(seed), int(dataset_tag), int(cell), int(stream), 13],
                "selection": {
                    "a": selection_a,
                    "b": selection_b,
                    "max_points": int(mmd_max_points),
                },
            }
        )
    runnable = [p for p in payloads if not p.get("skip")]
    results: list[dict[str, Any]] = []
    if runnable:
        if int(n_workers) > 1 and len(runnable) > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
                results = list(pool.map(_mmd_cell_worker, runnable))
        else:
            results = [_mmd_cell_worker(payload) for payload in runnable]
    by_cell = {int(r["cell"]): r for r in results}
    cells_out: list[dict[str, Any]] = []
    for payload in payloads:
        cell = int(payload["cell"])
        if payload.get("skip"):
            cells_out.append(
                {
                    "cell": cell,
                    "label": payload["label"],
                    "skipped": True,
                    "reason": payload.get("reason"),
                    "n_rows_available_a": payload.get("n_rows_available_a"),
                    "n_rows_available_b": payload.get("n_rows_available_b"),
                }
            )
            continue
        result = by_cell.get(cell)
        if result is None:
            cells_out.append(
                {"cell": cell, "label": payload["label"], "error": "worker returned no result"}
            )
            continue
        cells_out.append(result)
    computed = [c for c in cells_out if "error" not in c and not c.get("skipped")]
    z_values = [c["z"] for c in computed if c.get("z") is not None]
    mmd_model_values = [c["mmd2_model"] for c in computed if c.get("mmd2_model") is not None]
    mmd_zero_values = [c["mmd2_zero"] for c in computed if c.get("mmd2_zero") is not None]
    summary = {
        "n_cells": n_cells,
        "n_cells_computed": len(computed),
        "n_cells_skipped": int(sum(1 for c in cells_out if c.get("skipped"))),
        "n_cells_error": int(sum(1 for c in cells_out if "error" in c)),
        "z": _value_distribution(z_values),
        "z_median": float(np.median(z_values)) if z_values else None,
        "z_max": float(np.max(z_values)) if z_values else None,
        "z_min": float(np.min(z_values)) if z_values else None,
        "z_max_abs": float(np.max(np.abs(z_values))) if z_values else None,
        "n_cells_abs_z_gt_3": int(sum(1 for z in z_values if abs(z) > G2_Z_THRESHOLD)),
        "mmd2_model": _value_distribution(mmd_model_values),
        "mmd2_zero": _value_distribution(mmd_zero_values),
        "prereg_ref": "PREREG_G2 4.2 C4",
    }
    return {
        "grid": grid.describe(),
        "estimator": {
            "name": "unbiased MMD^2",
            "kernel": "gaussian, k = exp(-||x-y||^2 / (2 * bandwidth^2))",
            "bandwidth_rule": "median pairwise distance of the cell B-half truth subset; shared with the zero reference",
            "dims": ["r_k", "d_eta", "d_phi"],
            "max_points_per_side": int(mmd_max_points),
            "block": int(block),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "dataset_tag": int(dataset_tag),
            "n_workers": int(n_workers),
            "per_cell_seed": "SeedSequence([seed, dataset_tag, cell, stream])",
            "per_permutation_seed": "SeedSequence([seed, dataset_tag, cell, stream, boot, 17])",
            "null_method": null_method,
            "zero_reference_rule": (
                "event-level permutation of the pooled A-half and B-half truth "
                "subsets (same deterministic <=mmd_max_points subsets as the "
                "observed MMD^2); bandwidth fixed to the observed B-half truth "
                "median pairwise distance; mu0/s0 = mean/sample sd (ddof=1) "
                "of the n_boot permutation MMD^2 values"
                if null_method == "permutation"
                else "PREREG_G2 4.1 literal event bootstrap; mu0 = mean of the "
                "zero-reference bootstrap MMD^2; s0 = sample sd (ddof=1)"
            ),
            "resampling_unit": "event",
            "prereg_ref": "PREREG_G2 4.2 C4",
        },
        "cells": cells_out,
        "summary": summary,
    }

def _tail_section_c1(
    tail: Mapping[str, Any],
    *,
    threshold: float = G2_Z_THRESHOLD,
) -> dict[str, Any]:
    """Shape the combined C1/C3 tail result into the PREREG 4.2 C1 section."""
    cells_out: list[dict[str, Any]] = []
    for cell in tail["cells"]:
        zero = cell["zero_reference"]
        block: dict[str, Any] = {
            "cell": cell["cell"],
            "cell_key": cell["label"],
            "label": cell["label"],
            "q": cell["q"],
            "eta_bin": cell["eta_bin"],
            "pt_bin": cell["pt_bin"],
            "eta_range": cell["eta_range"],
            "pt_range": cell["pt_range"],
            "n_a_model": cell["n_a_model"],
            "n_a_truth": cell["n_a_truth"],
            "n_b_truth": cell["n_b_truth"],
        }
        for tail_name in ("f3", "f5"):
            ref = zero["d_" + tail_name]
            block[tail_name] = {
                "model": cell[tail_name + "_model"],
                "truth": cell[tail_name + "_truth"],
                "truth_a_relative_to_b": cell[tail_name + "_truth_a"],
                "model_self_referenced": cell[tail_name + "_model_self"],
                "delta": cell["delta_" + tail_name],
                "mu0": ref["mu0"],
                "s0_bootstrap": ref["s0_bootstrap"],
                "s0_floor": ref["s0_floor"],
                "s0": ref["s0"],
                "s0_zero": ref["s0_zero"],
                "n_boot_valid": ref["n_boot_valid"],
                "z": cell["z_d_" + tail_name],
                "exceeds": bool(cell["exceeds_" + tail_name]),
            }
        cells_out.append(block)
    summary = tail["summary"]
    return {
        "metric": (
            "per-cell f3 = P(|r_k - med_truth| > 3*sigma68_truth), "
            "f5 = P(|r_k - med_truth| > 5*sigma68_truth)"
        ),
        "reference": "per-cell B-half truth med and sigma68 (PREREG_G2 4.2 C1)",
        "threshold_abs_z": float(threshold),
        "cells": cells_out,
        "summary": {
            "n_cells": summary["n_cells"],
            "n_cells_exceed_f3": summary["n_cells_exceed_f3"],
            "n_cells_exceed_f5": summary["n_cells_exceed_f5"],
            "exceed_cells_f3": summary["exceed_cells_f3"],
            "exceed_cells_f5": summary["exceed_cells_f5"],
            "delta_f3": summary["delta_f3"],
            "delta_f5": summary["delta_f5"],
            "z_d_f3": summary["z_d_f3"],
            "z_d_f5": summary["z_d_f5"],
            "prereg_ref": "PREREG_G2 4.2 C1",
        },
    }


def _tail_section_c3(
    tail: Mapping[str, Any],
    *,
    threshold: float = G2_Z_THRESHOLD,
) -> dict[str, Any]:
    """Shape the combined C1/C3 tail result into the PREREG 4.2 C3 section."""
    cells_out: list[dict[str, Any]] = []
    for cell in tail["cells"]:
        zero = cell["zero_reference"]
        offset_ref = zero["offset"]
        width_ref = zero["width_ratio"]
        z_offset = cell["z_offset"]
        z_width = cell["z_width"]
        cells_out.append(
            {
                "cell": cell["cell"],
                "cell_key": cell["label"],
                "label": cell["label"],
                "q": cell["q"],
                "eta_bin": cell["eta_bin"],
                "pt_bin": cell["pt_bin"],
                "eta_range": cell["eta_range"],
                "pt_range": cell["pt_range"],
                "n_a_model": cell["n_a_model"],
                "n_b_truth": cell["n_b_truth"],
                "offset": {
                    "model_med": cell["med_model"],
                    "truth_med": cell["med_truth"],
                    "truth_sigma68": cell["sigma68_truth"],
                    "value": cell["offset"],
                    "mu0": offset_ref["mu0"],
                    "s0": offset_ref["s0"],
                    "s0_zero": offset_ref["s0_zero"],
                    "n_boot_valid": offset_ref["n_boot_valid"],
                    "z": _finite_or_none(z_offset),
                    "exceeds": bool(
                        z_offset is not None and abs(z_offset) > threshold
                    ),
                },
                "width_ratio": {
                    "model_sigma68": cell["sigma68_model"],
                    "truth_sigma68": cell["sigma68_truth"],
                    "value": cell["width_ratio"],
                    "mu0": width_ref["mu0"],
                    "s0": width_ref["s0"],
                    "s0_zero": width_ref["s0_zero"],
                    "n_boot_valid": width_ref["n_boot_valid"],
                    "z": _finite_or_none(z_width),
                    "exceeds": bool(
                        z_width is not None and abs(z_width) > threshold
                    ),
                },
                "exceeds": bool(cell["exceeds_c3"]),
                "prereg_ref": "PREREG_G2 4.2 C3",
            }
        )
    summary = tail["summary"]
    return {
        "metric": (
            "per-cell offset = (med_model - med_truth)/sigma68_truth; "
            "width_ratio = sigma68_model/sigma68_truth"
        ),
        "reference": "per-cell B-half truth med and sigma68 (PREREG_G2 4.2 C3)",
        "threshold_abs_z": float(threshold),
        "cells": cells_out,
        "summary": {
            "n_cells": summary["n_cells"],
            "n_cells_exceed": summary["n_cells_exceed_c3"],
            "exceed_cells": summary["exceed_cells_c3"],
            "offset": _value_distribution(
                [cell["offset"]["value"] for cell in cells_out]
            ),
            "width_ratio": _value_distribution(
                [cell["width_ratio"]["value"] for cell in cells_out]
            ),
            "z_offset": summary["z_offset"],
            "z_width": summary["z_width"],
            "prereg_ref": "PREREG_G2 4.2 C3",
        },
    }


def g2_evaluate(
    model_res: Mapping[str, Any],
    truth_a_res: Mapping[str, Any],
    truth_b_res: Mapping[str, Any],
    cells_a: Any,
    cells_b: Any,
    event_key_a: Any,
    event_key_b: Any,
    grid: GridSpec = GRID_D4,
    *,
    phi_a: Any = None,
    phi_b: Any = None,
    components: Sequence[str] = ("C1", "C2", "C3", "C4"),
    seed: int = SEED_DEFAULT,
    n_boot: int = G2_N_BOOT,
    n_phi_bins: int = G2_N_PHI_BINS,
    mmd_max_points: int = G2_MMD_MAX_POINTS,
    n_workers: int = 1,
    dataset_tag: int = 0,
    c4_null_method: str = "permutation",
) -> dict[str, Any]:
    """Run the PREREG G2 C1-C4 metrics on one (model, dataset) pair.

    Inputs are aligned row arrays for the model sample on the A half and for
    both truth halves (see the module docstring).  C1 and C3 share one
    zero-reference bootstrap; C2 uses the generator phi and C4 the unbiased
    MMD^2 whose zero reference is the event-level permutation null by default
    (c4_null_method="bootstrap" restores the literal PREREG_G2 4.1 bootstrap).
    Returns a JSON-ready dict with one section per component plus timing.
    """
    started = time.perf_counter()
    requested = tuple(str(item).upper() for item in components)
    allowed = {"C1", "C2", "C3", "C4"}
    unknown = [item for item in requested if item not in allowed]
    if unknown:
        raise ValueError(f"unknown components: {unknown}; allowed {sorted(allowed)}")
    timings: dict[str, Any] = {}
    out: dict[str, Any] = {
        "grid": grid.describe(),
        "components": list(requested),
        "seed": int(seed),
        "n_boot": int(n_boot),
        "c4_null_method": str(c4_null_method).lower(),
        "prereg_ref": "PREREG_G2 4.1/4.2",
    }
    tail: dict[str, Any] | None = None
    if "C1" in requested or "C3" in requested:
        mark = time.perf_counter()
        tail = g2_tail_core(
            model_res,
            truth_a_res,
            truth_b_res,
            cells_a,
            cells_b,
            event_key_a,
            event_key_b,
            grid=grid,
            seed=seed,
            n_boot=n_boot,
        )
        timings["C1_C3_seconds"] = time.perf_counter() - mark
    if "C1" in requested:
        if tail is None:
            raise RuntimeError("C1 requested without the shared tail computation")
        out["C1"] = _tail_section_c1(tail)
    if "C3" in requested:
        if tail is None:
            raise RuntimeError("C3 requested without the shared tail computation")
        out["C3"] = _tail_section_c3(tail)
    if "C2" in requested:
        if phi_a is None or phi_b is None:
            raise ValueError("C2 requires phi_a and phi_b (generator phi in radians)")
        mark = time.perf_counter()
        out["C2"] = g2_phi_structure(
            model_res,
            truth_a_res,
            truth_b_res,
            cells_a,
            cells_b,
            event_key_a,
            event_key_b,
            phi_a,
            phi_b,
            grid=grid,
            seed=seed,
            n_boot=n_boot,
            n_phi_bins=n_phi_bins,
        )
        timings["C2_seconds"] = time.perf_counter() - mark
    if "C4" in requested:
        mark = time.perf_counter()
        out["C4"] = g2_mmd_cells(
            model_res,
            truth_a_res,
            truth_b_res,
            cells_a,
            cells_b,
            event_key_a,
            event_key_b,
            grid=grid,
            seed=seed,
            n_boot=n_boot,
            mmd_max_points=mmd_max_points,
            n_workers=n_workers,
            dataset_tag=dataset_tag,
            null_method=c4_null_method,
        )
        timings["C4_seconds"] = time.perf_counter() - mark
    timings["total_seconds"] = time.perf_counter() - started
    out["timing_seconds"] = {key: float(value) for key, value in timings.items()}
    return out


def g2_speed_verdict(
    cpu_mu_per_s: float | None,
    gpu_mu_per_s: float | None,
    *,
    cpu_min: float = 1.0e5,
    gpu_min: float = 1.0e6,
) -> dict[str, Any]:
    """PREREG G2 C6 judgement: CPU >= 1e5 and GPU >= 1e6 muons/s."""
    cpu_value = _finite_or_none(cpu_mu_per_s)
    gpu_value = _finite_or_none(gpu_mu_per_s)
    cpu_pass = bool(cpu_value is not None and cpu_value >= float(cpu_min))
    gpu_pass = bool(gpu_value is not None and gpu_value >= float(gpu_min))
    passed = bool(cpu_pass and gpu_pass)
    return {
        "metric": "throughput in muons per second",
        "cpu_mu_per_s": cpu_value,
        "gpu_mu_per_s": gpu_value,
        "cpu_min": float(cpu_min),
        "gpu_min": float(gpu_min),
        "cpu_pass": cpu_pass,
        "gpu_pass": gpu_pass,
        "pass": passed,
        "verdict": "pass" if passed else "fail",
        "prereg_ref": "PREREG_G2 4.2 C6 / 6.1",
    }





