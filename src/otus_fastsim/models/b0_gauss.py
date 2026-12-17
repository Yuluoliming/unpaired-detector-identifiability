"""B0 baseline: per-cell two-parameter Gaussian response model (io_v1).

The model is a lookup table estimated from the train split of
`sim12353_muons_v1` under cut B (`pass_dxy == 1`).  For each cell of the frozen
fine grid (12 |eta| bins x 12 log pT bins x 2 charges) plus one outside bucket per
charge, the residuals

    r_k   = pt_gen / pt_reco - 1
    d_eta = eta_reco - eta_gen
    d_phi = wrap_to_pi(phi_reco - phi_gen)

are described by a median and a 68% half-width (sigma68).  Given caller-supplied
standard-normal noise z[N, 3] the response is

    r_k   = med_rk   + sigma_rk   * z[:, 0]
    d_eta = med_eta  + sigma_eta  * z[:, 1]
    d_phi = med_phi  + sigma_phi  * z[:, 2]
    pt_reco  = pt / (1 + r_k)        (0 and flags bit 3 when r_k <= -1)
    eta_reco = eta + d_eta
    phi_reco = wrap_to_pi(phi + d_phi)
    q_reco   = q

The cell index follows the frozen convention
`(eta_bin * n_pt_bins + pt_bin) * 2 + q_bit` with `q_bit = 0` for q = +1 and
`q_bit = 1` for q = -1; out-of-grid inputs map to `outside_index + q_bit`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from .. import paths
from ..schema import load_schema

__all__ = [
    "B0Gauss",
    "COMPONENTS",
    "DEFAULT_PARAMS_FILENAME",
    "default_params_path",
    "from_params",
    "from_params_json",
    "load_params",
]

DEFAULT_PARAMS_FILENAME = "b0_gauss_params_v1.json"
COMPONENTS: tuple[str, ...] = ("r_k", "d_eta", "d_phi")
OUTPUT_NAMES: tuple[str, ...] = ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags")


def default_params_path(root: Path | None = None) -> Path:
    """Path of the checked-in parameter table (inside artifacts/, git-ignored)."""
    return (Path(root) / "artifacts" if root else paths.artifacts_root()) / DEFAULT_PARAMS_FILENAME


def load_params(path: Path | str | None = None) -> dict[str, Any]:
    """Load the B0 parameter JSON from disk (default: artifacts/b0_gauss_params_v1.json)."""
    target = Path(path) if path is not None else default_params_path()
    with target.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"{target}: expected a JSON object, got {type(payload).__name__}")
    return payload

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _grid_arrays(grid: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Validated (eta_edges, pt_edges) of the fine grid."""
    try:
        eta_edges = np.asarray(grid["eta_edges"], dtype=np.float64)
        pt_edges = np.asarray(grid["pt_edges"], dtype=np.float64)
    except KeyError as exc:
        raise KeyError(f"grid is missing {exc.args[0]!r}") from None
    _require(eta_edges.ndim == 1 and eta_edges.size >= 2, "grid eta_edges must be 1-D and non-empty")
    _require(pt_edges.ndim == 1 and pt_edges.size >= 2, "grid pt_edges must be 1-D and non-empty")
    _require(bool(np.all(np.diff(eta_edges) > 0)), "grid eta_edges must be strictly increasing")
    _require(bool(np.all(np.diff(pt_edges) > 0)), "grid pt_edges must be strictly increasing")
    return eta_edges, pt_edges


def _table_from_cells(
    params: Mapping[str, Any],
    *,
    n_cells: int,
    n_eta_bins: int,
    n_pt_bins: int,
) -> dict[str, np.ndarray]:
    """Scatter the per-cell parameter records into dense (n_cells + 2,) arrays."""
    med = {name: np.full(n_cells + 2, np.nan, dtype=np.float64) for name in COMPONENTS}
    sigma = {name: np.full(n_cells + 2, np.nan, dtype=np.float64) for name in COMPONENTS}
    seen: set[int] = set()
    try:
        cells = params["cells"]
        outside = params["outside"]
    except KeyError as exc:
        raise KeyError(f"parameter table is missing {exc.args[0]!r}") from None
    _require(len(cells) == n_cells, f"expected {n_cells} cells, found {len(cells)}")

    for record in cells:
        index = int(record["cell"])
        _require(0 <= index < n_cells, f"cell index {index} outside [0, {n_cells})")
        _require(index not in seen, f"duplicate cell index {index}")
        seen.add(index)
        eta_bin = int(record["eta_bin"])
        pt_bin = int(record["pt_bin"])
        q = int(record["q"])
        _require(0 <= eta_bin < n_eta_bins, f"cell {index}: eta_bin {eta_bin} out of range")
        _require(0 <= pt_bin < n_pt_bins, f"cell {index}: pt_bin {pt_bin} out of range")
        _require(q in (1, -1), f"cell {index}: q must be +1 or -1, got {q}")
        expected = (eta_bin * n_pt_bins + pt_bin) * 2 + (0 if q == 1 else 1)
        _require(index == expected, f"cell {index}: index disagrees with the frozen formula ({expected})")
        _require(int(record["n"]) > 0, f"cell {index}: empty cell")
        for name in COMPONENTS:
            values = record["params"][name]
            med[name][index] = float(values["med"])
            sigma[name][index] = float(values["sigma68"])

    missing = sorted(set(range(n_cells)) - seen)
    _require(not missing, f"parameter table misses {len(missing)} cells (first: {missing[:5]})")

    _require(len(outside) == 2, f"expected 2 outside buckets, found {len(outside)}")
    outside_q: set[int] = set()
    for record in outside:
        q = int(record["q"])
        _require(q in (1, -1), f"outside bucket q must be +1 or -1, got {q}")
        _require(q not in outside_q, f"duplicate outside bucket for q = {q}")
        outside_q.add(q)
        index = n_cells + (0 if q == 1 else 1)
        _require(int(record["n"]) > 0, f"outside bucket q = {q}: empty")
        for name in COMPONENTS:
            values = record["params"][name]
            med[name][index] = float(values["med"])
            sigma[name][index] = float(values["sigma68"])

    for name in COMPONENTS:
        _require(bool(np.all(np.isfinite(med[name]))), f"{name}: non-finite medians in the table")
        _require(bool(np.all(np.isfinite(sigma[name]))), f"{name}: non-finite sigma68 in the table")
        _require(bool(np.all(sigma[name] >= 0.0)), f"{name}: negative sigma68 in the table")
    return med, sigma


class B0Gauss(nn.Module):
    """Per-cell Gaussian response model built from a B0 parameter table."""

    model_id = "b0_gauss"
    cell_index_definition = "(eta_bin * n_pt_bins + pt_bin) * 2 + q_bit; outside -> n_cells + q_bit"

    def __init__(self, params: Mapping[str, Any], *, schema: Any = None):
        super().__init__()
        if not isinstance(params, Mapping):
            raise TypeError(f"params must be a mapping, got {type(params).__name__}")
        try:
            grid = params["grid"]
        except KeyError as exc:
            raise KeyError("parameter table is missing 'grid'") from None
        eta_edges, pt_edges = _grid_arrays(grid)
        n_eta_bins = int(grid["n_eta_bins"])
        n_pt_bins = int(grid["n_pt_bins"])
        n_cells = int(grid["n_cells"])
        _require(eta_edges.size == n_eta_bins + 1, "grid eta_edges length disagrees with n_eta_bins")
        _require(pt_edges.size == n_pt_bins + 1, "grid pt_edges length disagrees with n_pt_bins")
        _require(n_cells == 2 * n_eta_bins * n_pt_bins, "grid n_cells disagrees with 2 * n_eta_bins * n_pt_bins")
        _require(int(grid["outside_index"]) == n_cells, "grid outside_index must equal n_cells")

        med, sigma = _table_from_cells(
            params, n_cells=n_cells, n_eta_bins=n_eta_bins, n_pt_bins=n_pt_bins
        )
        schema = schema or load_schema()

        self.n_eta_bins = n_eta_bins
        self.n_pt_bins = n_pt_bins
        self.n_cells = n_cells
        self.schema_version = str(params.get("schema_version", schema.version))
        self.params_version = str(params.get("params_version", "v1"))
        self.dataset = str(params.get("dataset", ""))
        self.dataset_manifest_sha256 = str(params.get("dataset_manifest_sha256", ""))
        self.dataset_golden_values_sha256 = str(params.get("dataset_golden_values_sha256", ""))
        self.cut = dict(params.get("cut") or {})
        self.rk_sample = str(self.cut.get("name", "pass_dxy_eq_1"))
        self.sampling = dict(params.get("sampling") or {})
        self.merge_rule = dict(params.get("merge_rule") or {})
        self.params_provenance = {
            key: params.get(key) for key in ("created_at_utc", "git_commit")
        }
        self.grid_summary = {
            "name": str(grid.get("name", "fine")),
            "eta_edges": [float(value) for value in eta_edges],
            "pt_edges": [float(value) for value in pt_edges],
            "n_eta_bins": n_eta_bins,
            "n_pt_bins": n_pt_bins,
            "n_base_cells": int(grid.get("n_base_cells", n_eta_bins * n_pt_bins)),
            "n_cells": n_cells,
            "outside_index": n_cells,
            "cell_index": str(grid.get("cell_index", self.cell_index_definition)),
            "charge_order": list(grid.get("charge_order", (1, -1))),
        }

        self.register_buffer("eta_edges", torch.as_tensor(eta_edges, dtype=torch.float32))
        self.register_buffer("pt_edges", torch.as_tensor(pt_edges, dtype=torch.float32))
        for name in COMPONENTS:
            suffix = "rk" if name == "r_k" else name
            self.register_buffer(f"med_{suffix}", torch.as_tensor(med[name], dtype=torch.float32))
            self.register_buffer(f"sigma_{suffix}", torch.as_tensor(sigma[name], dtype=torch.float32))
        self.register_buffer("pt_min", torch.tensor(schema.pt_min_gev, dtype=torch.float32))
        self.register_buffer("pt_max", torch.tensor(schema.pt_max_gev, dtype=torch.float32))
        self.register_buffer("eta_abs_max", torch.tensor(schema.abs_eta_max, dtype=torch.float32))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _bucket_index(values: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """Half-open bin index: number of interior edges <= value, clamped to [0, n_bins)."""
        n_bins = int(edges.shape[0]) - 1
        counts = (values.unsqueeze(-1) >= edges[1:-1]).sum(dim=-1)
        return counts.clamp(min=0, max=n_bins - 1)

    @staticmethod
    def _fold_phi(phi: torch.Tensor) -> torch.Tensor:
        """Fold an azimuth into (-pi, pi] like StubGauss does."""
        pi = torch.full((), float(np.pi), dtype=phi.dtype, device=phi.device)
        two_pi = torch.full((), 2.0 * float(np.pi), dtype=phi.dtype, device=phi.device)
        wrapped = torch.remainder(phi + pi, two_pi) - pi
        return torch.where(wrapped <= -pi, pi, wrapped)

    def cell_index(self, pt: torch.Tensor, eta: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Frozen fine-grid index, including the per-charge outside bucket."""
        pt = pt.to(torch.float32)
        eta = eta.to(torch.float32)
        eta_abs = eta.abs()
        eta_bin = self._bucket_index(eta_abs, self.eta_edges)
        pt_bin = self._bucket_index(pt, self.pt_edges)
        q_bit = (q.to(torch.int64) != 1).to(torch.int64)
        base = eta_bin * self.n_pt_bins + pt_bin
        outside = (
            (eta_abs >= self.eta_edges[-1])
            | (pt < self.pt_edges[0])
            | (pt >= self.pt_edges[-1])
        )
        return torch.where(outside, self.n_cells + q_bit, base * 2 + q_bit)

    def flags_from(self, pt: torch.Tensor, eta: torch.Tensor, r_k: torch.Tensor) -> torch.Tensor:
        """Applicability bits, identical to StubGauss.flags_from."""
        flags = torch.zeros_like(pt, dtype=torch.int32)
        flags = flags + (pt < self.pt_min).to(torch.int32)
        flags = flags + (pt > self.pt_max).to(torch.int32) * 2
        flags = flags + (eta.abs() >= self.eta_abs_max).to(torch.int32) * 4
        flags = flags + (r_k <= -1.0).to(torch.int32) * 8
        return flags.to(torch.uint8)

    # ------------------------------------------------------------------ modules
    def forward(
        self,
        q: torch.Tensor,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        z: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pt = pt.to(torch.float32)
        eta = eta.to(torch.float32)
        phi = phi.to(torch.float32)
        z = z.to(torch.float32)
        index = self.cell_index(pt, eta, q)
        z0, z1, z2 = z[:, 0], z[:, 1], z[:, 2]
        r_k = self.med_rk[index] + self.sigma_rk[index] * z0
        d_eta = self.med_d_eta[index] + self.sigma_d_eta[index] * z1
        d_phi = self.med_d_phi[index] + self.sigma_d_phi[index] * z2

        invalid = r_k <= -1.0
        pt_reco = torch.where(invalid, torch.zeros_like(pt), pt / (1.0 + r_k))
        eta_reco = eta + d_eta
        phi_reco = self._fold_phi(phi + d_phi)
        q_reco = q.to(torch.int8)
        flags = self.flags_from(pt, eta, r_k)
        return {
            "pt_reco": pt_reco.to(torch.float32),
            "eta_reco": eta_reco.to(torch.float32),
            "phi_reco": phi_reco.to(torch.float32),
            "q_reco": q_reco,
            "flags": flags,
        }

    # ------------------------------------------------------------------ metadata
    @classmethod
    def from_params(cls, params: Mapping[str, Any], *, schema: Any = None) -> "B0Gauss":
        """Build a model from an already-loaded parameter mapping."""
        return cls(params, schema=schema)

    @classmethod
    def from_params_json(cls, path: Path | str | None = None, *, schema: Any = None) -> "B0Gauss":
        """Build a model from artifacts/b0_gauss_params_v1.json (or an explicit path)."""
        return cls(load_params(path), schema=schema)

    def metadata(self) -> dict[str, str]:
        """Provenance strings merged into the ONNX metadata by export.export_model."""
        cut = self.cut
        grid = self.grid_summary
        return {
            "model_id": self.model_id,
            "params_version": self.params_version,
            "r_k_variant": self.rk_sample,
            "dataset": self.dataset,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "dataset_golden_values_sha256": self.dataset_golden_values_sha256,
            "cut": json.dumps(cut, sort_keys=True),
            "cut_name": str(cut.get("name", "")),
            "cut_definition": str(cut.get("definition", "")),
            "cut_split": str(cut.get("split", "")),
            "cut_n_used": str(cut.get("n_used", "")),
            "grid": json.dumps(grid, sort_keys=True),
            "grid_eta_edges": json.dumps(grid["eta_edges"]),
            "grid_pt_edges": json.dumps(grid["pt_edges"]),
            "n_cells": str(self.n_cells),
            "outside_bucket": f"{self.n_cells} + q_bit",
            "n_merges": str(self.merge_rule.get("n_merges", "")),
            "merge_rule_min_events": str(self.merge_rule.get("min_events", "")),
            "sampling": json.dumps(self.sampling, sort_keys=True),
            "params_created_at_utc": str(self.params_provenance.get("created_at_utc", "")),
            "params_git_commit": str(self.params_provenance.get("git_commit", "")),
        }


def from_params(params: Mapping[str, Any], *, schema: Any = None) -> B0Gauss:
    """Module-level convenience wrapper around B0Gauss.from_params."""
    return B0Gauss(params, schema=schema)


def from_params_json(path: Path | str | None = None, *, schema: Any = None) -> B0Gauss:
    """Load artifacts/b0_gauss_params_v1.json and build a B0Gauss model."""
    return B0Gauss.from_params_json(path, schema=schema)
