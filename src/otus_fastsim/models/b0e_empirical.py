"""B0e baseline: per-cell empirical quantile response model (io_v1).

B0e uses the same frozen fine grid, cut B train sample and merge rule as B0, but
replaces the two-parameter Gaussian per cell and component by an empirical
quantile function tabulated on 1,001 equally spaced probabilities
p_k = k/1000 (k = 0..1000, endpoints included).  The three residual components

    r_k   = pt_gen / pt_reco - 1
    d_eta = eta_reco - eta_gen
    d_phi = wrap_to_pi(phi_reco - phi_gen)

are sampled independently.  For caller-supplied standard-normal noise
z[N, 3] the model computes

    u = Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))
    x = u * 1000
    value = table[floor(x)] + (x - floor(x)) * (table[floor(x) + 1] - table[floor(x)])

so that a standard-normal z reproduces the empirical residual distribution of
the cell.  The response follows the io_v1 conventions of B0:

    pt_reco  = pt / (1 + r_k)        (0 and flags bit 3 when r_k <= -1)
    eta_reco = eta + d_eta
    phi_reco = wrap_to_pi(phi + d_phi)
    q_reco   = q

The table lives in artifacts/b0e_quantiles_v1.npz, its provenance in
artifacts/b0e_quantiles_v1.json (both built by code/t7a_b0e_quantiles.py).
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
    "B0eEmpirical",
    "DEFAULT_METADATA_FILENAME",
    "DEFAULT_TABLE_FILENAME",
    "default_metadata_path",
    "default_table_path",
    "from_artifacts",
    "load_metadata",
    "load_table",
]

DEFAULT_TABLE_FILENAME = "b0e_quantiles_v1.npz"
DEFAULT_METADATA_FILENAME = "b0e_quantiles_v1.json"
COMPONENTS: tuple[str, ...] = ("r_k", "d_eta", "d_phi")
OUTPUT_NAMES: tuple[str, ...] = ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags")
INV_SQRT2 = 0.7071067811865476


def default_table_path(root: Path | None = None) -> Path:
    """Path of the checked-in quantile table (inside artifacts/)."""
    return (Path(root) / "artifacts" if root else paths.artifacts_root()) / DEFAULT_TABLE_FILENAME


def default_metadata_path(root: Path | None = None) -> Path:
    """Path of the checked-in quantile metadata (inside artifacts/)."""
    return (Path(root) / "artifacts" if root else paths.artifacts_root()) / DEFAULT_METADATA_FILENAME


def load_table(path: Path | str | None = None) -> np.ndarray:
    """Load the float32 quantile table [n_cells + 2, 3, n_quantiles]."""
    target = Path(path) if path is not None else default_table_path()
    with np.load(target, allow_pickle=False) as payload:
        if "quantiles" not in payload:
            raise KeyError(f"{target}: missing 'quantiles' array")
        table = np.asarray(payload["quantiles"], dtype=np.float32)
    return table


def load_metadata(path: Path | str | None = None) -> dict[str, Any]:
    """Load the B0e metadata JSON."""
    target = Path(path) if path is not None else default_metadata_path()
    with target.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"{target}: expected a JSON object, got {type(payload).__name__}")
    return payload


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class B0eEmpirical(nn.Module):
    """Per-cell empirical quantile response model built from a B0e table."""

    model_id = "b0e_empirical"
    cell_index_definition = "(eta_bin * n_pt_bins + pt_bin) * 2 + q_bit; outside -> n_cells + q_bit"

    def __init__(self, table: np.ndarray, meta: Mapping[str, Any], *, schema: Any = None):
        super().__init__()
        if not isinstance(meta, Mapping):
            raise TypeError(f"meta must be a mapping, got {type(meta).__name__}")
        try:
            grid = meta["grid"]
        except KeyError as exc:
            raise KeyError("metadata is missing 'grid'") from None
        eta_edges = np.asarray(grid["eta_edges"], dtype=np.float64)
        pt_edges = np.asarray(grid["pt_edges"], dtype=np.float64)
        n_eta_bins = int(grid["n_eta_bins"])
        n_pt_bins = int(grid["n_pt_bins"])
        n_cells = int(grid["n_cells"])
        _require(eta_edges.size == n_eta_bins + 1, "grid eta_edges length disagrees with n_eta_bins")
        _require(pt_edges.size == n_pt_bins + 1, "grid pt_edges length disagrees with n_pt_bins")
        _require(n_cells == 2 * n_eta_bins * n_pt_bins, "grid n_cells disagrees with 2 * n_eta_bins * n_pt_bins")
        _require(int(grid["outside_index"]) == n_cells, "grid outside_index must equal n_cells")

        table = np.asarray(table, dtype=np.float32)
        _require(table.ndim == 3, f"quantile table must be 3-D, got shape {table.shape}")
        _require(table.shape[0] == n_cells + 2, f"table has {table.shape[0]} rows, expected {n_cells + 2}")
        _require(table.shape[1] == 3, f"table has {table.shape[1]} components, expected 3")
        n_quantiles = int(table.shape[2])
        _require(n_quantiles >= 2, "quantile table needs at least two probabilities")
        _require(bool(np.all(np.isfinite(table))), "quantile table contains non-finite entries")
        _require(bool(np.all(np.diff(table.astype(np.float64), axis=-1) >= 0.0)),
                 "quantile table is not monotone in the quantile index")
        declared = meta.get("quantiles") or {}
        if "n_quantiles" in declared:
            _require(int(declared["n_quantiles"]) == n_quantiles,
                     f"metadata declares {declared['n_quantiles']} quantiles, table has {n_quantiles}")

        schema = schema or load_schema()
        self.n_eta_bins = n_eta_bins
        self.n_pt_bins = n_pt_bins
        self.n_cells = n_cells
        self.n_quantiles = n_quantiles
        self.schema_version = str(meta.get("schema_version", schema.version))
        self.params_version = str(meta.get("params_version", "v1"))
        self.dataset = str(meta.get("dataset", ""))
        self.dataset_manifest_sha256 = str(meta.get("dataset_manifest_sha256", ""))
        self.dataset_golden_values_sha256 = str(meta.get("dataset_golden_values_sha256", ""))
        self.cut = dict(meta.get("cut") or {})
        self.merge_rule = dict(meta.get("merge_rule") or {})
        self.sampling = dict(meta.get("quantiles") or {})
        self.table_summary = dict(meta.get("table") or {})
        self.params_provenance = {key: meta.get(key) for key in ("created_at_utc", "git_commit")}
        self.meta = dict(meta)
        self.grid_summary = {
            "name": str(grid.get("name", "fine")),
            "eta_edges": [float(v) for v in eta_edges],
            "pt_edges": [float(v) for v in pt_edges],
            "n_eta_bins": n_eta_bins,
            "n_pt_bins": n_pt_bins,
            "n_base_cells": int(grid.get("n_base_cells", n_eta_bins * n_pt_bins)),
            "n_cells": n_cells,
            "outside_index": n_cells,
            "cell_index": str(grid.get("cell_index", self.cell_index_definition)),
            "charge_order": list(grid.get("charge_order", (1, -1))),
        }

        self.register_buffer("quantiles", torch.as_tensor(table, dtype=torch.float32))
        self.register_buffer("eta_edges", torch.as_tensor(eta_edges, dtype=torch.float32))
        self.register_buffer("pt_edges", torch.as_tensor(pt_edges, dtype=torch.float32))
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
        """Applicability bits, identical to B0Gauss.flags_from."""
        flags = torch.zeros_like(pt, dtype=torch.int32)
        flags = flags + (pt < self.pt_min).to(torch.int32)
        flags = flags + (pt > self.pt_max).to(torch.int32) * 2
        flags = flags + (eta.abs() >= self.eta_abs_max).to(torch.int32) * 4
        flags = flags + (r_k <= -1.0).to(torch.int32) * 8
        return flags.to(torch.uint8)

    # ------------------------------------------------------------------ sampler
    def sample_residuals(
        self,
        q: torch.Tensor,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw residual vectors [n, 3] from the cell quantile tables.

        Returns (residuals, cell_index).  All operations are plain tensor ops so
        the sampler survives the ONNX export.
        """
        pt = pt.to(torch.float32)
        eta = eta.to(torch.float32)
        z = z.to(torch.float32)
        index = self.cell_index(pt, eta, q)
        u = 0.5 * (1.0 + torch.erf(z * INV_SQRT2))
        u = u.clamp(min=0.0, max=1.0)
        x = u * float(self.n_quantiles - 1)
        i0 = torch.floor(x).to(torch.int64).clamp(min=0, max=self.n_quantiles - 2)
        frac = x - i0.to(torch.float32)

        n_rows = int(index.shape[0])
        offsets = torch.arange(3, dtype=torch.int64, device=index.device) * self.n_quantiles
        base = index.unsqueeze(1) * (3 * self.n_quantiles) + offsets.unsqueeze(0)
        flat = self.quantiles.reshape(-1)
        q0 = flat[base + i0]
        q1 = flat[base + i0 + 1]
        residuals = q0 + (q1 - q0) * frac
        if residuals.shape[0] != n_rows:  # pragma: no cover - defensive
            raise RuntimeError("residual table lookup returned a wrong batch size")
        return residuals.to(torch.float32), index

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
        residuals, _index = self.sample_residuals(q, pt, eta, phi, z)
        r_k = residuals[:, 0]
        d_eta = residuals[:, 1]
        d_phi = residuals[:, 2]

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
    def from_artifacts(
        cls,
        table_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
        *,
        schema: Any = None,
    ) -> "B0eEmpirical":
        """Build a model from the checked-in table + metadata (or explicit paths)."""
        return cls(load_table(table_path), load_metadata(metadata_path), schema=schema)

    def metadata(self) -> dict[str, str]:
        """Provenance strings merged into the ONNX metadata by export.export_model."""
        cut = self.cut
        grid = self.grid_summary
        table = self.table_summary
        return {
            "model_id": self.model_id,
            "params_version": self.params_version,
            "r_k_variant": str(cut.get("name", "")),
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
            "n_quantiles": str(self.n_quantiles),
            "quantile_table_sha256": str(table.get("sha256", "")),
            "quantile_table_file": str(table.get("file", "")),
            "params_created_at_utc": str(self.params_provenance.get("created_at_utc", "")),
            "params_git_commit": str(self.params_provenance.get("git_commit", "")),
        }


def from_artifacts(
    table_path: Path | str | None = None,
    metadata_path: Path | str | None = None,
    *,
    schema: Any = None,
) -> B0eEmpirical:
    """Module-level convenience wrapper around B0eEmpirical.from_artifacts."""
    return B0eEmpirical.from_artifacts(table_path, metadata_path, schema=schema)
