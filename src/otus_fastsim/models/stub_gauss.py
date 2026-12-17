"""Placeholder response model: per-cell Gaussian in the residual r_k.

This is a stand-in with a known, documented behaviour, not a physics model. It exists
to freeze the io_v1 interface, the ONNX export path and the number plumbing; the real
model replaces this class behind the same signature.

For each muon:

    cell     = bucket(|eta|, eta_edges) * n_pt_bins + bucket(pt, pt_edges)
    r_k      = med[cell] + sigma68[cell] * z[:, 0]
    d_eta    = 0
    d_phi    = 0

with the medians and sigmas68 taken from the per-cell table of golden_values.json and
rows outside the grid falling into the nearest edge cell. z is an input, so the output
is deterministic for fixed inputs. Bucketing is written with comparisons and a sum,
which exports to plain ONNX ops (no ai.onnx.ml.Bucketize dependency).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .. import paths
from ..schema import load_schema

__all__ = [
    "StubGauss",
    "DEFAULT_ETA_EDGES",
    "DEFAULT_PT_EDGES",
    "DEFAULT_RK_SAMPLE",
    "load_golden_payload",
    "rk_cells",
    "table_from_payload",
]

#: D4 grid edges (GeV for pT), used when the golden file does not carry a grid.
DEFAULT_ETA_EDGES: tuple[float, ...] = (0.0, 0.6, 1.2, 1.8, 2.4)
DEFAULT_PT_EDGES: tuple[float, ...] = (3.5, 5.0, 8.0, 15.0, 40.0, 200.0)

#: Which sample of the v1 golden file the stub table comes from by default.  Cut B
#: (|dxy| < 0.05 cm) is the D4 default; pass sample_key="pass_dxy_all" for cut A.
DEFAULT_RK_SAMPLE = "pass_dxy_eq_1"


def rk_cells(
    payload: Mapping[str, Any], *, sample_key: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (per-cell entries, reference statistics) for either golden layout.

    v0 carries r_k.train_cells / train_all / train_outside_grid directly.  v1 carries
    r_k.samples.<sample_key>.cells with the same entry fields; the default sample is
    pass_dxy_eq_1 (cut B, |Muon_dxy| < 0.05 cm), pass sample_key="pass_dxy_all" to read
    the cut A table from the same file.
    """
    rk = payload.get("r_k") or {}
    cells = rk.get("train_cells")
    if cells:
        return list(cells), {
            "all": rk.get("train_all") or {},
            "outside": rk.get("train_outside_grid") or {},
            "variant": None,
            "n_used": rk.get("n_used"),
        }
    samples = rk.get("samples") or {}
    if not samples:
        raise ValueError("golden values carry no r_k cell table")
    key = sample_key or DEFAULT_RK_SAMPLE
    if key not in samples:
        key = sorted(samples)[0]
    entry = samples[key]
    cells = entry.get("cells")
    if not cells:
        raise ValueError("golden values carry no per-cell table for sample %r" % key)
    return list(cells), {
        "all": entry.get("all") or {},
        "outside": entry.get("outside_grid") or {},
        "variant": key,
        "n_used": entry.get("n_used"),
    }


def _is_inside(path: Path, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
    except ValueError:
        return False
    return True


def load_golden_payload(golden: Any) -> tuple[dict[str, Any], Any]:
    """Return (payload, GoldenSource or None) for a mapping, a path or None.

    None resolves the dataset golden values first, then the checked-in copy under
    tests/golden/ that lets unit tests and the ONNX export run without the dataset.
    """
    if isinstance(golden, Mapping):
        return dict(golden), None
    if golden is None:
        fallback = paths.workspace_root() / "tests" / "otus_fastsim" / "golden" / "golden_values.json"
        source = paths.find_golden_values(fallback=[fallback])
    else:
        path = Path(golden)
        if not path.is_file():
            raise FileNotFoundError(f"golden values not found: {path}")
        source = paths.GoldenSource(
            path=path,
            dataset=path.parent.name,
            sha256=paths.sha256_file(path),
            in_repository=_is_inside(path, paths.repo_root()),
        )
    payload = json.loads(Path(source.path).read_text(encoding="utf-8"))
    # the file itself names the dataset; the directory is only a fallback label
    declared = payload.get("dataset")
    if declared and str(declared) != source.dataset:
        source = paths.GoldenSource(
            path=source.path,
            dataset=str(declared),
            sha256=source.sha256,
            in_repository=source.in_repository,
        )
    return payload, source


def table_from_payload(
    payload: Mapping[str, Any],
    *,
    eta_edges: Sequence[float] | None = None,
    pt_edges: Sequence[float] | None = None,
    sample_key: str | None = None,
) -> dict[str, Any]:
    """Flatten the per-cell med/sigma68 table of a golden-values payload.

    Returns float32 numpy arrays eta_edges, pt_edges, med, sigma68 plus the grid
    description strings used for provenance metadata.
    """
    grid = payload.get("grid") or {}
    eta = np.asarray(
        eta_edges if eta_edges is not None else grid.get("eta_edges", DEFAULT_ETA_EDGES),
        dtype=np.float32,
    )
    pt = np.asarray(
        pt_edges if pt_edges is not None else grid.get("pt_edges", DEFAULT_PT_EDGES),
        dtype=np.float32,
    )
    if eta.ndim != 1 or pt.ndim != 1 or eta.size < 2 or pt.size < 2:
        raise ValueError("grid edges must be 1-D arrays with at least two entries")
    if not np.all(np.diff(eta) > 0) or not np.all(np.diff(pt) > 0):
        raise ValueError("grid edges must be strictly increasing")
    n_eta = int(eta.size - 1)
    n_pt = int(pt.size - 1)
    n_cells = n_eta * n_pt

    cells, reference = rk_cells(payload, sample_key=sample_key)
    med = np.full(n_cells, np.nan, dtype=np.float32)
    sig = np.full(n_cells, np.nan, dtype=np.float32)
    for entry in cells:
        index = int(entry["cell"])
        if not 0 <= index < n_cells:
            raise ValueError(f"cell index {index} outside [0, {n_cells})")
        eta_bin = entry.get("eta_bin")
        pt_bin = entry.get("pt_bin")
        if eta_bin is not None and pt_bin is not None:
            expected = int(eta_bin) * n_pt + int(pt_bin)
            if expected != index:
                raise ValueError(
                    f"cell {index}: eta_bin*{n_pt}+pt_bin gives {expected}; the payload "
                    "grid order is not eta-major, pT-minor"
                )
        med[index] = float(entry["med"])
        sig[index] = float(entry["sigma68"])
    missing = np.flatnonzero(~np.isfinite(med) | ~np.isfinite(sig))
    if missing.size:
        raise ValueError(f"golden values miss {missing.size} of {n_cells} grid cells")
    if not np.all(sig >= 0):
        raise ValueError("sigma68 must be non-negative")
    return {
        "eta_edges": eta,
        "pt_edges": pt,
        "med": med,
        "sigma68": sig,
        "n_eta_bins": n_eta,
        "n_pt_bins": n_pt,
        "cell_index": str(grid.get("cell_index", "eta_bin*n_pt_bins+pt_bin")),
        "outside_bucket": str(grid.get("outside_bucket", "nearest edge cell")),
        "r_k_variant": reference["variant"],
        "train_all": reference["all"],
        "train_outside_grid": reference["outside"],
        "n_used": reference["n_used"],
    }


def _bucket_index(values: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Bin index of each value, clamped into [0, n_bins-1].

    Counts the interior edges <= value, so out-of-range values land in the nearest edge
    bin. Comparison plus sum exports to plain ONNX ops.
    """
    n_bins = edges.shape[0] - 1
    counts = (values.unsqueeze(-1) >= edges[1:-1]).sum(dim=-1)
    return counts.clamp(min=0, max=n_bins - 1)


def _fold_phi(phi: torch.Tensor) -> torch.Tensor:
    """Fold azimuth into (-pi, pi] with tensor ops only."""
    pi = torch.full((), float(np.pi), dtype=phi.dtype, device=phi.device)
    wrapped = torch.remainder(phi + pi, pi * 2.0) - pi
    return torch.where(wrapped <= -pi, pi, wrapped)


class StubGauss(nn.Module):
    """Per-cell Gaussian placeholder model, ONNX-exportable.

    forward(q, pt, eta, phi, z) returns a dict with pt_reco, eta_reco, phi_reco
    (float32), q_reco (int8) and flags (uint8), each shaped [N].  Extra keyword
    arguments are forwarded to table_from_payload, so sample_key="pass_dxy_all"
    selects the cut A table while the default is cut B (pass_dxy_eq_1).
    """

    def __init__(self, golden: Any = None, **table_kwargs: Any) -> None:
        super().__init__()
        payload, source = load_golden_payload(golden)
        table = table_from_payload(payload, **table_kwargs)
        schema = load_schema()

        self.register_buffer("eta_edges", torch.as_tensor(table["eta_edges"]))
        self.register_buffer("pt_edges", torch.as_tensor(table["pt_edges"]))
        self.register_buffer("med", torch.as_tensor(table["med"]))
        self.register_buffer("sigma68", torch.as_tensor(table["sigma68"]))
        self.register_buffer("pt_min", torch.tensor(float(schema.pt_min_gev)))
        self.register_buffer("pt_max", torch.tensor(float(schema.pt_max_gev)))
        self.register_buffer("eta_abs_max", torch.tensor(float(schema.abs_eta_max)))

        self.n_pt_bins = int(table["n_pt_bins"])
        self.n_eta_bins = int(table["n_eta_bins"])
        self.schema_version = schema.version
        self.model_id = "stub_gauss"
        self.table_metadata: dict[str, Any] = {
            "n_cells": int(table["med"].size),
            "n_eta_bins": self.n_eta_bins,
            "n_pt_bins": self.n_pt_bins,
            "eta_edges": [float(v) for v in table["eta_edges"]],
            "pt_edges": [float(v) for v in table["pt_edges"]],
            "cell_index": table["cell_index"],
            "outside_bucket": table["outside_bucket"],
            "grid_source": "golden_values.grid" if "grid" in payload else "defaults",
        }
        self.golden_metadata: dict[str, str] = (
            dict(source.as_metadata())
            if source is not None
            else {"golden_values_path": "in-memory"}
        )
        if table.get("r_k_variant"):
            self.golden_metadata["r_k_variant"] = str(table["r_k_variant"])
        if table.get("train_all"):
            self.golden_metadata["train_all_med"] = str(table["train_all"].get("med"))
            self.golden_metadata["train_all_sigma68"] = str(table["train_all"].get("sigma68"))
        self.golden_metadata["dataset_n_rows"] = str(
            (payload.get("n_rows") or {}).get("total", "unknown")
        )

    # -- helpers --------------------------------------------------------
    def cell_index(self, pt: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        """Flat grid cell per row: eta-major, pT-minor, nearest cell outside the grid."""
        eta_bin = _bucket_index(eta.abs(), self.eta_edges)
        pt_bin = _bucket_index(pt, self.pt_edges)
        return eta_bin * self.n_pt_bins + pt_bin

    def residual_rk(self, pt: torch.Tensor, eta: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """r_k = med[cell] + sigma68[cell] * z[:, 0]."""
        cell = self.cell_index(pt, eta)
        med = self.med.index_select(0, cell)
        sig = self.sigma68.index_select(0, cell)
        return med + sig * z[:, 0]

    def flags_from(self, pt: torch.Tensor, eta: torch.Tensor, r_k: torch.Tensor) -> torch.Tensor:
        """io_v1 flag byte; bit order mirrors validity.py and schema/io_v1.yaml."""
        flags = torch.zeros_like(pt, dtype=torch.int32)
        flags = flags + (pt < self.pt_min).to(torch.int32) * 1
        flags = flags + (pt > self.pt_max).to(torch.int32) * 2
        flags = flags + (eta.abs() >= self.eta_abs_max).to(torch.int32) * 4
        flags = flags + (r_k <= -1.0).to(torch.int32) * 8
        return flags.to(torch.uint8)

    # -- forward --------------------------------------------------------
    def forward(
        self,
        q: torch.Tensor,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        z: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Deterministic reco kinematics, one row per muon."""
        r_k = self.residual_rk(pt, eta, z)
        bad = r_k <= -1.0
        denom = torch.where(bad, torch.ones_like(r_k), 1.0 + r_k)
        pt_reco = torch.where(bad, torch.zeros_like(r_k), pt / denom)
        eta_reco = eta
        phi_reco = _fold_phi(phi)
        flags = self.flags_from(pt, eta, r_k)
        return {
            "pt_reco": pt_reco.to(torch.float32),
            "eta_reco": eta_reco.to(torch.float32),
            "phi_reco": phi_reco.to(torch.float32),
            "q_reco": q.to(torch.int8),
            "flags": flags,
        }

    # -- provenance -----------------------------------------------------
    def metadata(self) -> dict[str, str]:
        """Flat string metadata written into the exported ONNX model."""
        out = {
            "model_id": self.model_id,
            "schema_version": self.schema_version,
            "cell_index": str(self.table_metadata["cell_index"]),
            "outside_bucket": str(self.table_metadata["outside_bucket"]),
            "n_cells": str(self.table_metadata["n_cells"]),
            "grid_eta_edges": json.dumps(self.table_metadata["eta_edges"]),
            "grid_pt_edges": json.dumps(self.table_metadata["pt_edges"]),
        }
        out.update({k: str(v) for k, v in self.golden_metadata.items()})
        return out

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            "StubGauss(cells="
            + str(self.n_eta_bins)
            + "x"
            + str(self.n_pt_bins)
            + ", golden="
            + self.golden_metadata.get("golden_values_path", "?")
            + ")"
        )
