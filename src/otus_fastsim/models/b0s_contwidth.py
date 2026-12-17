"""B0s: lookup response model with a continuous width and the simulation phi map (io_v1).

The curvature residual r_k = pt_gen / pt_reco - 1 is the sum of two parts.

1. A table part.  With u = Phi(z_0), cell = frozen fine-grid cell of (|eta|, pt, q):

       inside the grid and 0.001 <= u <= 0.999:
           r = t3[cell, i_med] + sigma_hat(pt, eta_bin) * Q(tt[cell], u)
       otherwise:
           r = Q(t3[cell], u)

   Q(row, u) is linear interpolation of a row tabulated on 1,011 probabilities:
   k/1000 for k = 0..1000 plus five extra points at each end,
   1e-3 * {1/32, 1/16, 1/8, 1/4, 1/2} and their mirror images.  t3 holds quantiles
   of the residual, tt quantiles of the standardised residual (r - median) / sigma_hat.
   ln sigma_hat is piecewise linear in ln pt through twelve nodes per |eta| bin
   (arrays xn, yn), extended linearly beyond the first and last node.

2. A map part, q * (pt / 45) * cmap[row, col] for |eta| < 2.4, with
   row = min(int((eta + 2.4) * (48 / 4.8)), 47) and
   col = min(int((phi + pi) * (96 / (2 pi))), 95).

d_eta and d_phi are drawn exactly as in B0eEmpirical from the 1,001-point tables of
artifacts/b0e_quantiles_v2.npz (array ang here), with u = Phi(z_1), Phi(z_2).

Precision.  u is computed in float32 (onnxruntime has no float64 Erf).  Everything
that follows on the r_k path (cell index, table index, interpolation, width, map) is
done in float64 on the float32 inputs, so that the model agrees with the float64
reference implementation used in the audits (FND5l, kernel "Sb", plus the map).
The d_eta / d_phi path is float32 and is the B0eEmpirical code unchanged.

Outputs follow the io_v1 conventions of B0:

    pt_reco  = pt / (1 + r_k)        (0 and flags bit 3 when r_k <= -1)
    eta_reco = eta + d_eta
    phi_reco = wrap_to_pi(phi + d_phi)
    q_reco   = q

The arrays live in artifacts/b0s_contwidth_v1.npz, their provenance in
artifacts/b0s_contwidth_v1.json.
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
    "B0sContWidth",
    "ARRAY_NAMES",
    "DEFAULT_METADATA_FILENAME",
    "DEFAULT_TABLE_FILENAME",
    "default_metadata_path",
    "default_table_path",
    "expected_probabilities",
    "from_artifacts",
    "load_arrays",
    "load_metadata",
]

DEFAULT_TABLE_FILENAME = "b0s_contwidth_v1.npz"
DEFAULT_METADATA_FILENAME = "b0s_contwidth_v1.json"
ARRAY_NAMES: tuple[str, ...] = ("probabilities", "t3", "tt", "xn", "yn", "cmap", "ang")
OUTPUT_NAMES: tuple[str, ...] = ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags")
INV_SQRT2 = 0.7071067811865476
N_EXTRA = 5            # extra probabilities at each end, besides 0 and 1
N_UNIFORM = 1000       # k / 1000, k = 0..1000
U_LO = 0.001           # the width scaling applies for U_LO <= u <= U_HI
U_HI = 0.999
MAP_PT_REF = 45.0
MAP_ETA_MAX = 2.4
MAP_ETA_SPAN = 4.8


def expected_probabilities() -> np.ndarray:
    """The 1,011 probabilities the table index formula of this module assumes."""
    lows = 1e-3 * np.array([0.0, 1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0])
    return np.concatenate([lows, np.arange(1, 1000) / 1000.0, (1.0 - lows)[::-1]])


def default_table_path(root: Path | None = None) -> Path:
    """Path of the checked-in arrays (inside artifacts/)."""
    return (Path(root) / "artifacts" if root else paths.artifacts_root()) / DEFAULT_TABLE_FILENAME


def default_metadata_path(root: Path | None = None) -> Path:
    """Path of the checked-in metadata (inside artifacts/)."""
    return (Path(root) / "artifacts" if root else paths.artifacts_root()) / DEFAULT_METADATA_FILENAME


def load_arrays(path: Path | str | None = None) -> dict[str, np.ndarray]:
    """Load the seven arrays of the model from an .npz file."""
    target = Path(path) if path is not None else default_table_path()
    with np.load(target, allow_pickle=False) as payload:
        missing = [name for name in ARRAY_NAMES if name not in payload]
        if missing:
            raise KeyError(f"{target}: missing arrays {missing}")
        return {name: np.array(payload[name]) for name in ARRAY_NAMES}


def load_metadata(path: Path | str | None = None) -> dict[str, Any]:
    """Load the B0s metadata JSON."""
    target = Path(path) if path is not None else default_metadata_path()
    with target.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"{target}: expected a JSON object, got {type(payload).__name__}")
    return payload


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class B0sContWidth(nn.Module):
    """Continuous-width lookup response model built from the B0s arrays."""

    model_id = "b0s_contwidth"
    cell_index_definition = "(eta_bin * n_pt_bins + pt_bin) * 2 + q_bit; outside -> n_cells + q_bit"

    def __init__(self, arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any], *, schema: Any = None):
        super().__init__()
        if not isinstance(meta, Mapping):
            raise TypeError(f"meta must be a mapping, got {type(meta).__name__}")
        if "grid" not in meta:
            raise KeyError("metadata is missing 'grid'")
        grid = meta["grid"]
        eta_edges = np.asarray(grid["eta_edges"], dtype=np.float64)
        pt_edges = np.asarray(grid["pt_edges"], dtype=np.float64)
        n_eta_bins = int(grid["n_eta_bins"])
        n_pt_bins = int(grid["n_pt_bins"])
        n_cells = int(grid["n_cells"])
        _require(eta_edges.size == n_eta_bins + 1, "grid eta_edges length disagrees with n_eta_bins")
        _require(pt_edges.size == n_pt_bins + 1, "grid pt_edges length disagrees with n_pt_bins")
        _require(n_cells == 2 * n_eta_bins * n_pt_bins, "grid n_cells disagrees with 2 * n_eta_bins * n_pt_bins")
        _require(int(grid["outside_index"]) == n_cells, "grid outside_index must equal n_cells")

        missing = [name for name in ARRAY_NAMES if name not in arrays]
        _require(not missing, f"missing arrays {missing}")
        prob = np.asarray(arrays["probabilities"], dtype=np.float64)
        t3 = np.asarray(arrays["t3"], dtype=np.float32)
        tt = np.asarray(arrays["tt"], dtype=np.float32)
        xn = np.asarray(arrays["xn"], dtype=np.float64)
        yn = np.asarray(arrays["yn"], dtype=np.float64)
        cmap = np.asarray(arrays["cmap"], dtype=np.float64)
        ang = np.asarray(arrays["ang"], dtype=np.float32)

        expected = expected_probabilities()
        n_prob = int(expected.size)
        _require(prob.shape == expected.shape and bool(np.array_equal(prob, expected)),
                 "probabilities differ from the fixed 1,011-point grid of this model")
        _require(t3.shape == (n_cells + 2, n_prob), f"t3 has shape {t3.shape}, expected {(n_cells + 2, n_prob)}")
        _require(tt.shape == (n_cells + 2, n_prob), f"tt has shape {tt.shape}, expected {(n_cells + 2, n_prob)}")
        _require(xn.shape == (n_eta_bins, n_pt_bins), f"xn has shape {xn.shape}")
        _require(yn.shape == (n_eta_bins, n_pt_bins), f"yn has shape {yn.shape}")
        _require(cmap.ndim == 2, f"cmap must be 2-D, got shape {cmap.shape}")
        _require(ang.ndim == 3 and ang.shape[0] == n_cells + 2 and ang.shape[1] == 2,
                 f"ang has shape {ang.shape}, expected {(n_cells + 2, 2, 'n')}")
        n_ang = int(ang.shape[2])
        _require(n_ang >= 2, "ang needs at least two probabilities")
        for name, value in (("t3", t3), ("tt", tt), ("xn", xn), ("yn", yn), ("cmap", cmap), ("ang", ang)):
            _require(bool(np.all(np.isfinite(value))), f"{name} contains non-finite entries")
        _require(bool(np.all(np.diff(t3.astype(np.float64), axis=-1) >= 0.0)), "t3 is not monotone")
        _require(bool(np.all(np.diff(tt.astype(np.float64), axis=-1) >= 0.0)), "tt is not monotone")
        _require(bool(np.all(np.diff(ang.astype(np.float64), axis=-1) >= 0.0)), "ang is not monotone")
        _require(bool(np.all(np.diff(xn, axis=-1) > 0.0)), "xn is not strictly increasing along pt")

        schema = schema or load_schema()
        self.n_eta_bins = n_eta_bins
        self.n_pt_bins = n_pt_bins
        self.n_cells = n_cells
        self.n_prob = n_prob
        self.i_med = N_EXTRA + N_UNIFORM // 2
        self.n_ang = n_ang
        self.map_rows = int(cmap.shape[0])
        self.map_cols = int(cmap.shape[1])
        self.schema_version = str(meta.get("schema_version", schema.version))
        self.params_version = str(meta.get("params_version", "v1"))
        self.dataset = str(meta.get("dataset", ""))
        self.cut = dict(meta.get("cut") or {})
        self.table_summary = dict(meta.get("table") or {})
        self.sources = dict(meta.get("sources") or {})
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

        f64 = torch.float64
        self.register_buffer("probabilities", torch.as_tensor(prob, dtype=f64))
        self.register_buffer("p_low", torch.as_tensor(prob[1:1 + N_EXTRA], dtype=f64))
        self.register_buffer("p_high", torch.as_tensor(prob[n_prob - 1 - N_EXTRA:n_prob - 1], dtype=f64))
        self.register_buffer("t3", torch.as_tensor(t3, dtype=torch.float32))
        self.register_buffer("tt", torch.as_tensor(tt, dtype=torch.float32))
        self.register_buffer("xn", torch.as_tensor(xn, dtype=f64))
        self.register_buffer("yn", torch.as_tensor(yn, dtype=f64))
        self.register_buffer("cmap", torch.as_tensor(cmap, dtype=f64))
        self.register_buffer("ang", torch.as_tensor(ang, dtype=torch.float32))
        self.register_buffer("eta_edges64", torch.as_tensor(eta_edges, dtype=f64))
        self.register_buffer("pt_edges64", torch.as_tensor(pt_edges, dtype=f64))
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

    @staticmethod
    def uniform(z: torch.Tensor) -> torch.Tensor:
        """u = Phi(z) in float32, clamped to [0, 1]; the only float32 step of the r_k path."""
        u = 0.5 * (1.0 + torch.erf(z.to(torch.float32) * INV_SQRT2))
        return u.clamp(min=0.0, max=1.0)

    def _cell(self, pt: torch.Tensor, eta_abs: torch.Tensor, q: torch.Tensor,
              eta_edges: torch.Tensor, pt_edges: torch.Tensor) -> torch.Tensor:
        eta_bin = self._bucket_index(eta_abs, eta_edges)
        pt_bin = self._bucket_index(pt, pt_edges)
        q_bit = (q.to(torch.int64) != 1).to(torch.int64)
        base = eta_bin * self.n_pt_bins + pt_bin
        outside = (eta_abs >= eta_edges[-1]) | (pt < pt_edges[0]) | (pt >= pt_edges[-1])
        return torch.where(outside, self.n_cells + q_bit, base * 2 + q_bit)

    def cell_index(self, pt: torch.Tensor, eta: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Fine-grid cell of the r_k path: float64 comparisons on the float32 inputs."""
        ptd = pt.to(torch.float32).to(torch.float64)
        etad = eta.to(torch.float32).to(torch.float64)
        return self._cell(ptd, etad.abs(), q, self.eta_edges64, self.pt_edges64)

    def cell_index_angles(self, pt: torch.Tensor, eta: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Fine-grid cell of the d_eta / d_phi path: float32, identical to B0eEmpirical.cell_index."""
        pt = pt.to(torch.float32)
        eta = eta.to(torch.float32)
        return self._cell(pt, eta.abs(), q, self.eta_edges, self.pt_edges)

    def table_index(self, u: torch.Tensor) -> torch.Tensor:
        """Index i with probabilities[i] <= u < probabilities[i + 1], clipped to [0, n_prob - 2].

        u is float64.  Equal to clip(searchsorted(probabilities, u, side='right') - 1, 0, n_prob - 2).
        """
        n_low = (u.unsqueeze(-1) >= self.p_low).sum(dim=-1)
        n_high = (u.unsqueeze(-1) >= self.p_high).sum(dim=-1)
        k = torch.floor(u * float(N_UNIFORM)).to(torch.int64).clamp(min=1, max=N_UNIFORM - 1)
        index = torch.where(u < U_LO, n_low, N_EXTRA + k + n_high)
        return index.clamp(min=0, max=self.n_prob - 2)

    def _lut(self, table: torch.Tensor, row: torch.Tensor, index: torch.Tensor,
             u: torch.Tensor) -> torch.Tensor:
        """Linear interpolation of table[row] (float32 storage) at u, in float64."""
        flat = table.reshape(-1)
        base = row * self.n_prob + index
        a = flat[base].to(torch.float64)
        b = flat[base + 1].to(torch.float64)
        p0 = self.probabilities[index]
        p1 = self.probabilities[index + 1]
        return a + (u - p0) / (p1 - p0) * (b - a)

    def ln_sigma(self, x: torch.Tensor, eta_bin: torch.Tensor) -> torch.Tensor:
        """ln sigma_hat at x = ln pt (float64) for the given |eta| bin: polyline through the nodes."""
        xn = self.xn[eta_bin]
        yn = self.yn[eta_bin]
        count = (x.unsqueeze(-1) >= xn).sum(dim=-1)
        j = (count - 1).clamp(min=0, max=self.n_pt_bins - 2).unsqueeze(-1)
        x0 = torch.gather(xn, 1, j).squeeze(-1)
        x1 = torch.gather(xn, 1, j + 1).squeeze(-1)
        y0 = torch.gather(yn, 1, j).squeeze(-1)
        y1 = torch.gather(yn, 1, j + 1).squeeze(-1)
        return y0 + (x - x0) * (y1 - y0) / (x1 - x0)

    def map_term(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor,
                 phi: torch.Tensor) -> torch.Tensor:
        """q * (pt / 45) * cmap[row, col] for |eta| < 2.4, else 0; float64 inputs."""
        row = ((eta + MAP_ETA_MAX) * (self.map_rows / MAP_ETA_SPAN)).to(torch.int64)
        col = ((phi + float(np.pi)) * (self.map_cols / (2.0 * float(np.pi)))).to(torch.int64)
        row = row.clamp(min=0, max=self.map_rows - 1)
        col = col.clamp(min=0, max=self.map_cols - 1)
        value = self.cmap.reshape(-1)[row * self.map_cols + col]
        add = q.to(torch.float64) * (pt / MAP_PT_REF) * value
        return torch.where(eta.abs() < MAP_ETA_MAX, add, torch.zeros_like(add))

    def flags_from(self, pt: torch.Tensor, eta: torch.Tensor, r_k: torch.Tensor) -> torch.Tensor:
        """Applicability bits, identical to B0Gauss.flags_from."""
        flags = torch.zeros_like(pt, dtype=torch.int32)
        flags = flags + (pt < self.pt_min).to(torch.int32)
        flags = flags + (pt > self.pt_max).to(torch.int32) * 2
        flags = flags + (eta.abs() >= self.eta_abs_max).to(torch.int32) * 4
        flags = flags + (r_k <= -1.0).to(torch.int32) * 8
        return flags.to(torch.uint8)

    # ------------------------------------------------------------------ sampler
    def rk_from_u(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor,
                  phi: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """r_k (float64, map included) for a given u in [0, 1]; inputs are cast through float32."""
        ptd = pt.to(torch.float32).to(torch.float64)
        etad = eta.to(torch.float32).to(torch.float64)
        phid = phi.to(torch.float32).to(torch.float64)
        ud = u.to(torch.float64)

        cell = self._cell(ptd, etad.abs(), q, self.eta_edges64, self.pt_edges64)
        inside = cell < self.n_cells
        cell_in = torch.where(inside, cell, torch.zeros_like(cell))
        index = self.table_index(ud)

        plain = self._lut(self.t3, cell, index, ud)
        shape = self._lut(self.tt, cell_in, index, ud)
        eta_bin = torch.div(cell_in, 2 * self.n_pt_bins, rounding_mode="floor")
        x = torch.log(ptd.clamp(min=1e-6))
        sigma = torch.exp(self.ln_sigma(x, eta_bin))
        median = self.t3.reshape(-1)[cell * self.n_prob + self.i_med].to(torch.float64)
        scaled = inside & (ud >= U_LO) & (ud <= U_HI)
        r_k = torch.where(scaled, median + sigma * shape, plain)
        return r_k + self.map_term(q, ptd, etad, phid)

    def sample_rk(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor,
                  phi: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """r_k (float64, map included) drawn with u = Phi(z[:, 0])."""
        return self.rk_from_u(q, pt, eta, phi, self.uniform(z)[:, 0])

    def sample_angles(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor,
                      z: torch.Tensor) -> torch.Tensor:
        """(d_eta, d_phi) [n, 2] in float32; the B0eEmpirical sampler on components 1 and 2."""
        index = self.cell_index_angles(pt, eta, q)
        u = self.uniform(z)[:, 1:3]
        x = u * float(self.n_ang - 1)
        i0 = torch.floor(x).to(torch.int64).clamp(min=0, max=self.n_ang - 2)
        frac = x - i0.to(torch.float32)
        offsets = torch.arange(2, dtype=torch.int64, device=index.device) * self.n_ang
        base = index.unsqueeze(1) * (2 * self.n_ang) + offsets.unsqueeze(0)
        flat = self.ang.reshape(-1)
        q0 = flat[base + i0]
        q1 = flat[base + i0 + 1]
        return (q0 + (q1 - q0) * frac).to(torch.float32)

    def sample_residuals(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor,
                         phi: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Residuals [n, 3] in float32 (r_k with the map, d_eta, d_phi) and the r_k cell index."""
        r_k = self.sample_rk(q, pt, eta, phi, z).to(torch.float32)
        angles = self.sample_angles(q, pt, eta, z)
        return torch.cat([r_k.unsqueeze(1), angles], dim=1), self.cell_index(pt, eta, q)

    # ------------------------------------------------------------------ modules
    def forward(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor,
                phi: torch.Tensor, z: torch.Tensor) -> dict[str, torch.Tensor]:
        pt = pt.to(torch.float32)
        eta = eta.to(torch.float32)
        phi = phi.to(torch.float32)
        r_k = self.sample_rk(q, pt, eta, phi, z)
        angles = self.sample_angles(q, pt, eta, z)

        invalid = r_k <= -1.0
        ptd = pt.to(torch.float64)
        pt_reco = torch.where(invalid, torch.zeros_like(ptd), ptd / (1.0 + r_k))
        eta_reco = eta + angles[:, 0]
        phi_reco = self._fold_phi(phi + angles[:, 1])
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
    def from_artifacts(cls, table_path: Path | str | None = None,
                       metadata_path: Path | str | None = None, *, schema: Any = None) -> "B0sContWidth":
        """Build a model from the checked-in arrays + metadata (or explicit paths)."""
        return cls(load_arrays(table_path), load_metadata(metadata_path), schema=schema)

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
            "cut": json.dumps(cut, sort_keys=True),
            "cut_name": str(cut.get("name", "")),
            "cut_split": str(cut.get("split", "")),
            "cut_n_used": str(cut.get("n_used", "")),
            "grid": json.dumps(grid, sort_keys=True),
            "grid_eta_edges": json.dumps(grid["eta_edges"]),
            "grid_pt_edges": json.dumps(grid["pt_edges"]),
            "n_cells": str(self.n_cells),
            "outside_bucket": f"{self.n_cells} + q_bit",
            "n_probabilities": str(self.n_prob),
            "n_angle_quantiles": str(self.n_ang),
            "width_model": "ln sigma_hat piecewise linear in ln pt, 12 nodes per |eta| bin",
            "scaled_range": f"{U_LO} <= u <= {U_HI}, inside the grid",
            "phi_map": f"q * (pt / {MAP_PT_REF}) * cmap[{self.map_rows} x {self.map_cols}], |eta| < {MAP_ETA_MAX}",
            "arrays_sha256": str(table.get("sha256", "")),
            "arrays_file": str(table.get("file", "")),
            "sources": json.dumps(self.sources, sort_keys=True),
            "params_created_at_utc": str(self.params_provenance.get("created_at_utc", "")),
            "params_git_commit": str(self.params_provenance.get("git_commit", "")),
        }


def from_artifacts(table_path: Path | str | None = None,
                   metadata_path: Path | str | None = None, *, schema: Any = None) -> B0sContWidth:
    """Module-level convenience wrapper around B0sContWidth.from_artifacts."""
    return B0sContWidth.from_artifacts(table_path, metadata_path, schema=schema)
