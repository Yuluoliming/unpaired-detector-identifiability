"""B0phi baseline: B0 with a first-harmonic azimuth modulation of the r_k median.

B0phi keeps everything from B0 (fine grid, three independent components,
per-cell median and sigma68, frozen merge rule, io_v1 conventions) but replaces
the constant r_k median by

    med + a * cos(phi) + b * sin(phi)

where phi is the generated azimuth supplied as input and (a, b) were fitted per
cell (per merged group and for the outside bucket) from the train split of
sim12353_muons_v1 under cut B.  See code/t7a_b0phi_params.py and
docs/PREREG_G2.md section 3.1 for the fit definition; sigma68, d_eta and d_phi
parameters are identical to B0.

Sampling stays

    r_k   = med + a*cos(phi) + b*sin(phi) + sigma_rk   * z[:, 0]
    d_eta = med_d_eta + sigma_d_eta * z[:, 1]
    d_phi = med_d_phi + sigma_d_phi * z[:, 2]

with pt_reco = pt / (1 + r_k) (0 and flags bit 3 when r_k <= -1),
eta_reco = eta + d_eta, phi_reco = wrap_to_pi(phi + d_phi), q_reco = q.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .. import paths
from .b0_gauss import B0Gauss, COMPONENTS, OUTPUT_NAMES, _grid_arrays, _require

__all__ = [
    "B0phiGauss",
    "DEFAULT_PARAMS_FILENAME",
    "default_params_path",
    "from_params",
    "from_params_json",
    "load_params",
]

DEFAULT_PARAMS_FILENAME = "b0phi_params_v1.json"


def default_params_path(root: Path | None = None) -> Path:
    """Path of the checked-in B0phi parameter table (inside artifacts/)."""
    return (Path(root) / "artifacts" if root else paths.artifacts_root()) / DEFAULT_PARAMS_FILENAME


def load_params(path: Path | str | None = None) -> dict[str, Any]:
    """Load the B0phi parameter JSON from disk."""
    target = Path(path) if path is not None else default_params_path()
    with target.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"{target}: expected a JSON object, got {type(payload).__name__}")
    return payload


def _phi_tables(params: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Scatter the per-cell first-harmonic coefficients into dense (n_cells + 2,) arrays."""
    try:
        grid = params["grid"]
    except KeyError as exc:
        raise KeyError("parameter table is missing 'grid'") from None
    n_cells = int(grid["n_cells"])
    n_eta_bins = int(grid["n_eta_bins"])
    n_pt_bins = int(grid["n_pt_bins"])
    a = np.full(n_cells + 2, np.nan, dtype=np.float64)
    b = np.full(n_cells + 2, np.nan, dtype=np.float64)
    seen: set[int] = set()
    for record in params["cells"]:
        index = int(record["cell"])
        _require(0 <= index < n_cells, f"cell index {index} outside [0, {n_cells})")
        _require(index not in seen, f"duplicate cell index {index}")
        seen.add(index)
        eta_bin = int(record["eta_bin"])
        pt_bin = int(record["pt_bin"])
        q = int(record["q"])
        expected = (eta_bin * n_pt_bins + pt_bin) * 2 + (0 if q == 1 else 1)
        _require(index == expected, f"cell {index}: index disagrees with the frozen formula ({expected})")
        r_k = record["params"]["r_k"]
        for name, target in (("a", a), ("b", b)):
            if name not in r_k:
                raise KeyError(f"cell {index}: r_k parameter is missing {name!r}")
            target[index] = float(r_k[name])
    missing = sorted(set(range(n_cells)) - seen)
    _require(not missing, f"parameter table misses {len(missing)} cells (first: {missing[:5]})")

    outside_q: set[int] = set()
    _require(len(params["outside"]) == 2, "expected 2 outside buckets")
    for record in params["outside"]:
        q = int(record["q"])
        _require(q in (1, -1), f"outside bucket q must be +1 or -1, got {q}")
        _require(q not in outside_q, f"duplicate outside bucket for q = {q}")
        outside_q.add(q)
        index = n_cells + (0 if q == 1 else 1)
        r_k = record["params"]["r_k"]
        for name, target in (("a", a), ("b", b)):
            target[index] = float(r_k[name])

    for name, table in (("a", a), ("b", b)):
        _require(bool(np.all(np.isfinite(table))), f"{name}: non-finite values in the table")
    return a, b


class B0phiGauss(B0Gauss):
    """B0 with r_k median modulated by a first harmonic in the input azimuth."""

    model_id = "b0phi_gauss"
    cell_index_definition = B0Gauss.cell_index_definition

    def __init__(self, params: Mapping[str, Any], *, schema: Any = None):
        super().__init__(params, schema=schema)
        a_rk, b_rk = _phi_tables(params)
        self.register_buffer("a_rk", torch.as_tensor(a_rk, dtype=torch.float32))
        self.register_buffer("b_rk", torch.as_tensor(b_rk, dtype=torch.float32))
        self.phi_fit = dict(params.get("phi_fit") or {})
        self.phi_bins = dict(params.get("phi_bins") or {})
        self.base_table = dict(params.get("base_table") or {})
        n_phi_bins = self.phi_bins.get("n_bins")
        if n_phi_bins is not None:
            _require(int(n_phi_bins) == 12, f"expected 12 phi bins, found {n_phi_bins}")

    def r_k_median(self, index: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """The phi-dependent r_k median at the given cell indices."""
        phi = self._fold_phi(phi.to(torch.float32))
        return (
            self.med_rk[index]
            + self.a_rk[index] * torch.cos(phi)
            + self.b_rk[index] * torch.sin(phi)
        )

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
        r_k = self.r_k_median(index, phi) + self.sigma_rk[index] * z0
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

    @classmethod
    def from_params(cls, params: Mapping[str, Any], *, schema: Any = None) -> "B0phiGauss":
        """Build a model from an already-loaded parameter mapping."""
        return cls(params, schema=schema)

    @classmethod
    def from_params_json(cls, path: Path | str | None = None, *, schema: Any = None) -> "B0phiGauss":
        """Build a model from artifacts/b0phi_params_v1.json (or an explicit path)."""
        return cls(load_params(path), schema=schema)

    def metadata(self) -> dict[str, str]:
        """B0 provenance plus the phi-fit description."""
        payload = dict(super().metadata())
        payload.update(
            {
                "model_id": self.model_id,
                "params_version": self.params_version,
                "phi_fit": json.dumps(self.phi_fit, sort_keys=True),
                "phi_bins": json.dumps(self.phi_bins, sort_keys=True),
                "base_table_sha256": str(self.base_table.get("sha256", "")),
                "base_table": str(self.base_table.get("path", "")),
            }
        )
        return payload


def from_params(params: Mapping[str, Any], *, schema: Any = None) -> B0phiGauss:
    """Module-level convenience wrapper around B0phiGauss.from_params."""
    return B0phiGauss(params, schema=schema)


def from_params_json(path: Path | str | None = None, *, schema: Any = None) -> B0phiGauss:
    """Load artifacts/b0phi_params_v1.json and build a B0phiGauss model."""
    return B0phiGauss.from_params_json(path, schema=schema)
