"""B5 baseline: Fast Perfekt-style refinement of B0e samples (io_v1).

B5 samples the three residual components from the B0e empirical quantile tables
and then adds a learned three-component correction:

    r   = B0e sample                       (r_k, d_eta, d_phi)
    c   = (q, 1/pt, eta, sin(phi), cos(phi))   (standardised on the train split)
    dr  = g(r, c)                          MLP: 8 -> 128 -> 128 -> 128 -> 3, SiLU
    r'  = r + dr

The response then follows the usual io_v1 conventions

    pt_reco  = pt / (1 + r_k')       (0 and flags bit 3 when r_k' <= -1)
    eta_reco = eta + d_eta
    phi_reco = wrap_to_pi(phi + d_phi)
    q_reco   = q

Training (code/t7a_b5_train.py) minimises a multi-bandwidth Gaussian-kernel
MMD^2 between the 3-D model residuals and the truth residuals of the same
D4 x charge cell, plus 1e-3 * ||dr||^2.  Only the MLP is trained; the B0e
quantile tables stay frozen.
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
from .b0e_empirical import (
    B0eEmpirical,
    default_metadata_path as default_b0e_metadata_path,
    default_table_path as default_b0e_table_path,
    load_metadata as load_b0e_metadata,
    load_table as load_b0e_table,
)

__all__ = [
    "B5Refine",
    "CONDITION_COMPONENTS",
    "DEFAULT_WEIGHTS_FILENAME",
    "MLP_CONFIG",
    "default_weights_path",
    "from_artifacts",
    "make_mlp",
    "median_pairwise_distance",
]

DEFAULT_WEIGHTS_FILENAME = "b5_refine_v1.pt"
CONDITION_COMPONENTS = ("q", "inv_pt", "eta", "sin_phi", "cos_phi")
MLP_CONFIG = {
    "input_dim": 8,
    "hidden_dim": 128,
    "n_hidden": 3,
    "activation": "SiLU",
    "output_dim": 3,
}


def default_weights_path(root: Path | None = None) -> Path:
    """Path of the checked-in B5 weights (inside artifacts/)."""
    return (Path(root) / "artifacts" if root else paths.artifacts_root()) / DEFAULT_WEIGHTS_FILENAME


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def make_mlp(
    *,
    input_dim: int = MLP_CONFIG["input_dim"],
    hidden_dim: int = MLP_CONFIG["hidden_dim"],
    n_hidden: int = MLP_CONFIG["n_hidden"],
    activation: str = MLP_CONFIG["activation"],
    output_dim: int = MLP_CONFIG["output_dim"],
) -> nn.Module:
    """Deterministic MLP g: n_hidden layers of width hidden_dim with SiLU."""
    if str(activation).lower() != "silu":
        raise ValueError(f"unsupported activation: {activation!r}")
    layers: list[nn.Module] = []
    width = input_dim
    for _ in range(int(n_hidden)):
        layers.append(nn.Linear(width, hidden_dim))
        layers.append(nn.SiLU())
        width = hidden_dim
    layers.append(nn.Linear(width, output_dim))
    mlp = nn.Sequential(*layers)
    # Start exactly at the B0e model: the last layer emits zero.
    last = mlp[-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
    return mlp


def median_pairwise_distance(points: torch.Tensor) -> torch.Tensor:
    """Median pairwise Euclidean distance of a [n, d] batch (upper triangle)."""
    if points.shape[0] < 2:
        return torch.zeros((), dtype=points.dtype, device=points.device)
    flat = torch.pdist(points, p=2)
    return flat.median()


def _mmd2_gaussian(a: torch.Tensor, b: torch.Tensor, bandwidth: torch.Tensor) -> torch.Tensor:
    """Biased V-statistic MMD^2 with a Gaussian kernel exp(-d^2 / bw^2)."""
    bandwidth = bandwidth.clamp(min=torch.finfo(bandwidth.dtype).eps)
    scale = 1.0 / (bandwidth * bandwidth)

    def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        distance = torch.cdist(x, y)
        return torch.exp(-distance * distance * scale)

    return kernel(a, a).mean() + kernel(b, b).mean() - 2.0 * kernel(a, b).mean()


def mmd2_multibandwidth(
    truth: torch.Tensor,
    model: torch.Tensor,
    bandwidths: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of per-bandwidth MMD^2 plus the vector of individual values."""
    values = torch.stack([_mmd2_gaussian(truth, model, bw) for bw in bandwidths])
    return values.sum(), values


class B5Refine(nn.Module):
    """B0e sampler plus an MLP correction of the r_k residual."""

    model_id = "b5_refine"
    cell_index_definition = B0eEmpirical.cell_index_definition

    def __init__(
        self,
        base: B0eEmpirical,
        condition_mean: Sequence[float],
        condition_std: Sequence[float],
        *,
        mlp: nn.Module | None = None,
        b0e_table_sha256: str = "",
        schema: Any = None,
    ):
        super().__init__()
        if not isinstance(base, B0eEmpirical):
            raise TypeError(f"base must be a B0eEmpirical, got {type(base).__name__}")
        mean = torch.as_tensor(list(condition_mean), dtype=torch.float32)
        std = torch.as_tensor(list(condition_std), dtype=torch.float32)
        _require(mean.numel() == 5, f"condition_mean must have 5 entries, got {mean.numel()}")
        _require(std.numel() == 5, f"condition_std must have 5 entries, got {std.numel()}")
        _require(bool(torch.all(std > 0)), "condition_std entries must be positive")

        self.base = base
        self.mlp = mlp if mlp is not None else make_mlp()
        self.b0e_table_sha256 = str(b0e_table_sha256)
        self.mlp_config = dict(MLP_CONFIG)
        self.condition_definition = "c = (q, 1/pt, eta, sin(phi), cos(phi)) standardised on the train split (cut B)"
        self.register_buffer("condition_mean", mean)
        self.register_buffer("condition_std", std)
        if schema is not None:
            self.schema_version = schema.version
        else:
            self.schema_version = base.schema_version

    # ------------------------------------------------------------------ helpers
    def condition(
        self,
        q: torch.Tensor,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        """Standardised 5-D condition c = (q, 1/pt, eta, sin(phi), cos(phi))."""
        pt = pt.to(torch.float32)
        phi = phi.to(torch.float32)
        raw = torch.stack(
            [
                q.to(torch.float32),
                1.0 / pt,
                eta.to(torch.float32),
                torch.sin(phi),
                torch.cos(phi),
            ],
            dim=1,
        )
        return (raw - self.condition_mean) / self.condition_std

    def delta_r(
        self,
        residuals: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """The learned three-component correction dr = g(r, c), shape [n, 3]."""
        inputs = torch.cat([residuals, condition], dim=1)
        return self.mlp(inputs)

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
        residuals, _index = self.base.sample_residuals(q, pt, eta, phi, z)
        condition = self.condition(q, pt, eta, phi)
        delta = self.delta_r(residuals, condition)
        refined = residuals + delta
        r_k = refined[:, 0]
        d_eta = refined[:, 1]
        d_phi = refined[:, 2]

        invalid = r_k <= -1.0
        pt_reco = torch.where(invalid, torch.zeros_like(pt), pt / (1.0 + r_k))
        eta_reco = eta + d_eta
        phi_reco = self.base._fold_phi(phi + d_phi)
        q_reco = q.to(torch.int8)
        flags = self.base.flags_from(pt, eta, r_k)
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
        weights_path: Path | str | None = None,
        table_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
        *,
        schema: Any = None,
    ) -> "B5Refine":
        """Rebuild B5 from the weights checkpoint and the B0e artifacts."""
        weights_target = Path(weights_path) if weights_path is not None else default_weights_path()
        payload = torch.load(weights_target, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise TypeError(f"{weights_target}: expected a checkpoint mapping")
        base = B0eEmpirical.from_artifacts(table_path, metadata_path, schema=schema)
        mean = payload["condition_mean"]
        std = payload["condition_std"]
        mlp = make_mlp(**payload.get("mlp_config", MLP_CONFIG))
        model = cls(
            base,
            mean,
            std,
            mlp=mlp,
            b0e_table_sha256=str(payload.get("b0e_table_sha256", "")),
            schema=schema or load_schema(),
        )
        state = payload.get("mlp_state_dict") or payload.get("state_dict") or {}
        model.mlp.load_state_dict(state)
        model.params_version = str(payload.get("params_version", "v1"))
        model.train_info = dict(payload.get("train_info") or {})
        model.checkpoint_path = str(weights_target)
        return model

    def metadata(self) -> dict[str, str]:
        """B0e provenance plus the MLP / condition description."""
        payload = dict(self.base.metadata())
        payload.update(
            {
                "model_id": self.model_id,
                "params_version": str(getattr(self, "params_version", "v1")),
                "mlp_config": json.dumps(self.mlp_config, sort_keys=True),
                "mlp_parameter_count": str(sum(p.numel() for p in self.mlp.parameters())),
                "condition_definition": self.condition_definition,
                "condition_components": json.dumps(list(CONDITION_COMPONENTS)),
                "condition_mean": json.dumps([float(v) for v in self.condition_mean.tolist()]),
                "condition_std": json.dumps([float(v) for v in self.condition_std.tolist()]),
                "b0e_table_sha256": self.b0e_table_sha256,
                "dr_definition": "r_out = r_b0e + g(r_b0e, c) (three components)",
                "output_dim": str(self.mlp_config["output_dim"]),
            }
        )
        return payload


def from_artifacts(
    weights_path: Path | str | None = None,
    table_path: Path | str | None = None,
    metadata_path: Path | str | None = None,
    *,
    schema: Any = None,
) -> B5Refine:
    """Module-level convenience wrapper around B5Refine.from_artifacts."""
    return B5Refine.from_artifacts(weights_path, table_path, metadata_path, schema=schema)
