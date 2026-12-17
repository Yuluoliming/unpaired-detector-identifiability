"""Correction layer T(theta) on the curvature residual of B0sContWidth (first version).

For one muon the kernel gives the curvature residual r = pt_gen / pt_reco - 1 as

    r = b(u) + q * (pt / 45) * C(eta, phi)

with b the table part (u the uniform number of the draw) and C the simulation map.
The layer returns

    r' = b(1/2) + (1 + kappa_g) * [b(u) - b(1/2)]
         + q * (pt / 45) * [C(eta, phi) + dM_g(phi)] + A_g
    dM_g(phi) = c_g * cos(phi) + s_g * sin(phi) + d_g

g is the |eta| group of the muon: eta_edges[g] <= |eta| < eta_edges[g + 1].  A muon with
|eta| >= eta_edges[-1] is not corrected (r' = r).

    A_g      shift of the residual, the same for both charges (momentum scale)
    kappa_g  linear stretch of the response about its own median (resolution);
             it acts on the whole distribution, the two ends u < 0.001 and u > 0.999 included
    c_g, s_g first azimuthal harmonic of a correction to the map (charge-antisymmetric,
             proportional to pt)
    d_g      azimuth-independent correction to the map.  In the mass of an opposite-sign
             pair it cancels to first order; it is kept as a direction the data do not fix.

d_eta and d_phi are not corrected.

Evaluation.  With r_c the kernel residual of the same muon at u = 1/2 (its conditional
median, map included), the layer is computed as

    r' = r + kappa_g * (r - r_c) + q * (pt / 45) * dM_g(phi) + A_g

which is the expression above, since b(u) - b(1/2) = r - r_c.  With every parameter equal
to zero this returns r unchanged, so the outputs equal those of the kernel exactly.  The
same expression applies to a residual that does not come from the kernel (for instance the
full-simulation residual of a matched muon), with r_c still taken from the kernel:
corrected_residual below.

Precision follows B0sContWidth: pt, eta, phi are cast through float32, the r path is
float64.  Outputs follow the io_v1 conventions of the kernel:

    pt_reco  = pt / (1 + r')         (0 and flags bit 3 when r' <= -1)
    eta_reco, phi_reco, q_reco       as the kernel

There is no ONNX export of the corrected model in this version.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .b0s_contwidth import MAP_PT_REF, B0sContWidth

__all__ = [
    "B0sCorrection",
    "DEFAULT_ETA_EDGES",
    "PARAMETER_NAMES",
    "Theta",
    "corrected_residual",
    "eta_group",
]

DEFAULT_ETA_EDGES: tuple[float, ...] = (0.0, 1.2, 2.4)
PARAMETER_NAMES: tuple[str, ...] = ("a", "kappa", "c", "s", "d")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class Theta:
    """Parameters of the correction layer: one value per |eta| group for each of a, kappa, c, s, d."""

    __slots__ = ("eta_edges", "a", "kappa", "c", "s", "d")

    def __init__(self, eta_edges: Sequence[float] = DEFAULT_ETA_EDGES, *, a: Any = 0.0,
                 kappa: Any = 0.0, c: Any = 0.0, s: Any = 0.0, d: Any = 0.0):
        edges = np.asarray(eta_edges, dtype=np.float64)
        _require(edges.ndim == 1 and edges.size >= 2, "eta_edges needs at least two entries")
        _require(bool(np.all(np.isfinite(edges))), "eta_edges contains non-finite entries")
        _require(float(edges[0]) == 0.0, "eta_edges must start at 0")
        _require(bool(np.all(np.diff(edges) > 0.0)), "eta_edges must be strictly increasing")
        n_groups = int(edges.size) - 1
        self.eta_edges = edges
        for name, value in (("a", a), ("kappa", kappa), ("c", c), ("s", s), ("d", d)):
            arr = np.asarray(value, dtype=np.float64)
            _require(arr.ndim <= 1, f"{name} must be a scalar or a 1-D sequence")
            if arr.ndim == 0:
                arr = np.full(n_groups, float(arr), dtype=np.float64)
            _require(arr.shape == (n_groups,), f"{name} has {arr.size} entries, expected {n_groups}")
            _require(bool(np.all(np.isfinite(arr))), f"{name} contains non-finite entries")
            object.__setattr__(self, name, arr.copy())
        _require(bool(np.all(self.kappa > -1.0)), "kappa must be greater than -1")

    @property
    def n_groups(self) -> int:
        return int(self.eta_edges.size) - 1

    def is_zero(self) -> bool:
        """True when every parameter is exactly zero."""
        return all(not np.any(getattr(self, name)) for name in PARAMETER_NAMES)

    def to_dict(self) -> dict[str, list[float]]:
        out = {"eta_edges": [float(v) for v in self.eta_edges]}
        for name in PARAMETER_NAMES:
            out[name] = [float(v) for v in getattr(self, name)]
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Theta":
        missing = [k for k in ("eta_edges",) + PARAMETER_NAMES if k not in payload]
        _require(not missing, f"missing keys {missing}")
        return cls(payload["eta_edges"], **{name: payload[name] for name in PARAMETER_NAMES})

    def __repr__(self) -> str:
        return "Theta(" + json.dumps(self.to_dict()) + ")"


def eta_group(abs_eta: Any, eta_edges: Sequence[float]) -> np.ndarray:
    """|eta| group index: g with eta_edges[g] <= |eta| < eta_edges[g + 1]; -1 beyond the last edge."""
    x = np.asarray(abs_eta, dtype=np.float64)
    edges = np.asarray(eta_edges, dtype=np.float64)
    group = np.searchsorted(edges[1:], x, side="right").astype(np.int64)
    return np.where(x >= edges[-1], -1, group)


def corrected_residual(r: Any, center: Any, q: Any, pt: Any, eta: Any, phi: Any,
                       theta: Theta) -> np.ndarray:
    """r' in float64 (numpy) for residuals r with centres center; the definition of the layer.

    pt, eta, phi are cast through float32 as in the kernel.  center is the kernel residual of
    the same muon at u = 1/2.
    """
    r = np.asarray(r, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    qd = np.asarray(q).astype(np.float64)
    ptd = np.asarray(pt).astype(np.float32).astype(np.float64)
    etad = np.asarray(eta).astype(np.float32).astype(np.float64)
    phid = np.asarray(phi).astype(np.float32).astype(np.float64)
    group = eta_group(np.abs(etad), theta.eta_edges)
    inside = group >= 0
    g = np.where(inside, group, 0)

    def pick(values: np.ndarray) -> np.ndarray:
        return np.where(inside, values[g], 0.0)

    d_map = pick(theta.c) * np.cos(phid) + pick(theta.s) * np.sin(phid) + pick(theta.d)
    out = r + pick(theta.kappa) * (r - center)
    out = out + qd * (ptd / MAP_PT_REF) * d_map
    return out + pick(theta.a)


class B0sCorrection(nn.Module):
    """B0sContWidth followed by the correction layer T(theta)."""

    model_id = "b0s_correction"
    layer_version = "v1"

    def __init__(self, kernel: B0sContWidth, theta: Theta | None = None):
        super().__init__()
        if not isinstance(kernel, B0sContWidth):
            raise TypeError(f"kernel must be a B0sContWidth, got {type(kernel).__name__}")
        self.kernel = kernel
        self.n_groups = 0
        self._theta = Theta()
        f64 = torch.float64
        self.register_buffer("eta_edges", torch.zeros(2, dtype=f64))
        for name in PARAMETER_NAMES:
            self.register_buffer("p_" + name, torch.zeros(2, dtype=f64))
        self.set_theta(theta if theta is not None else Theta())

    # ------------------------------------------------------------------ parameters
    def set_theta(self, theta: Theta) -> None:
        """Replace the parameters.  Each stored vector has one trailing zero: the 'no group' slot."""
        if not isinstance(theta, Theta):
            raise TypeError(f"theta must be a Theta, got {type(theta).__name__}")
        f64 = torch.float64
        self._theta = Theta.from_dict(theta.to_dict())
        self.n_groups = self._theta.n_groups
        self.eta_edges = torch.as_tensor(self._theta.eta_edges, dtype=f64)
        for name in PARAMETER_NAMES:
            padded = np.concatenate([getattr(self._theta, name), [0.0]])
            setattr(self, "p_" + name, torch.as_tensor(padded, dtype=f64))

    @property
    def theta(self) -> Theta:
        return Theta.from_dict(self._theta.to_dict())

    def group_index(self, eta: torch.Tensor) -> torch.Tensor:
        """|eta| group of float64 eta; n_groups (the trailing zero slot) beyond the last edge."""
        abs_eta = eta.abs()
        count = (abs_eta.unsqueeze(-1) >= self.eta_edges[1:]).sum(dim=-1)
        return count.clamp(min=0, max=self.n_groups)

    # ------------------------------------------------------------------ residual
    def parts(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor, phi: torch.Tensor,
              u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(r, r_c): the kernel residual at u and at u = 1/2, float64, map included."""
        r = self.kernel.rk_from_u(q, pt, eta, phi, u)
        half = torch.full_like(r, 0.5)
        center = self.kernel.rk_from_u(q, pt, eta, phi, half)
        return r, center

    def correct(self, r: torch.Tensor, center: torch.Tensor, q: torch.Tensor, pt: torch.Tensor,
                eta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """r' (float64) from r and r_c; the torch twin of corrected_residual."""
        r = r.to(torch.float64)
        center = center.to(torch.float64)
        ptd = pt.to(torch.float32).to(torch.float64)
        etad = eta.to(torch.float32).to(torch.float64)
        phid = phi.to(torch.float32).to(torch.float64)
        g = self.group_index(etad)
        d_map = self.p_c[g] * torch.cos(phid) + self.p_s[g] * torch.sin(phid) + self.p_d[g]
        out = r + self.p_kappa[g] * (r - center)
        out = out + q.to(torch.float64) * (ptd / MAP_PT_REF) * d_map
        return out + self.p_a[g]

    def rk_from_u(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor, phi: torch.Tensor,
                  u: torch.Tensor) -> torch.Tensor:
        """r' (float64) for a given u in [0, 1]."""
        r, center = self.parts(q, pt, eta, phi, u)
        return self.correct(r, center, q, pt, eta, phi)

    def sample_rk(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor, phi: torch.Tensor,
                  z: torch.Tensor) -> torch.Tensor:
        """r' (float64) drawn with u = Phi(z[:, 0]), the kernel's own uniform."""
        return self.rk_from_u(q, pt, eta, phi, self.kernel.uniform(z)[:, 0])

    # ------------------------------------------------------------------ modules
    def forward(self, q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor,
                phi: torch.Tensor, z: torch.Tensor) -> dict[str, torch.Tensor]:
        pt = pt.to(torch.float32)
        eta = eta.to(torch.float32)
        phi = phi.to(torch.float32)
        r_k = self.sample_rk(q, pt, eta, phi, z)
        angles = self.kernel.sample_angles(q, pt, eta, z)

        invalid = r_k <= -1.0
        ptd = pt.to(torch.float64)
        pt_reco = torch.where(invalid, torch.zeros_like(ptd), ptd / (1.0 + r_k))
        eta_reco = eta + angles[:, 0]
        phi_reco = self.kernel._fold_phi(phi + angles[:, 1])
        return {
            "pt_reco": pt_reco.to(torch.float32),
            "eta_reco": eta_reco.to(torch.float32),
            "phi_reco": phi_reco.to(torch.float32),
            "q_reco": q.to(torch.int8),
            "flags": self.kernel.flags_from(pt, eta, r_k),
        }

    def metadata(self) -> dict[str, str]:
        """Provenance strings: the kernel's own, plus the layer and its parameters."""
        out = dict(self.kernel.metadata())
        out["kernel_model_id"] = out.get("model_id", "")
        out["model_id"] = self.model_id
        out["layer_version"] = self.layer_version
        out["layer"] = ("r' = r + kappa_g (r - r_c) + q (pt / %s) (c_g cos phi + s_g sin phi + d_g) + A_g; "
                        "g = |eta| group; no correction beyond the last edge" % MAP_PT_REF)
        out["theta"] = json.dumps(self._theta.to_dict(), sort_keys=True)
        return out
