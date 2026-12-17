"""KSIM flow models (T7b S8): conditional cNF and CFM with the io_v1 signature.

Both families model the three residual components r = (r_k, d_eta, d_phi) of the
Bprime calibration, standardised per component by the train global sigma68
vector (PREREG_G2 v1.2 section 3.3).  The condition is
c = (q, 1/pT, eta, sin(phi), cos(phi)), standardised per component by the train
mean and standard deviation.  cNF variants N2/N4/N6/N8 apply an asinh
pre-transform to the first standardised component,
y_0 = asinh(r_k / s_rk), which equals asinh of the standardised component
because s_rk is the same global sigma68.  The other two components are only
scaled.

Sampling is deterministic given the io_v1 z input of shape (n, 3): it plays the
role of the base standard-normal draw (cNF) or the initial noise (CFM).  The
exported graphs use only operators the legacy ONNX exporter supports: the asinh
inverse is written as sinh(x) = 0.5 * (exp(x) - exp(-x)), phi folding is a
guarded remainder, and the CFM time vector is built by arithmetic rather than
torch.new_full (whose ConstantOfShape output onnxruntime 1.23.2 mis-sizes on
the CUDA provider; see T7a J1).  Everything is exported with dynamo=False.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn

__all__ = [
    "COND_DIM",
    "COND_NAMES",
    "CFM_CONFIGS",
    "CNF_CONFIGS",
    "CONFIGS",
    "COMPONENTS",
    "KSIM_SCHEMA",
    "PT_MAX_GEV",
    "PT_MIN_GEV",
    "ETA_ABS_MAX",
    "CFM_SHARED_TRAINING",
    "ResidualNormaliser",
    "KsimCNF",
    "KsimCFM",
    "assemble_outputs",
    "build_model",
    "condition_features",
    "load_checkpoint",
    "load_normalisation",
    "save_checkpoint",
]

KSIM_SCHEMA = "t7b_ksim_model/v1"

COMPONENTS = ("r_k", "d_eta", "d_phi")
COND_NAMES = ("q", "one_over_pt", "eta", "sin_phi", "cos_phi")
COND_DIM = 5
Z_DIM = 3

#: io_v1 applicability limits (mirrors schema/io_v1.yaml; guarded by a unit test).
PT_MIN_GEV = 3.5
PT_MAX_GEV = 200.0
ETA_ABS_MAX = 2.4

#: PREREG_G2 v1.2 section 3.3: transforms, MLP width, r_k pre-transform.
CNF_CONFIGS: dict[str, dict[str, Any]] = {
    "N1": {"family": "cnf", "transforms": 4, "width": 128, "asinh": False},
    "N2": {"family": "cnf", "transforms": 4, "width": 128, "asinh": True},
    "N3": {"family": "cnf", "transforms": 4, "width": 256, "asinh": False},
    "N4": {"family": "cnf", "transforms": 4, "width": 256, "asinh": True},
    "N5": {"family": "cnf", "transforms": 8, "width": 128, "asinh": False},
    "N6": {"family": "cnf", "transforms": 8, "width": 128, "asinh": True},
    "N7": {"family": "cnf", "transforms": 8, "width": 256, "asinh": False},
    "N8": {"family": "cnf", "transforms": 8, "width": 256, "asinh": True},
}

#: PREREG_G2 v1.2 section 3.3: velocity MLP hidden layers, width, sampler, steps.
CFM_CONFIGS: dict[str, dict[str, Any]] = {
    "F1": {"family": "cfm", "hidden": 4, "width": 256, "sampler": "euler", "steps": 32},
    "F2": {"family": "cfm", "hidden": 4, "width": 256, "sampler": "midpoint", "steps": 16},
    "F3": {"family": "cfm", "hidden": 4, "width": 512, "sampler": "euler", "steps": 32},
    "F4": {"family": "cfm", "hidden": 4, "width": 512, "sampler": "midpoint", "steps": 16},
}

CONFIGS: dict[str, dict[str, Any]] = {**CNF_CONFIGS, **CFM_CONFIGS}

#: F1/F2 and F3/F4 share one trained velocity field.
CFM_SHARED_TRAINING: tuple[tuple[str, str], ...] = (("F1", "F2"), ("F3", "F4"))


def _fold_phi(phi: torch.Tensor) -> torch.Tensor:
    """Fold an azimuth into (-pi, pi], identical to B0Gauss._fold_phi."""
    pi = torch.full((), float(math.pi), dtype=phi.dtype, device=phi.device)
    two_pi = torch.full((), 2.0 * float(math.pi), dtype=phi.dtype, device=phi.device)
    wrapped = torch.remainder(phi + pi, two_pi) - pi
    return torch.where(wrapped <= -pi, pi, wrapped)


def condition_features(
    q: torch.Tensor, pt: torch.Tensor, eta: torch.Tensor, phi: torch.Tensor
) -> torch.Tensor:
    """Raw condition vector c = (q, 1/pT, eta, sin(phi), cos(phi)), shape (n, 5)."""
    qf = q.to(torch.float32)
    ptf = pt.to(torch.float32)
    etaf = eta.to(torch.float32)
    phif = phi.to(torch.float32)
    valid_pt = ptf > 0.0
    safe_pt = torch.where(valid_pt, ptf, torch.ones_like(ptf))
    one_over_pt = torch.where(valid_pt, 1.0 / safe_pt, torch.zeros_like(ptf))
    return torch.stack(
        [qf, one_over_pt, etaf, torch.sin(phif), torch.cos(phif)], dim=-1
    )


def assemble_outputs(
    q: torch.Tensor,
    pt: torch.Tensor,
    eta: torch.Tensor,
    phi: torch.Tensor,
    r: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Map physical residuals r = (r_k, d_eta, d_phi) to the io_v1 outputs."""
    r_k, d_eta, d_phi = r[..., 0], r[..., 1], r[..., 2]
    invalid = r_k <= -1.0
    safe_denominator = torch.where(invalid, torch.ones_like(r_k), 1.0 + r_k)
    pt_reco = torch.where(invalid, torch.zeros_like(pt), pt / safe_denominator)
    eta_reco = eta + d_eta
    phi_reco = _fold_phi(phi + d_phi)
    q_reco = q.to(torch.int8)
    flags = torch.zeros_like(pt, dtype=torch.int32)
    flags = flags + (pt < PT_MIN_GEV).to(torch.int32)
    flags = flags + (pt > PT_MAX_GEV).to(torch.int32) * 2
    flags = flags + (eta.abs() >= ETA_ABS_MAX).to(torch.int32) * 4
    flags = flags + invalid.to(torch.int32) * 8
    return {
        "pt_reco": pt_reco,
        "eta_reco": eta_reco,
        "phi_reco": phi_reco,
        "q_reco": q_reco,
        "flags": flags.to(torch.uint8),
    }


class ResidualNormaliser(nn.Module):
    """Per-component standardisation of the condition and of the residuals."""

    def __init__(self, cond_mean, cond_std, sigma68) -> None:
        super().__init__()
        mean = torch.as_tensor(cond_mean, dtype=torch.float32).reshape(1, COND_DIM)
        std = torch.as_tensor(cond_std, dtype=torch.float32).reshape(1, COND_DIM)
        sigma = torch.as_tensor(sigma68, dtype=torch.float32).reshape(1, Z_DIM)
        if not bool(torch.all(std > 0)):
            raise ValueError("condition standard deviations must be positive")
        if not bool(torch.all(sigma > 0)):
            raise ValueError("sigma68 values must be positive")
        self.register_buffer("cond_mean", mean)
        self.register_buffer("cond_std", std)
        self.register_buffer("sigma68", sigma)

    def condition(self, q, pt, eta, phi) -> torch.Tensor:
        raw = condition_features(q, pt, eta, phi)
        return (raw - self.cond_mean) / self.cond_std

    def standardise(self, r: torch.Tensor) -> torch.Tensor:
        return r / self.sigma68

    def to_physical(self, y: torch.Tensor, *, asinh: bool) -> torch.Tensor:
        first = y[..., 0:1]
        if asinh:
            first = 0.5 * (torch.exp(first) - torch.exp(-first))
        r_k = first * self.sigma68[:, 0:1]
        rest = y[..., 1:] * self.sigma68[:, 1:]
        return torch.cat([r_k, rest], dim=-1)

    def config(self) -> dict[str, list[float]]:
        return {
            "cond_mean": self.cond_mean.reshape(-1).tolist(),
            "cond_std": self.cond_std.reshape(-1).tolist(),
            "sigma68": self.sigma68.reshape(-1).tolist(),
        }


class _KsimBase(nn.Module):
    model_id = "ksim"

    def __init__(self, config: Mapping[str, Any], normaliser: ResidualNormaliser) -> None:
        super().__init__()
        self.config = dict(config)
        self.config_name = str(config.get("name", ""))
        self.norm = normaliser

    def metadata(self) -> dict[str, str]:
        return {
            "model_id": self.model_id,
            "model_family": str(self.config["family"]),
            "ksim_config_name": self.config_name,
            "ksim_config": json.dumps(self.config, sort_keys=True),
            "ksim_schema": KSIM_SCHEMA,
            "normalisation": "Bprime train condition mean/std and global sigma68 per component",
            "pre_transform": "asinh on standardised r_k" if self.config.get("asinh") else "none",
            "invalid_convention": "r_k <= -1 -> pt_reco = 0, flags bit 3",
            "z_semantics": "base standard-normal draw (cNF) / initial noise (CFM), shape (n, 3)",
        }


class KsimCNF(_KsimBase):
    """Conditional neural spline flow (zuko NSF) with an io_v1 forward."""

    model_id = "ksim_cnf"

    def __init__(self, config: Mapping[str, Any], normaliser: ResidualNormaliser) -> None:
        import zuko

        super().__init__(config, normaliser)
        width = int(config["width"])
        self.flow = zuko.flows.NSF(
            Z_DIM,
            context=COND_DIM,
            bins=8,
            slope=1e-3,
            transforms=int(config["transforms"]),
            hidden_features=(width, width, width),
            randperm=True,
        )

    def sample_standardised(self, c: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.flow.transform(c).inv(z)

    def log_prob_standardised(self, c: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.flow(c).log_prob(y)

    def forward(self, q, pt, eta, phi, z):  # noqa: D102 - io_v1 signature
        q = q.to(torch.int8)
        pt = pt.to(torch.float32)
        eta = eta.to(torch.float32)
        phi = phi.to(torch.float32)
        z = z.to(torch.float32).reshape(-1, Z_DIM)
        c = self.norm.condition(q, pt, eta, phi)
        y = self.sample_standardised(c, z)
        r = self.norm.to_physical(y, asinh=bool(self.config["asinh"]))
        return assemble_outputs(q, pt, eta, phi, r)

    @classmethod
    def from_checkpoint(cls, path) -> "KsimCNF":
        payload = load_checkpoint(path)
        normaliser = ResidualNormaliser(**payload["normalisation"])
        model = cls(payload["config"], normaliser)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model


def make_velocity_mlp(hidden: int, width: int) -> nn.Sequential:
    """Velocity field MLP: (r_t, t, c) 3 + 1 + 5 inputs, SiLU, 3 outputs."""
    layers: list[nn.Module] = [nn.Linear(Z_DIM + 1 + COND_DIM, width), nn.SiLU()]
    for _ in range(int(hidden) - 1):
        layers += [nn.Linear(width, width), nn.SiLU()]
    layers += [nn.Linear(width, Z_DIM)]
    return nn.Sequential(*layers)


class KsimCFM(_KsimBase):
    """Conditional flow matching (linear path) with an unrolled io_v1 forward."""

    model_id = "ksim_cfm"

    def __init__(self, config: Mapping[str, Any], normaliser: ResidualNormaliser) -> None:
        super().__init__(config, normaliser)
        self.velocity = make_velocity_mlp(int(config["hidden"]), int(config["width"]))

    @staticmethod
    def _tvec(r: torch.Tensor, t: float) -> torch.Tensor:
        return r[..., :1] * 0.0 + t

    def velocity_field(self, r_t: torch.Tensor, t_vec: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Velocity for a per-sample time vector t_vec of shape (n, 1)."""
        return self.velocity(torch.cat([r_t, t_vec, c], dim=-1))

    def predict_velocity(self, r_t: torch.Tensor, t: float, c: torch.Tensor) -> torch.Tensor:
        tvec = self._tvec(r_t, float(t))
        return self.velocity_field(r_t, tvec, c)

    def sample_standardised(self, c: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        sampler = str(self.config["sampler"])
        steps = int(self.config["steps"])
        h = 1.0 / steps
        r = z
        for index in range(steps):
            t = index * h
            if sampler == "euler":
                r = r + h * self.predict_velocity(r, t, c)
            elif sampler == "midpoint":
                k1 = self.predict_velocity(r, t, c)
                k2 = self.predict_velocity(r + 0.5 * h * k1, t + 0.5 * h, c)
                r = r + h * k2
            else:
                raise ValueError("unknown CFM sampler %r" % sampler)
        return r

    def forward(self, q, pt, eta, phi, z):  # noqa: D102 - io_v1 signature
        q = q.to(torch.int8)
        pt = pt.to(torch.float32)
        eta = eta.to(torch.float32)
        phi = phi.to(torch.float32)
        z = z.to(torch.float32).reshape(-1, Z_DIM)
        c = self.norm.condition(q, pt, eta, phi)
        y = self.sample_standardised(c, z)
        r = self.norm.to_physical(y, asinh=False)
        return assemble_outputs(q, pt, eta, phi, r)

    @classmethod
    def from_checkpoint(cls, path) -> "KsimCFM":
        payload = load_checkpoint(path)
        normaliser = ResidualNormaliser(**payload["normalisation"])
        model = cls(payload["config"], normaliser)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model


def build_model(
    name: str,
    normaliser: ResidualNormaliser,
    *,
    config: Mapping[str, Any] | None = None,
) -> nn.Module:
    """Build an untrained model for a PREREG cNF/CFM config name."""
    if config is None:
        if name not in CONFIGS:
            raise KeyError("unknown ksim config %r; known: %s" % (name, sorted(CONFIGS)))
        config = {**CONFIGS[name], "name": name}
    else:
        config = {**config, "name": name}
    family = str(config["family"])
    if family == "cnf":
        return KsimCNF(config, normaliser)
    if family == "cfm":
        return KsimCFM(config, normaliser)
    raise ValueError("unknown family %r" % family)


def load_normalisation(path) -> ResidualNormaliser:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return ResidualNormaliser(
        payload["condition"]["mean"],
        payload["condition"]["std"],
        payload["sigma68"],
    )


CHECKPOINT_SCHEMA = "t7b_ksim_checkpoint/v1"


def save_checkpoint(
    path,
    model: nn.Module,
    *,
    training: Mapping[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "config": dict(model.config),
        "normalisation": model.norm.config(),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "training": dict(training or {}),
    }
    torch.save(payload, target)
    return target


def load_checkpoint(path) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unexpected checkpoint schema: %r" % payload.get("schema"))
    return payload
