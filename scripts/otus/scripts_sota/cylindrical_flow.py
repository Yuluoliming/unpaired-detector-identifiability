"""Stochastic residual flow in cylindrical coordinates for dimuon p4.

This is the Run E model family.  It keeps Virat's physically bounded residual
parameterization but promotes it from a one-shot stochastic residual MLP to a
short *flow*: ``flow_steps`` conditional residual transforms applied in
sequence to ``u = [log pT-, eta-, phi-, log pT+, eta+, phi+]``.

Each step is conditioned on the current event kinematics through the same 14
physics features as ``scripts_sota.ot``.  Phi is updated through sin/cos so
the flow lives on S^1, and the four-momentum is rebuilt on the muon mass shell
after every step.  The noise model is a Gaussian core plus a Student-t tail
with configurable per-coordinate floors/scales, exactly the parameterization
that the reference notebook introduced; ``set_noise_multipliers`` lets a stage
schedule turn the stochasticity on progressively.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .ot import cylindrical_physics_features
except ImportError:  # scripts_sota/ added directly to sys.path
    from ot import cylindrical_physics_features
from physics import validate_daughter_masses


_EPS = 1e-8
_CYLINDRICAL_DIM = 6


def p4_to_cylindrical(values: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """Convert [N, 8] dimuon p4 to [N, 6] cylindrical coordinates."""
    if values.ndim != 2 or values.shape[1] != 8:
        raise ValueError(f"Expected [N, 8], got {tuple(values.shape)}")
    p1, p2 = values[:, 0:4], values[:, 4:8]
    pt1 = torch.sqrt(torch.clamp(p1[:, 0] ** 2 + p1[:, 1] ** 2, min=eps))
    pt2 = torch.sqrt(torch.clamp(p2[:, 0] ** 2 + p2[:, 1] ** 2, min=eps))
    eta1 = torch.asinh(p1[:, 2] / torch.clamp(pt1, min=eps))
    eta2 = torch.asinh(p2[:, 2] / torch.clamp(pt2, min=eps))
    phi1 = torch.atan2(p1[:, 1], p1[:, 0])
    phi2 = torch.atan2(p2[:, 1], p2[:, 0])
    return torch.stack(
        [torch.log(pt1), eta1, phi1, torch.log(pt2), eta2, phi2],
        dim=1,
    )


def cylindrical_to_p4(coordinates: torch.Tensor, muon_mass: float) -> torch.Tensor:
    """Rebuild on-shell dimuon p4 from [N, 6] cylindrical coordinates."""
    if coordinates.ndim != 2 or coordinates.shape[1] != _CYLINDRICAL_DIM:
        raise ValueError(f"Expected [N, 6], got {tuple(coordinates.shape)}")
    particles = []
    mass = float(muon_mass)
    for start in (0, 3):
        logpt = torch.clamp(coordinates[:, start], min=-7.0, max=9.0)
        eta = torch.clamp(coordinates[:, start + 1], min=-6.0, max=6.0)
        phi = torch.atan2(
            torch.sin(coordinates[:, start + 2]),
            torch.cos(coordinates[:, start + 2]),
        )
        pt = torch.exp(logpt)
        px = pt * torch.cos(phi)
        py = pt * torch.sin(phi)
        pz = pt * torch.sinh(eta)
        energy = torch.sqrt(
            torch.clamp(px * px + py * py + pz * pz + mass * mass, min=_EPS)
        )
        particles.append(torch.stack([px, py, pz, energy], dim=1))
    return torch.cat(particles, dim=1)


def condition_stats_np(train_p4: np.ndarray, daughter_masses) -> tuple[np.ndarray, np.ndarray]:
    """Train mean/std of the 14D physics condition features."""
    tensor = torch.as_tensor(train_p4, dtype=torch.float32)
    features = cylindrical_physics_features(tensor, daughter_masses=daughter_masses, eps=_EPS)
    mean = features.mean(dim=0).numpy().astype(np.float32)
    std = features.std(dim=0, unbiased=False).numpy().astype(np.float32)
    std = np.where(np.isfinite(std) & (std > 1e-7), std, 1.0).astype(np.float32)
    return mean, std


_SIGMA_FLOOR_SPEC_KEYS = frozenset(
    {
        "schema_version",
        "eta_bins",
        "logpt_a",
        "logpt_b",
        "power_c",
        "power_alpha",
        "power_pivot_gev",
        "linear_offset",
        "linear_slope",
        "knee_pt_gev",
        "sigma_cap",
        "pt_max_gev",
        "phi_a",
        "phi_b",
        "eta_a",
        "eta_b",
        "tail_ratio",
        "scale",
        "units",
        "form",
        "mode",
        "provenance",
    }
)


def _validate_sigma_floor_spec(spec: dict) -> dict:
    """Validate a physics resolution kernel spec and normalize defaults.

    The spec is a small eta-binned parameterisation of the per-muon noise
    amplitude in the model's cylindrical coordinates. Two forms are supported:

    * ``logpt_a`` / ``logpt_b``: ``sigma = scale * sqrt(a(eta)^2 + (b(eta)/pT)^2)``
      (a resolution that falls with pT), and
    * ``power_c`` / ``power_alpha``: ``sigma = scale * c(eta) * (pT/pivot)^alpha(eta)``
      (calibrated on CMS: the per-muon log-pT amplitude *increases* with pT).

    The spec is stored as plain Python attributes (never buffers) so that
    checkpoints written without a kernel keep an unchanged state dict.
    """
    if not isinstance(spec, dict):
        raise ValueError("core_sigma_floor_spec must be a mapping")
    unknown = sorted(set(spec) - _SIGMA_FLOOR_SPEC_KEYS)
    if unknown:
        raise ValueError(
            f"core_sigma_floor_spec has unsupported keys {unknown}; allowed: "
            f"{sorted(_SIGMA_FLOOR_SPEC_KEYS)}"
        )
    eta_bins = [float(value) for value in spec.get("eta_bins", [])]
    if len(eta_bins) < 2:
        raise ValueError("core_sigma_floor_spec.eta_bins needs at least two edges")
    if any(b <= a for a, b in zip(eta_bins, eta_bins[1:])):
        raise ValueError("core_sigma_floor_spec.eta_bins must be strictly increasing")
    n_bins = len(eta_bins) - 1
    normalized: dict = {
        "eta_bins": eta_bins,
        "tail_ratio": float(spec.get("tail_ratio", 0.0)),
        "scale": float(spec.get("scale", 1.0)),
        "sigma_cap": float(spec.get("sigma_cap", 0.25)),
        "pt_max_gev": float(spec.get("pt_max_gev", 200.0)),
    }
    if normalized["tail_ratio"] < 0.0:
        raise ValueError("core_sigma_floor_spec.tail_ratio must be non-negative")
    if not normalized["scale"] > 0.0:
        raise ValueError("core_sigma_floor_spec.scale must be positive")
    if not normalized["sigma_cap"] > 0.0:
        raise ValueError("core_sigma_floor_spec.sigma_cap must be positive")
    if not normalized["pt_max_gev"] > 0.0:
        raise ValueError("core_sigma_floor_spec.pt_max_gev must be positive")
    power_mode = "power_c" in spec or "power_alpha" in spec
    linear_mode = "linear_offset" in spec or "linear_slope" in spec
    if power_mode and linear_mode:
        raise ValueError(
            "core_sigma_floor_spec: use only one of power_c/power_alpha or "
            "linear_offset/linear_slope"
        )
    if linear_mode:
        if "linear_offset" not in spec or "linear_slope" not in spec:
            raise ValueError(
                "core_sigma_floor_spec.linear_offset and linear_slope must be "
                "provided together"
            )
        if "logpt_a" in spec or "logpt_b" in spec:
            raise ValueError(
                "core_sigma_floor_spec: use either logpt_a/logpt_b or the "
                "linear_offset/linear_slope form, not both"
            )
        for key in ("linear_offset", "linear_slope"):
            values = [float(value) for value in spec[key]]
            if len(values) != n_bins:
                raise ValueError(
                    f"core_sigma_floor_spec.{key} must have {n_bins} values"
                )
            if not bool(np.isfinite(values).all()):
                raise ValueError(f"core_sigma_floor_spec.{key} must be finite")
            if any(value < 0.0 for value in values):
                raise ValueError(f"core_sigma_floor_spec.{key} must be non-negative")
            normalized[key] = values
        knee = float(spec.get("knee_pt_gev", 0.0))
        if not bool(np.isfinite(knee)) or knee < 0.0:
            raise ValueError(
                "core_sigma_floor_spec.knee_pt_gev must be finite and non-negative"
            )
        normalized["knee_pt_gev"] = knee
        normalized["mode"] = "linear"
    elif power_mode:
        if "power_c" not in spec or "power_alpha" not in spec:
            raise ValueError(
                "core_sigma_floor_spec.power_c and power_alpha must be provided together"
            )
        if "logpt_a" in spec or "logpt_b" in spec:
            raise ValueError(
                "core_sigma_floor_spec: use either logpt_a/logpt_b or "
                "power_c/power_alpha, not both"
            )
        for key in ("power_c", "power_alpha"):
            values = [float(value) for value in spec[key]]
            if len(values) != n_bins:
                raise ValueError(
                    f"core_sigma_floor_spec.{key} must have {n_bins} values"
                )
            if not bool(np.isfinite(values).all()):
                raise ValueError(f"core_sigma_floor_spec.{key} must be finite")
            if key == "power_c" and any(value < 0.0 for value in values):
                raise ValueError("core_sigma_floor_spec.power_c must be non-negative")
            normalized[key] = values
        pivot = float(spec.get("power_pivot_gev", 10.0))
        if not pivot > 0.0:
            raise ValueError("core_sigma_floor_spec.power_pivot_gev must be positive")
        normalized["power_pivot_gev"] = pivot
        normalized["mode"] = "power_law"
    else:
        for key in ("logpt_a", "logpt_b"):
            values = [float(value) for value in spec.get(key, [])]
            if len(values) != n_bins:
                raise ValueError(f"core_sigma_floor_spec.{key} must have {n_bins} values")
            if any(value < 0.0 for value in values):
                raise ValueError(f"core_sigma_floor_spec.{key} must be non-negative")
            normalized[key] = values
        normalized["mode"] = "sqrt"
    for key in ("phi_a", "phi_b", "eta_a", "eta_b"):
        values = [float(value) for value in spec.get(key, [0.0] * n_bins)]
        if len(values) != n_bins:
            raise ValueError(f"core_sigma_floor_spec.{key} must have {n_bins} values")
        if any(value < 0.0 for value in values):
            raise ValueError(f"core_sigma_floor_spec.{key} must be non-negative")
        normalized[key] = values
    return normalized


class CylindricalFlowStep(nn.Module):
    """One conditional stochastic residual transform on cylindrical coords.

    The mean part of the residual has two parameterisations, selected by
    ``model_config['mean_mode']``:

    * ``"neural"`` (default, every checkpoint written before 2026-10-13): the
      mean pre-activation is the head's first six outputs, scaled by ``tanh``
      and ``mean_residual_limits``;
    * ``"structured"``: the mean is the *fixed* per-muon offset
      ``mean_table[eta_bin] + mean_logpt_slope * (log pT - log_pt_pivot)``, and
      the head's mean rows are ignored. The tables are plain attributes, not
      buffers, so a checkpoint written without them keeps an unchanged state
      dict.

    Why the second mode exists (2026-10-13 diagnosis): the decoder's mean map is
    fitted by a *marginal* objective, so a free network can satisfy it by putting
    every event at its own saturation value while the per-event conditional mean
    is wrong by ~21 reference sigmas. On the paired bench the true conditional
    mean is a per-|eta| offset of order 1e-3, i.e. a handful of numbers, so the
    honest parameterisation is a rigid one.
    """

    def __init__(
        self,
        condition_dim: int,
        hidden_dims: Sequence[int],
        activation: type[nn.Module],
        model_config: dict[str, Any],
        mean_mode: str | None = None,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        previous = condition_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(previous, int(width)), nn.LayerNorm(int(width)), activation()])
            previous = int(width)
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(previous, 18)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-4)
        # One-line constant modes set below are re-decided in `sync_head_init`,
        # which joint_model calls after it knows whether rows were stripped: in
        # the trainable-amplitude mode the SURVIVING rows must be non-zero or the
        # gradient through them is exactly zero (the 2026-10-14 defect).
        with torch.no_grad():
            self.head.bias[:6].zero_()
            self.head.bias[6:12].fill_(float(model_config["core_log_sigma_bias"]))
            self.head.bias[12:18].fill_(float(model_config["tail_log_sigma_bias"]))
        for name in ["mean_residual_limits", "core_sigma_floors", "core_sigma_scales", "tail_sigma_scales"]:
            values = torch.as_tensor(model_config[name], dtype=torch.float32)
            if values.numel() != _CYLINDRICAL_DIM:
                raise ValueError(f"{name} must contain six coordinate values")
            if name.endswith("floors") and bool((values < 0).any()):
                raise ValueError(f"{name} must be non-negative")
            self.register_buffer(name, values)
        # Optional tail floor, default OFF so every checkpoint written before
        # 2026-09-23 loads with an unchanged state dict. When enabled it is a
        # registered buffer and part of the checkpoint; when absent the
        # attribute is None and the forward pass adds nothing.
        tail_floors = model_config.get("tail_sigma_floors")
        if tail_floors is None:
            self.tail_sigma_floors = None
        else:
            values = torch.as_tensor(tail_floors, dtype=torch.float32)
            if values.numel() != _CYLINDRICAL_DIM:
                raise ValueError("tail_sigma_floors must contain six coordinate values")
            if bool((values < 0).any()):
                raise ValueError("tail_sigma_floors must be non-negative")
            self.register_buffer("tail_sigma_floors", values)
        self.student_t_df = float(model_config["student_t_degrees_of_freedom"])
        self.maximum_heavy_noise = float(model_config["maximum_heavy_noise"])
        if self.student_t_df <= 2.0:
            raise ValueError("Student-t degrees of freedom must exceed two")
        # Optional physics resolution kernel (A2.3). Default OFF; stored as
        # plain attributes so checkpoints written without it are unchanged.
        self.sigma_floor_spec = None
        self.freeze_noise_amplitude = bool(model_config.get("freeze_noise_amplitude", False))
        floor_spec = model_config.get("core_sigma_floor_spec")
        if floor_spec is not None:
            self.sigma_floor_spec = _validate_sigma_floor_spec(floor_spec)
        if self.freeze_noise_amplitude and self.sigma_floor_spec is None:
            raise ValueError(
                "freeze_noise_amplitude requires core_sigma_floor_spec "
                "(there is nothing to freeze otherwise)"
            )
        self.core_noise_multiplier = 1.0
        self.tail_noise_multiplier = 1.0

        # Optional TRAINABLE kernel amplitude (2026-10-14). Absent in every
        # earlier config, so old checkpoints are unchanged.
        #
        # Why this exists: with `freeze_noise_amplitude` the kernel REPLACES the
        # learned sigma, and with the learned path the hard `torch.maximum`
        # zeroes the gradient wherever the learned sigma sits below the floor.
        # Either way the decode direction has no live parameter, which is how a
        # 415,268-parameter decoder trunk ended up receiving no gradient at all
        # (memory section 1.44-1.46).
        #
        # This mode keeps the kernel as the physical FLOOR and lets the head
        # supply a bounded multiplicative correction:
        #
        #     core_sigma = physics_floor * (1 + eps * tanh(head_out))
        #
        # so the amplitude can never fall below the physics prior, the head has a
        # live gradient, and `eps` bounds how far the data may pull it. `eps` and
        # the initialisation are chosen so the step starts EXACTLY at the shipped
        # kernel: full heads have to be non-zero for a gradient to exist, so the
        # surviving rows are re-drawn small instead of zeroed.
        self.noise_amplitude_mode = str(
            model_config.get("noise_amplitude_mode", "")
        ).lower() or ("kernel_frozen" if self.freeze_noise_amplitude else "learned")
        self.amplitude_epsilon = float(model_config.get("amplitude_epsilon", 0.5))
        self._reshuffle_head_for_live_amplitude = (
            self.noise_amplitude_mode == "kernel_trainable"
        )
        # Filled by forward() in kernel_trainable mode so the effective amplitude
        # is observable without a second forward pass.
        self.last_amplitude_factor = None

        # Optional structured mean map. Stored as plain Python attributes so a
        # checkpoint written without it keeps an unchanged state dict.
        # The per-map override block is merged by the caller, which knows which
        # component this step belongs to, so an explicit argument wins.
        self.mean_mode = str(mean_mode if mean_mode is not None
                             else model_config.get("mean_mode", "neural"))
        if self.mean_mode not in {"neural", "structured", "structured_decoder_only",
                                  "structured_decoder_learned"}:
            raise ValueError(
                f"mean_mode must be 'neural', 'structured', 'structured_decoder_only' or "
                f"'structured_decoder_learned', got {self.mean_mode!r}"
            )
        self.mean_table = None
        self.mean_table_parameter = None
        self.mean_logpt_slope = None
        self.mean_eta_edges = None
        self.mean_log_pt_pivot = float(model_config.get("mean_log_pt_pivot", 2.0))
        if self.mean_mode in {"structured", "structured_decoder_only",
                              "structured_decoder_learned"}:
            table = model_config["mean_table"]
            if not isinstance(table, list) or len(table) != _CYLINDRICAL_DIM:
                raise ValueError("mean_table must be a list of six coordinates")
            table = [list(column) for column in table]
            lengths = {len(column) for column in table if column}
            if len(lengths) > 1:
                raise ValueError("mean_table columns must all have the same number of bins")
            edges = [float(value) for value in model_config["mean_eta_edges"]]
            if lengths and len(edges) != lengths.pop() + 1:
                raise ValueError("mean_eta_edges must have one more edge than the table has bins")
            if any(b <= a for a, b in zip(edges, edges[1:])):
                raise ValueError("mean_eta_edges must be strictly increasing")
            slope = model_config.get("mean_logpt_slope")
            if slope is None:
                slope = [0.0] * _CYLINDRICAL_DIM
            slope = [float(value) for value in slope]
            if len(slope) != _CYLINDRICAL_DIM:
                raise ValueError("mean_logpt_slope must contain six coordinate values")
            self.mean_table = table
            self.mean_logpt_slope = slope
            self.mean_eta_edges = edges

    def set_mean_table_parameter(self, parameter) -> None:
        """Use a shared, trainable tensor for the structured mean table.

        The composed form is intentionally fixed: only the numbers inside the
        table vary. The shared tensor makes the decoder's table and the encoder's
        (its negation) the same object, so one gradient update moves both and the
        composition stays the identity to first order.
        """
        if self.mean_mode != "structured_decoder_learned":
            raise ValueError(
                "set_mean_table_parameter requires mean_mode 'structured_decoder_learned'"
            )
        self.mean_table_parameter = parameter

    def _structured_mean(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Fixed per-coordinate mean offset, (N, 6), from the eta table.

        Coordinates are [log pT-, eta-, phi-, log pT+, eta+, phi+]. Each entry of
        ``mean_table`` is either a table of per-|eta|-bin values (for the log-pT
        coordinates, optionally plus ``mean_logpt_slope[coord] * (log pT - pivot)``)
        or an empty list, meaning "this coordinate gets no shift". The face
        coordinates are normally empty: the response does not move phi or eta
        coherently, and forcing them to zero is the honest default.
        """
        columns = []
        for index in range(_CYLINDRICAL_DIM):
            entries = self.mean_table[index]
            if not entries:
                columns.append(torch.zeros_like(coordinates[:, index]))
                continue
            table_parameter = getattr(self, "mean_table_parameter", None)
            if table_parameter is not None and index in (0, 3):
                # Trainable table: the FORM is fixed (one number per |eta| bin,
                # shared by both muons), only the numbers move.
                table = table_parameter
            else:
                table = torch.as_tensor(
                    entries, dtype=coordinates.dtype, device=coordinates.device
                )
            if index in (0, 3):
                eta_index = 1 if index == 0 else 4
                edges = torch.as_tensor(
                    self.mean_eta_edges, dtype=coordinates.dtype, device=coordinates.device
                )
                bin_index = torch.clamp(
                    torch.bucketize(coordinates[:, eta_index].abs(), edges, right=False) - 1,
                    min=0,
                    max=table.numel() - 1,
                )
                value = table[bin_index]
                if self.mean_logpt_slope[index] != 0.0:
                    value = value + self.mean_logpt_slope[index] * (
                        coordinates[:, index] - self.mean_log_pt_pivot
                    )
            else:
                value = table[0].expand(coordinates.shape[0])
            columns.append(value)
        return torch.stack(columns, dim=1)

    def set_noise_multipliers(self, core: float, tail: float) -> None:
        self.core_noise_multiplier = float(core)
        self.tail_noise_multiplier = float(tail)

    def _sigma_floor(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Per-coordinate physics noise floor, (N, 6), from the kernel spec.

        Coordinates are [log pT-, eta-, phi-, log pT+, eta+, phi+]. The log-pT
        channel is either ``scale * sqrt(a(eta)^2 + (b(eta)/pT)^2)`` or, in
        power-law mode, ``scale * c(eta) * (pT / pivot)^alpha(eta)``. Tails
        outside the eta table clamp to the last bin so an extrapolated event is
        still bounded.
        """
        spec = self.sigma_floor_spec
        edges = torch.as_tensor(
            spec["eta_bins"], dtype=coordinates.dtype, device=coordinates.device
        )
        scale = float(spec["scale"])
        mode = spec.get("mode", "sqrt")

        def table(name: str, index: torch.Tensor) -> torch.Tensor:
            values = torch.as_tensor(
                spec[name], dtype=coordinates.dtype, device=coordinates.device
            )
            return values[index]

        columns = []
        sigma_cap = float(spec["sigma_cap"])
        pt_max = float(spec["pt_max_gev"])
        for start in (0, 3):
            eta = coordinates[:, start + 1]
            logpt = torch.clamp(coordinates[:, start], min=-7.0, max=9.0)
            # Clamp pT before evaluating the kernel: the amplitude laws grow
            # without bound, and an unclamped high-pT tail event would get an
            # arbitrarily large noise amplitude and blow up the loss.
            pt = torch.clamp(torch.exp(logpt), max=pt_max)
            if mode == "power_law":
                n_bins = len(spec["power_c"])
            elif mode == "linear":
                n_bins = len(spec["linear_offset"])
            else:
                n_bins = len(spec["logpt_a"])
            index = torch.clamp(
                torch.bucketize(eta.abs(), edges, right=False) - 1,
                min=0,
                max=n_bins - 1,
            )
            if mode == "power_law":
                c = table("power_c", index)
                alpha = table("power_alpha", index)
                sigma = scale * c * (pt / float(spec["power_pivot_gev"])) ** alpha
            elif mode == "linear":
                offset = table("linear_offset", index)
                slope = table("linear_slope", index)
                # Optional knee: the per-muon log-pT resolution is pT-flat below
                # knee_pt_gev (multiple-scattering floor) and rises linearly
                # above it. Needed because a pure offset+slope law cannot
                # satisfy J/psi (median muon pT 13.1 GeV), Z (41.0) and
                # Upsilon (4.7) at once (I2, 2026-10-04).
                knee = float(spec.get("knee_pt_gev", 0.0))
                sigma = scale * (
                    offset + slope * torch.clamp(pt - knee, min=0.0)
                )
            else:
                a = table("logpt_a", index)
                b = table("logpt_b", index)
                sigma = scale * torch.sqrt(
                    torch.clamp(a * a + (b / pt) ** 2, min=1e-12)
                )
            columns.append(torch.clamp(sigma, max=sigma_cap))
            eta_a = table("eta_a", index)
            eta_b = table("eta_b", index)
            columns.append(
                torch.clamp(
                    scale
                    * torch.sqrt(
                        torch.clamp(eta_a * eta_a + (eta_b / pt) ** 2, min=1e-12)
                    ),
                    max=sigma_cap,
                )
            )
            phi_a = table("phi_a", index)
            phi_b = table("phi_b", index)
            columns.append(
                torch.clamp(
                    scale
                    * torch.sqrt(
                        torch.clamp(phi_a * phi_a + (phi_b / pt) ** 2, min=1e-12)
                    ),
                    max=sigma_cap,
                )
            )
        return torch.stack(columns, dim=1)

    def mean_delta_for(self, coordinates: torch.Tensor,
                       condition: torch.Tensor) -> torch.Tensor:
        """The mean map's contribution, alone and inspectable.

        Exists so a test can assert "the mean map is exactly zero" without
        reaching into the head, and so the property stays checkable now that a
        stripped head carries the branch. Returns zeros when the mean rows were
        removed and no structured table replaced them.
        """
        head = self.head
        stripped = isinstance(head, torch.nn.Identity) or bool(
            getattr(head, "_mean_rows_stripped", 0)
        )
        if self.mean_mode in {"structured", "structured_decoder_only",
                              "structured_decoder_learned"}:
            return self._structured_mean(coordinates)
        if stripped:
            return torch.zeros_like(coordinates)
        mean_raw = head(self.backbone(condition))[:, 0:6]
        return torch.tanh(mean_raw) * self.mean_residual_limits

    def sync_head_init(self) -> None:
        """Re-initialise the head rows that survived a strip.

        Two jobs, both about not creating a dead branch:

        * in ``kernel_trainable`` mode the sigma rows drive the amplitude, so
          they must be non-zero. Zeroing them (the old ``freeze`` habit) makes
          ``1 + eps * tanh(0)`` an exact identity and its gradient exactly zero,
          which is the defect this mode exists to fix. Non-zero weights with a
          zero bias keep the step at EXACTLY the shipped kernel while leaving a
          live gradient, because ``tanh(W @ h)`` is zero only for the bias term;
        * the stock ``core_log_sigma_bias`` / ``tail_log_sigma_bias`` constants
          are meaningless once the kernel supplies the amplitude, so the
          surviving sigma rows are re-drawn small around zero.

        A no-op for every mode that does not set ``kernel_trainable``.
        """
        if not self._reshuffle_head_for_live_amplitude:
            return
        head = self.head
        if isinstance(head, nn.Identity):
            return
        mean_rows = 0 if getattr(head, "_mean_rows_stripped", 0) else 6
        sigma_rows = 0 if getattr(head, "_sigma_rows_stripped", False) else 12
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            if sigma_rows:
                # Small but non-zero: the amplitude correction starts at 1.0 to
                # machine precision while d(amplitude)/d(weight) is non-zero.
                nn.init.normal_(head.weight[mean_rows:], mean=0.0, std=1e-3)
                head.bias[mean_rows:].zero_()
            if mean_rows:
                nn.init.normal_(head.weight[:mean_rows], mean=0.0, std=1e-3)
                head.bias[:mean_rows].zero_()

    def forward(self, coordinates: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        # Cache the inputs of the most recent forward so a loss term can read the
        # injected sigma without a second pass (2026-10-14, the width anchor).
        # Kept as plain attributes, NOT registered buffers: they are per-batch and
        # must not enter a state_dict or a checkpoint.
        self.last_coordinates = coordinates
        self.last_condition = condition
        # A head may have had rows physically removed when the mean map or the
        # learned noise amplitude is not part of the model (2026-10-14). Removed
        # means absent: the branch is skipped, not computed at zero, because a
        # zero row is indistinguishable from an untrained one and hid a dead
        # 406,016-parameter decoder trunk for four arms.
        mean_stripped = bool(getattr(self.head, "_mean_rows_stripped", 0))
        sigma_stripped = bool(getattr(self.head, "_sigma_rows_stripped", False))
        # A step whose head was removed carries no learned response at all: the
        # physics kernel IS the response. Identity here is deliberate, so the
        # short circuit is on the module type rather than on the row markers.
        head_removed = isinstance(self.head, torch.nn.Identity)
        mean_raw = None
        core_raw = None
        tail_raw = None
        if head_removed or (mean_stripped and sigma_stripped):
            response = None
            mean_delta = torch.zeros_like(coordinates)
        else:
            response = self.head(self.backbone(condition))
            expected = 18 - (6 if mean_stripped else 0) - (12 if sigma_stripped else 0)
            if response.shape[1] != expected:
                raise RuntimeError(
                    f"flow head emitted {response.shape[1]} columns, expected {expected} "
                    f"(mean_stripped={mean_stripped}, sigma_stripped={sigma_stripped})"
                )
            offset = 0
            if mean_stripped:
                mean_raw = None
            else:
                mean_raw = response[:, 0:6]
                offset = 6
            if sigma_stripped:
                core_raw = None
                tail_raw = None
            else:
                core_raw = response[:, offset:offset + 6]
                tail_raw = response[:, offset + 6:offset + 12]

        if mean_raw is None:
            if self.mean_mode in {"structured", "structured_decoder_only",
                                  "structured_decoder_learned"}:
                mean_delta = self._structured_mean(coordinates)
            else:
                mean_delta = torch.zeros_like(coordinates)
        elif self.mean_mode in {"structured", "structured_decoder_only",
                                "structured_decoder_learned"}:
            # The head's mean rows are ignored; the map is the fixed table.
            mean_delta = self._structured_mean(coordinates)
        else:
            mean_delta = torch.tanh(mean_raw) * self.mean_residual_limits

        if core_raw is None:
            core_sigma = torch.zeros_like(coordinates)
            tail_sigma = torch.zeros_like(coordinates)
        else:
            core_sigma = self.core_sigma_floors + F.softplus(core_raw) * self.core_sigma_scales
            tail_sigma = F.softplus(tail_raw) * self.tail_sigma_scales
            if self.tail_sigma_floors is not None:
                tail_sigma = tail_sigma + self.tail_sigma_floors
        if self.sigma_floor_spec is not None:
            physics_floor = self._sigma_floor(coordinates)
            tail_ratio = self.sigma_floor_spec["tail_ratio"]
            if self.noise_amplitude_mode == "kernel_trainable":
                # The kernel is the physical FLOOR; the head supplies a bounded
                # multiplicative correction. Bounded, so the response can never
                # fall below the prior, and multiplicative, so the gradient
                # reaches the trunk instead of being clamped to zero.
                if core_raw is None:
                    raise RuntimeError(
                        "noise_amplitude_mode='kernel_trainable' needs the head's "
                        "sigma rows; they were stripped"
                    )
                factor = 1.0 + self.amplitude_epsilon * torch.tanh(core_raw)
                core_sigma = physics_floor * factor
                tail_sigma = tail_ratio * core_sigma
                self.last_amplitude_factor = factor.detach()
            elif self.freeze_noise_amplitude:
                core_sigma = physics_floor
                tail_sigma = tail_ratio * physics_floor
            elif core_raw is not None:
                core_sigma = torch.maximum(core_sigma, physics_floor)

        core_noise = torch.randn_like(core_sigma)
        concentration = core_sigma.new_tensor(self.student_t_df / 2.0)
        rate = core_sigma.new_tensor(self.student_t_df / 2.0)
        inverse_scale = torch.distributions.Gamma(concentration, rate).rsample(core_sigma.shape)
        heavy_noise = torch.randn_like(tail_sigma) / torch.sqrt(inverse_scale.clamp_min(1e-5))
        heavy_noise = torch.clamp(
            heavy_noise,
            min=-self.maximum_heavy_noise,
            max=self.maximum_heavy_noise,
        )
        delta = (
            mean_delta
            + self.core_noise_multiplier * core_sigma * core_noise
            + self.tail_noise_multiplier * tail_sigma * heavy_noise
        )
        phi_new = coordinates[:, 2] + delta[:, 2]
        phi_new = torch.atan2(torch.sin(phi_new), torch.cos(phi_new))
        phi_new_p = coordinates[:, 5] + delta[:, 5]
        phi_new_p = torch.atan2(torch.sin(phi_new_p), torch.cos(phi_new_p))
        return torch.stack(
            [
                coordinates[:, 0] + delta[:, 0],
                coordinates[:, 1] + delta[:, 1],
                phi_new,
                coordinates[:, 3] + delta[:, 3],
                coordinates[:, 4] + delta[:, 4],
                phi_new_p,
            ],
            dim=1,
        )


class CylindricalResidualFlowMap(nn.Module):
    """Conditional cylindrical residual flow for one p4 space."""

    def __init__(
        self,
        condition_mean: Sequence[float] | np.ndarray,
        condition_std: Sequence[float] | np.ndarray,
        model_config: dict[str, Any],
        muon_mass: float,
        daughter_masses,
    ):
        super().__init__()
        self.muon_mass = float(muon_mass)
        self.daughter_masses = validate_daughter_masses(daughter_masses)
        self.register_buffer(
            "condition_mean",
            torch.as_tensor(condition_mean, dtype=torch.float32),
        )
        self.register_buffer(
            "condition_std",
            torch.as_tensor(condition_std, dtype=torch.float32),
        )
        activation = getattr(nn, model_config["activation"])
        hidden_dims = [int(value) for value in model_config["hidden_dims"]]
        flow_steps = max(1, int(model_config.get("flow_steps", 2)))
        self.flow_steps = flow_steps
        resolved_mean_mode = model_config.get("mean_mode", "neural")
        learned_table = None
        if resolved_mean_mode == "structured_decoder_learned":
            initial = model_config["mean_table"][0]
            learned_table = nn.Parameter(
                torch.as_tensor(initial, dtype=torch.float32), requires_grad=True
            )
            self.register_parameter("mean_table_learned", learned_table)
        self.steps = nn.ModuleList(
            [
                CylindricalFlowStep(
                    int(self.condition_mean.numel()),
                    hidden_dims,
                    activation,
                    model_config,
                    mean_mode=resolved_mean_mode,
                )
                for _ in range(flow_steps)
            ]
        )
        if learned_table is not None:
            for step in self.steps:
                step.set_mean_table_parameter(learned_table)

    def set_noise_multipliers(self, core: float, tail: float) -> None:
        for step in self.steps:
            step.set_noise_multipliers(core, tail)

    def condition(self, values: torch.Tensor) -> torch.Tensor:
        features = cylindrical_physics_features(
            values,
            daughter_masses=self.daughter_masses,
            eps=_EPS,
        )
        return (features - self.condition_mean) / self.condition_std

    def forward(self, raw_input: torch.Tensor) -> torch.Tensor:
        coordinates = p4_to_cylindrical(raw_input, eps=_EPS)
        current = raw_input
        for step in self.steps:
            condition = self.condition(current)
            coordinates = step(coordinates, condition)
            current = cylindrical_to_p4(coordinates, self.muon_mass)
        return current


class CylindricalFlowAutoencoder(nn.Module):
    """Encoder/decoder pair made of cylindrical residual flow maps."""

    def __init__(
        self,
        x_condition_stats: tuple[np.ndarray, np.ndarray],
        z_condition_stats: tuple[np.ndarray, np.ndarray],
        model_config: dict[str, Any],
        muon_mass: float,
        daughter_masses,
    ):
        super().__init__()
        self.encoder = CylindricalResidualFlowMap(
            x_condition_stats[0],
            x_condition_stats[1],
            model_config,
            muon_mass,
            daughter_masses,
        )
        self.decoder = CylindricalResidualFlowMap(
            z_condition_stats[0],
            z_condition_stats[1],
            model_config,
            muon_mass,
            daughter_masses,
        )

    def set_noise_multipliers(self, core: float, tail: float) -> None:
        self.encoder.set_noise_multipliers(core, tail)
        self.decoder.set_noise_multipliers(core, tail)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return z, self.decode(z)


def build_cylindrical_flow_autoencoder(
    model_config: dict[str, Any],
    x_train: np.ndarray,
    z_train: np.ndarray,
    muon_mass: float,
    daughter_masses,
) -> CylindricalFlowAutoencoder:
    """Construct the model and derive condition statistics from train splits."""
    x_stats = condition_stats_np(x_train, daughter_masses)
    z_stats = condition_stats_np(z_train, daughter_masses)
    return CylindricalFlowAutoencoder(
        x_stats,
        z_stats,
        model_config,
        muon_mass,
        daughter_masses,
    )
