"""Shared stochastic residual model without explicit parent-mass conditioning."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from cylindrical_flow import CylindricalFlowStep, CylindricalResidualFlowMap
from ot import cylindrical_physics_features
from physics import validate_daughter_masses


CONDITION_FEATURES = {
    "log_pt_minus": 0,
    "eta_minus": 1,
    "sin_phi_minus": 2,
    "cos_phi_minus": 3,
    "log_pt_plus": 4,
    "eta_plus": 5,
    "sin_phi_plus": 6,
    "cos_phi_plus": 7,
    "log_pair_mass": 8,
    "log_pair_pt": 9,
    "pair_rapidity": 10,
    "cos_delta_phi": 11,
    "sin_delta_phi": 12,
    "delta_eta": 13,
}


def resolve_condition_indices(spec: Sequence[str | int] | None) -> tuple[int, ...]:
    if spec is None:
        # Run A deliberately excludes the explicit parent-mass coordinate. The
        # response is conditioned on muon kinematics, not a named resonance or
        # fixed mass anchor. The kinematics still contain physical mass
        # information implicitly; this is not claimed to erase it.
        return tuple(index for index in range(14) if index != CONDITION_FEATURES["log_pair_mass"])
    indices = []
    for value in spec:
        index = CONDITION_FEATURES[value] if isinstance(value, str) else int(value)
        if not 0 <= index < 14:
            raise ValueError(f"Condition feature index outside [0, 13]: {index}")
        indices.append(index)
    if len(set(indices)) != len(indices) or not indices:
        raise ValueError("condition_features must be non-empty and contain no duplicates")
    return tuple(indices)


def _balanced_condition_stats(
    arrays_by_region: dict[str, np.ndarray],
    *,
    daughter_masses,
    mass_from_energy: bool,
    indices: tuple[int, ...],
    max_events_per_region: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Equal-region feature statistics, independent of region event counts."""
    feature_blocks = []
    for name, values in arrays_by_region.items():
        limit = len(values)
        if max_events_per_region is not None:
            limit = min(limit, int(max_events_per_region))
        if limit < 2:
            raise ValueError(f"Region {name!r} needs at least two training events")
        features = cylindrical_physics_features(
            torch.as_tensor(values[:limit], dtype=torch.float32),
            daughter_masses=daughter_masses,
            mass_from_energy=mass_from_energy,
        )[:, indices]
        feature_blocks.append(features)
    # Every block contributes equally even if the underlying datasets differ
    # by orders of magnitude.
    means = torch.stack([block.mean(dim=0) for block in feature_blocks])
    second_moments = torch.stack([(block * block).mean(dim=0) for block in feature_blocks])
    mean = means.mean(dim=0)
    variance = torch.clamp(second_moments.mean(dim=0) - mean * mean, min=1e-8)
    std = torch.sqrt(variance)
    return mean.numpy().astype(np.float32), std.numpy().astype(np.float32)


class JointResidualFlowMap(CylindricalResidualFlowMap):
    """Cylindrical residual map with a fixed, auditable condition mask."""

    def __init__(
        self,
        condition_mean: np.ndarray,
        condition_std: np.ndarray,
        condition_indices: tuple[int, ...],
        model_config: dict[str, Any],
        muon_mass: float,
        daughter_masses,
        *,
        mass_from_energy: bool,
    ):
        super().__init__(
            condition_mean,
            condition_std,
            model_config,
            muon_mass,
            daughter_masses,
        )
        self.register_buffer(
            "condition_indices",
            torch.as_tensor(condition_indices, dtype=torch.long),
        )
        self.mass_from_energy = bool(mass_from_energy)

    def condition(self, values: torch.Tensor) -> torch.Tensor:
        features = cylindrical_physics_features(
            values,
            daughter_masses=self.daughter_masses,
            mass_from_energy=self.mass_from_energy,
        ).index_select(1, self.condition_indices)
        return (features - self.condition_mean) / self.condition_std


_NOISE_OVERRIDE_KEYS = frozenset(
    {
        "core_sigma_floors",
        "tail_sigma_floors",
        "core_sigma_scales",
        "tail_sigma_scales",
        # A2.3 physics kernel: an eta-binned amplitude floor and the option to
        # freeze the amplitude entirely (train the mean map only).
        "core_sigma_floor_spec",
        "freeze_noise_amplitude",
        # Trainable bounded kernel amplitude (2026-10-14): the kernel becomes the
        # physical floor and the head supplies `1 + eps*tanh(...)`. Per-map
        # overridable for the same reason as the mean-map keys below.
        "noise_amplitude_mode",
        "amplitude_epsilon",
        # Structured amplitude (2026-10-18): the frozen physics kernel's SHAPE
        # times one (or one-per-|eta|-bin) trainable scale. The scale replaces
        # the per-event head correction, so it is a global calibration parameter
        # and the response stays mass-blind by construction. Per-map overridable
        # like every other noise key.
        "amplitude_scale_init",
        "amplitude_scale_min",
        "amplitude_scale_max",
        "amplitude_scale_mode",
        # Structured mean map (2026-10-13): the mean side gets the same treatment
        # the noise side already had -- a rigid fitted form instead of a free
        # network. The encoder and the decoder need different tables (the encoder
        # inverts the decoder), so the keys must be per-map overridable.
        "mean_mode",
        "mean_table",
        "mean_eta_edges",
        "mean_logpt_slope",
        "mean_log_pt_pivot",
        "freeze_mean_head",
    }
)


def _resolve_noise_overrides(model_config: dict[str, Any], component: str) -> dict[str, Any]:
    """Merge a per-map noise override block into the shared model config.

    The encoder and decoder play opposite roles: the encoder removes detector
    resolution (its posterior may be narrow), the decoder adds it (its floor
    must be wide enough for the physical resolution). The override blocks let a
    config set different floors/scales per map without forking the model code.
    Only the four noise keys are overridable; anything else is a typo.
    """
    key = f"{component}_noise_overrides"
    overrides = model_config.get(key)
    if overrides is None:
        return model_config
    if not isinstance(overrides, dict):
        raise ValueError(f"model.{key} must be a mapping")
    unknown = sorted(set(overrides) - _NOISE_OVERRIDE_KEYS)
    if unknown:
        raise ValueError(
            f"model.{key} has unsupported keys {unknown}; allowed: "
            f"{sorted(_NOISE_OVERRIDE_KEYS)}"
        )
    if not overrides:
        return model_config
    merged = dict(model_config)
    merged.update(overrides)
    return merged


# ---------------------------------------------------------------------------
# Structured amplitude (`noise_amplitude_mode: structured_scale`, 2026-10-18)
# ---------------------------------------------------------------------------
#
# Why this exists. The known-K information programme (docs/known_k_information_
# 2026-10-17.md sections 6.6-6.7, memory.md section 1.74) established that the
# marginal objective cannot identify the noise amplitude and drives it down, so
# the declared calibration must stay external *unless* a paired term or an
# anchor is added. The bench fix is: keep the full objective, add a small paired
# reconstruction term, and INITIALISE the amplitude at the declared calibration.
#
# `kernel_trainable` (2026-10-14) gives the decoder a live gradient, but through
# a PER-EVENT factor `1 + eps*tanh(head)`. That freedom is what section 1.49
# measured being spent narrowing the response, and it makes the amplitude a
# per-event quantity. `structured_scale` is the other end of the same tradeoff:
#
#     core_sigma = scale * kernel_floor(eta, pT)
#
# * `kernel_floor` is the SAME frozen physics kernel already shipped
#   (`core_sigma_floor_spec`), so the |eta|/pT shape and the tail ratio are
#   untouched;
# * `scale` is 1 trainable scalar (or one per |eta| bin, the kernel's own bins),
#   initialised at the declared calibration (`amplitude_scale_init`, default
#   1.10) instead of at the marginal-collapsed optimum. With the SHIPPED kernel
#   tables as the floor, init at 1.10 reproduces the frozen `Run_H_kneeAmp`
#   kernel numerically - that equality is a unit-test contract;
# * the per-event sigma head is NOT used, so the response has exactly one
#   degree of freedom and is mass-blind by construction (no mass in the
#   condition, one global amplitude);
# * optional `[amplitude_scale_min, amplitude_scale_max]` bounds act as the
#   declared calibration band (a hard clamp in the forward pass).
#
# Implementation note: the physics kernel is supplied by
# `CylindricalFlowStep.forward`'s `freeze_noise_amplitude` branch
# (`core_sigma = physics_floor`). Instead of copying that forward pass, the
# amplitude is attached by binding a scaled `_sigma_floor` to each decoder step:
# the kernel branch then multiplies by the trainable scale exactly where the
# kernel's amplitude is formed. `freeze_noise_amplitude` therefore keeps its
# existing meaning ("the kernel replaces the head's sigma") and the new mode only
# adds a scalar in front of it. `noise_layout.read_sigma` reads the same bound
# method, so analysis scripts see the scaled amplitude through the one existing
# source of truth.
STRUCTURED_SCALE_MODE = "structured_scale"
DEFAULT_AMPLITUDE_SCALE_INIT = 1.10
_AMPLITUDE_SCALE_KEYS = frozenset(
    {
        "amplitude_scale_init",
        "amplitude_scale_min",
        "amplitude_scale_max",
        "amplitude_scale_mode",
    }
)
_AMPLITUDE_SCALE_MODES = ("global", "per_eta_bin")


def _resolved_amplitude_mode(model_config: dict[str, Any]) -> str:
    """The effective noise-amplitude mode of one map config (source-verified)."""
    explicit = str(model_config.get("noise_amplitude_mode", "") or "").lower()
    if explicit:
        return explicit
    if bool(model_config.get("freeze_noise_amplitude", False)):
        return "kernel_frozen"
    return "learned"


def declared_amplitude_modes(config: dict[str, Any]) -> tuple[str, str]:
    """(encoder, decoder) effective amplitude modes from a resolved config.

    Used by the run entry point and the tests to check that a declared mode and
    an attached scale parameter agree. Accepts a full resolved config or a bare
    model config block.
    """
    model_config = config.get("model", config) if isinstance(config, dict) else {}
    return (
        _resolved_amplitude_mode(_resolve_noise_overrides(model_config, "encoder")),
        _resolved_amplitude_mode(_resolve_noise_overrides(model_config, "decoder")),
    )


def _resolve_structured_scale_options(
    model_config: dict[str, Any], *, component: str
) -> dict[str, Any] | None:
    """Validate and normalise the structured-scale knobs for one map.

    Returns ``None`` when the mode is not ``structured_scale``. Every other new
    knob is rejected rather than silently ignored: a declared-but-inert key is
    exactly the failure class the 2026-10-17 cleanup went after.
    """
    mode = _resolved_amplitude_mode(model_config)
    supplied = sorted(_AMPLITUDE_SCALE_KEYS & set(model_config))
    if mode != STRUCTURED_SCALE_MODE:
        if supplied:
            raise ValueError(
                f"model {component}: amplitude scale key(s) {supplied} are only "
                "read by noise_amplitude_mode='structured_scale', but the resolved "
                f"mode is {mode!r}. Set the mode or remove the keys."
            )
        if mode not in {"kernel_frozen", "learned", "kernel_trainable"}:
            raise ValueError(
                f"model {component}: unknown noise_amplitude_mode {mode!r}; "
                "supported values are 'kernel_frozen', 'learned', "
                "'kernel_trainable' and 'structured_scale'"
            )
        return None
    spec = model_config.get("core_sigma_floor_spec")
    if spec is None:
        raise ValueError(
            f"model {component}: noise_amplitude_mode='structured_scale' requires "
            "core_sigma_floor_spec (the kernel is the amplitude SHAPE)"
        )
    # `amplitude_epsilon` is the kernel_trainable bound; in this mode the head
    # correction does not exist, so a declared epsilon would be silently inert.
    if "amplitude_epsilon" in model_config:
        raise ValueError(
            f"model {component}: amplitude_epsilon is only read by "
            "noise_amplitude_mode='kernel_trainable'; structured_scale uses "
            "amplitude_scale_init/bounds instead. Remove the key or change the mode."
        )
    # The spec's own `scale` would be a SECOND multiplier in front of the
    # trainable one; keep exactly one calibration number in the model.
    if isinstance(spec, dict) and spec.get("scale") is not None:
        if float(spec["scale"]) != 1.0:
            raise ValueError(
                f"model {component}: core_sigma_floor_spec.scale="
                f"{spec['scale']!r} would multiply the trainable amplitude; "
                "structured_scale keeps the kernel floor at unit scale and puts "
                "the declared calibration in amplitude_scale_init"
            )
    if not bool(model_config.get("freeze_noise_amplitude", False)):
        raise ValueError(
            f"model {component}: noise_amplitude_mode='structured_scale' requires "
            "freeze_noise_amplitude: true. That flag means 'the kernel replaces the "
            "head's sigma'; the structured scale is the trainable amplitude in "
            "front of it. Leaving the head live would add a second, per-event "
            "amplitude and lose the mass-blind single-scale property."
        )
    raw_bins = spec.get("eta_bins") if isinstance(spec, dict) else None
    if not isinstance(raw_bins, (list, tuple)) or len(raw_bins) < 2:
        raise ValueError(
            f"model {component}: core_sigma_floor_spec.eta_bins must have at "
            "least two edges (the plan's per-|eta|-bin scale uses the same bins)"
        )
    eta_bins = [float(value) for value in raw_bins]
    n_bins = len(eta_bins) - 1
    scale_mode = str(model_config.get("amplitude_scale_mode", "global") or "global").lower()
    if scale_mode not in _AMPLITUDE_SCALE_MODES:
        raise ValueError(
            f"model {component}: amplitude_scale_mode must be one of "
            f"{_AMPLITUDE_SCALE_MODES}, got {scale_mode!r}"
        )
    raw_init = model_config.get("amplitude_scale_init", DEFAULT_AMPLITUDE_SCALE_INIT)
    if isinstance(raw_init, (list, tuple)):
        if scale_mode == "global":
            raise ValueError(
                f"model {component}: amplitude_scale_init must be a scalar in "
                "'global' mode"
            )
        init_values = [float(value) for value in raw_init]
        if len(init_values) != n_bins:
            raise ValueError(
                f"model {component}: amplitude_scale_init has {len(init_values)} "
                f"values but the kernel has {n_bins} |eta| bins"
            )
    else:
        scalar = float(raw_init)
        init_values = [scalar] * n_bins if scale_mode == "per_eta_bin" else scalar
    if not all(np.isfinite(v) and v > 0.0 for v in np.atleast_1d(init_values)):
        raise ValueError(
            f"model {component}: amplitude_scale_init must be finite and positive"
        )
    bounds = {}
    for name in ("amplitude_scale_min", "amplitude_scale_max"):
        raw = model_config.get(name)
        bounds[name] = None if raw is None else float(raw)
        if bounds[name] is not None and (
            not np.isfinite(bounds[name]) or bounds[name] <= 0.0
        ):
            raise ValueError(
                f"model {component}: {name} must be finite and positive, got {raw!r}"
            )
    if (
        bounds["amplitude_scale_min"] is not None
        and bounds["amplitude_scale_max"] is not None
        and bounds["amplitude_scale_max"] <= bounds["amplitude_scale_min"]
    ):
        raise ValueError(
            f"model {component}: amplitude_scale_max must exceed amplitude_scale_min"
        )
    low = bounds["amplitude_scale_min"]
    high = bounds["amplitude_scale_max"]
    for value in np.atleast_1d(init_values):
        if (low is not None and float(value) < low) or (
            high is not None and float(value) > high
        ):
            raise ValueError(
                f"model {component}: amplitude_scale_init {float(value)} is outside "
                f"the clamp [{low}, {high}]"
            )
    return {
        "mode": scale_mode,
        "eta_bins": eta_bins,
        "init": init_values,
        "min": low,
        "max": high,
    }


def _structured_scale_values(step, coordinates: torch.Tensor) -> torch.Tensor:
    """The (possibly clamped) amplitude scale for each coordinate, (N, 6) or scalar."""
    parameter = getattr(step, "amplitude_scale_parameter", None)
    if parameter is None:
        raise RuntimeError(
            "structured_scale step has no amplitude_scale parameter attached; "
            "build the model through JointDimuonAutoencoder"
        )
    values = parameter
    low = getattr(step, "amplitude_scale_min", None)
    high = getattr(step, "amplitude_scale_max", None)
    if low is not None or high is not None:
        values = torch.clamp(values, min=low, max=high)
    if values.numel() == 1:
        return values.reshape(())
    edges = torch.as_tensor(
        step.sigma_floor_spec["eta_bins"],
        dtype=coordinates.dtype,
        device=coordinates.device,
    )
    n_bins = int(values.numel())

    def bin_index(eta: torch.Tensor) -> torch.Tensor:
        return torch.clamp(
            torch.bucketize(eta.abs(), edges, right=False) - 1,
            min=0,
            max=n_bins - 1,
        )

    minus = values[bin_index(coordinates[:, 1])]
    plus = values[bin_index(coordinates[:, 4])]
    return torch.stack([minus, minus, minus, plus, plus, plus], dim=1)


def _structured_scale_sigma_floor(step, coordinates: torch.Tensor) -> torch.Tensor:
    """`kernel_floor(coordinates) * scale`, the only difference from the frozen path.

    Bound onto each decoder step of a structured-scale model. Everything else in
    `CylindricalFlowStep.forward` (tail ratio, the other coordinates, the noise
    multiliers) is untouched, so the reduced model is the shipped frozen-kernel
    map times one learned number.
    """
    floor = CylindricalFlowStep._sigma_floor(step, coordinates)
    scale = _structured_scale_values(step, coordinates)
    expanded = scale if scale.dim() else torch.full_like(floor, float(scale.detach()))
    step.last_amplitude_factor = expanded.detach()
    return floor * scale


def _attach_structured_amplitude(
    component_map, options: dict[str, Any], *, component: str
) -> nn.Parameter:
    """Register the scale parameter and point every flow step at it.

    One parameter tensor per MAP (shared across flow steps) or one entry per
    |eta| bin, so the decoder's whole amplitude freedom is 1 or n_bins numbers.
    """
    import types

    if options["mode"] == "global":
        initial = torch.tensor(float(options["init"]), dtype=torch.float32)
    else:
        initial = torch.as_tensor(
            [float(value) for value in options["init"]], dtype=torch.float32
        )
    parameter = nn.Parameter(initial, requires_grad=True)
    component_map.register_parameter("amplitude_scale", parameter)
    component_map.structured_scale_options = {
        "mode": options["mode"],
        "eta_bins": list(options["eta_bins"]),
        "min": options["min"],
        "max": options["max"],
    }
    for step in component_map.steps:
        step.noise_amplitude_mode = STRUCTURED_SCALE_MODE
        step.amplitude_scale_parameter = parameter
        step.amplitude_scale_min = options["min"]
        step.amplitude_scale_max = options["max"]
        step.amplitude_scale_mode = options["mode"]
        step._sigma_floor = types.MethodType(_structured_scale_sigma_floor, step)
    return parameter


def structured_scale_parameters(model) -> dict[str, nn.Parameter]:
    """Named amplitude-scale parameters attached to this model (empty when off)."""
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.endswith("amplitude_scale")
    }


def structured_scale_report(model) -> dict[str, Any]:
    """Per-map structured-amplitude readout for logs and history.json."""
    report: dict[str, Any] = {}
    for component in ("encoder", "decoder"):
        component_map = getattr(model, component, None)
        if component_map is None:
            continue
        parameter = getattr(component_map, "amplitude_scale", None)
        if parameter is None:
            continue
        options = getattr(component_map, "structured_scale_options", {}) or {}
        report[component] = {
            "mode": options.get("mode"),
            "values": [float(value) for value in parameter.detach().cpu().reshape(-1)],
            "min": options.get("min"),
            "max": options.get("max"),
            "num_parameters": int(parameter.numel()),
            "requires_grad": bool(parameter.requires_grad),
        }
    return report


def assert_structured_scale_contract(
    model, config: dict[str, Any], run_label: str = "<run>"
) -> dict[str, Any]:
    """Declared amplitude mode and attached scale parameters must agree.

    A structured-scale model without its scale (or a scale in a model that did not
    declare the mode) would be a silent change of what the response is, so both
    directions are hard errors. Returns the report for logging.
    """
    encoder_mode, decoder_mode = declared_amplitude_modes(config)
    attached = structured_scale_parameters(model)
    for component, mode in (("encoder", encoder_mode), ("decoder", decoder_mode)):
        has_scale = f"{component}.amplitude_scale" in attached
        if mode == STRUCTURED_SCALE_MODE and not has_scale:
            raise RuntimeError(
                f"{run_label} contract violation: {component} declares "
                "noise_amplitude_mode='structured_scale' but has no amplitude_scale "
                "parameter"
            )
        if mode != STRUCTURED_SCALE_MODE and has_scale:
            raise RuntimeError(
                f"{run_label} contract violation: {component} has an amplitude_scale "
                f"parameter but its resolved amplitude mode is {mode!r}"
            )
    if decoder_mode == STRUCTURED_SCALE_MODE:
        parameter = attached["decoder.amplitude_scale"]
        if not parameter.requires_grad:
            raise RuntimeError(
                f"{run_label} contract violation: the decoder's structured amplitude "
                "is not trainable; the mode exists to have exactly that one live "
                "parameter"
            )
        expected = (
            1
            if str(getattr(model.decoder, "structured_scale_options", {}).get("mode"))
            == "global"
            else len(
                getattr(model.decoder, "structured_scale_options", {}).get(
                    "eta_bins", []
                )
            )
            - 1
        )
        if expected > 0 and parameter.numel() != expected:
            raise RuntimeError(
                f"{run_label} contract violation: structured amplitude has "
                f"{parameter.numel()} values, expected {expected}"
            )
    return structured_scale_report(model)


class JointDimuonAutoencoder(nn.Module):
    """One encoder and one decoder shared by every configured mass region."""

    def __init__(
        self,
        x_stats: tuple[np.ndarray, np.ndarray],
        z_stats: tuple[np.ndarray, np.ndarray],
        condition_indices: tuple[int, ...],
        model_config: dict[str, Any],
        muon_mass: float,
        daughter_masses,
    ):
        super().__init__()
        encoder_config = _resolve_noise_overrides(model_config, "encoder")
        decoder_config = _resolve_noise_overrides(model_config, "decoder")
        # Resolved BEFORE the maps are built so a mis-declared amplitude mode
        # fails at construction, not silently twelve epochs in.
        self.encoder_structured_scale_options = _resolve_structured_scale_options(
            encoder_config, component="encoder"
        )
        self.decoder_structured_scale_options = _resolve_structured_scale_options(
            decoder_config, component="decoder"
        )
        self.encoder = JointResidualFlowMap(
            *x_stats,
            condition_indices,
            encoder_config,
            muon_mass,
            daughter_masses,
            mass_from_energy=False,
        )
        if self.encoder_structured_scale_options is not None:
            _attach_structured_amplitude(
                self.encoder,
                self.encoder_structured_scale_options,
                component="encoder",
            )
        self.decoder = JointResidualFlowMap(
            *z_stats,
            condition_indices,
            decoder_config,
            muon_mass,
            daughter_masses,
            mass_from_energy=True,
        )
        if self.decoder_structured_scale_options is not None:
            _attach_structured_amplitude(
                self.decoder,
                self.decoder_structured_scale_options,
                component="decoder",
            )

    def set_noise_multipliers(self, core: float, tail: float) -> None:
        """Set the same noise multipliers on both components.

        Kept as the back-compatible entry point: checkpoints written before
        2026-09-04 record a single pair of multipliers, and
        ``restore_joint_checkpoint`` still calls this.
        """
        self.set_component_noise_multipliers(
            encoder_core=core,
            encoder_tail=tail,
            decoder_core=core,
            decoder_tail=tail,
        )

    def set_component_noise_multipliers(
        self,
        *,
        encoder_core: float,
        encoder_tail: float,
        decoder_core: float,
        decoder_tail: float,
    ) -> None:
        """Set encoder and decoder noise independently.

        Sharing one schedule is physically backwards for a detector response:
        the DECODER adds resolution (it must be stochastic to smear a truth
        four-vector into a measured one), while the ENCODER removes it. With
        both deterministic -- which is what stage 1 does, multipliers 0/0 --
        the decoder has no noise source to re-add width, so the cycle
        reconstruction term forbids the encoder from discarding mass width:
        the physically correct map is unreachable, not merely unfound. That is
        the leading explanation for the narrow-prior A/B failure
        (memory.md section 7.2, open question 8), and splitting these two
        schedules is the experiment that tests it.
        """
        self.encoder.set_noise_multipliers(encoder_core, encoder_tail)
        self.decoder.set_noise_multipliers(decoder_core, decoder_tail)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encode(x)
        return encoded, self.decode(encoded)


def build_joint_autoencoder(
    model_config: dict[str, Any],
    region_arrays: dict[str, dict[str, np.ndarray]],
    muon_mass: float,
    daughter_masses,
) -> JointDimuonAutoencoder:
    masses = validate_daughter_masses(daughter_masses)
    indices = resolve_condition_indices(model_config.get("condition_features"))
    cap = model_config.get("condition_stats_max_events_per_region", 100000)
    x_stats = _balanced_condition_stats(
        {name: arrays["x_train"] for name, arrays in region_arrays.items()},
        daughter_masses=masses,
        mass_from_energy=False,
        indices=indices,
        max_events_per_region=cap,
    )
    z_stats = _balanced_condition_stats(
        {name: arrays["z_train"] for name, arrays in region_arrays.items()},
        daughter_masses=masses,
        mass_from_energy=True,
        indices=indices,
        max_events_per_region=cap,
    )
    model = JointDimuonAutoencoder(
        x_stats,
        z_stats,
        indices,
        model_config,
        muon_mass,
        masses,
    )
    # Structured amplitude with a LIVE neural mean map: the head's sigma rows are
    # unread (the kernel*scale supplies the amplitude), so remove them here. When
    # the mean map is stripped or structured, run_joint's freeze pass removes
    # them together with the then-unreachable trunk; doing it here as well would
    # pre-empt that pass's row layout. Keeping the two paths disjoint is the
    # reason this is not simply `_strip_unused_parameters`.
    if model.decoder_structured_scale_options is not None:
        mean_mode = str(model_config.get("mean_mode", "neural"))
        mean_removed = bool(model_config.get("disable_mean_map", False)) or mean_mode in {
            "structured",
            "structured_decoder_only",
            "structured_decoder_learned",
        }
        if not mean_removed:
            for step in model.decoder.steps:
                if not isinstance(step.head, nn.Identity) and not bool(
                    getattr(step.head, "_sigma_rows_stripped", False)
                ):
                    _strip_head_sigma_rows(step.head)
    return model


def freeze_mean_head(model: "JointDimuonAutoencoder") -> int:
    """Remove the mean rows of the flow heads outright, and what that makes dead.

    "Not wanted" is expressed by ABSENCE, not by a zero. Zeroing the weight row
    is what created the 2026-10-14 defect: `W[:6] = 0` makes
    `mean_raw = W[:6] @ hidden + b[:6]` an exact identity zero, so the trunk's
    output is read nowhere in the decode direction and the whole decoder trunk
    becomes unreachable. Because a zero weight is also indistinguishable from an
    untrained weight, this survived four arms while 406,016 decoder parameters
    received no gradient and the run still reported "830,536 trainable".

    Which heads is decided by ``model.mean_mode_all_components``:

    * ``False`` (default, the ``disable_mean_map`` arm): only the decoder's head
      is stripped, because there the encoder is the direction under study;
    * ``True`` (the ``mean_mode: structured`` arm): both heads, because a
      structured mean map replaces the learned one on both sides and the
      encoder's table is the negation of the decoder's, so the composition is the
      identity to first order.

    Setting ``model.mean_mode_all_components`` is done by ``run_joint`` right
    before this call, so the helper stays a pure function of the model.

    Returns the number of flow steps whose mean map was removed.
    """
    frozen = 0
    components = [model.decoder]
    if getattr(model, "mean_mode_all_components", False):
        components.append(model.encoder)
    for component in components:
        for step in component.steps:
            head = step.head
            # Idempotent: a head that is already gone (nn.Identity) or already
            # stripped needs no second removal. run_joint deliberately applies the
            # freeze both before its checkpoint restores and again afterwards, so
            # the function is called twice on the same model.
            if isinstance(head, torch.nn.Identity) or head_mean_rows_stripped(head):
                continue
            _strip_head_mean_rows(head)
            # Kept for the legacy checkpoints written while the rows were merely
            # zeroed: the trainer still reads this marker and zeroes their
            # gradients, which is harmless once the rows are gone.
            head._mean_rows_frozen = 6
            if not hasattr(model, "_frozen_mean_heads"):
                model._frozen_mean_heads = []
            if head not in model._frozen_mean_heads:
                model._frozen_mean_heads.append(head)
            frozen += 1

    # ------------------------------------------------------------------
    # The mean rows are REMOVED, not merely zeroed.
    #
    # Measured 2026-10-14 on the shipped MEANOFF checkpoint: zeroing
    # `weight[:6]` makes `mean_raw = W[:6] @ hidden + b[:6]` an exact identity
    # zero for every input, so `d mean_delta / d hidden` is exactly zero. When
    # `freeze_noise_amplitude` also replaces the sigma rows, nothing in the
    # decode direction reads the trunk at all. Result: 406,016 of the
    # decoder's 415,268 parameters received NO gradient, the remaining 9,252
    # were zeroed by `zero_frozen_mean_gradients`, and the run still reported
    # "830,536 trainable" and exited cleanly.
    #
    # The root cause is representing "not wanted" as a zero. A parameter that
    # cannot move must not exist, because a zero is indistinguishable from a
    # weight that merely has not moved yet - which is why this defect survived
    # four arms and eleven review passes. So the rows are dropped here and
    # never constructed again; `_strip_head_mean_rows` is the only path.
    # ------------------------------------------------------------------
    model.inactive_parameters = _strip_unused_parameters(model)
    return frozen


def _strip_head_mean_rows(head, rows: int = 6) -> None:
    """Delete the mean rows from a flow head, in place.

    ``head`` keeps rows ``[rows:]`` and is marked ``_mean_rows_stripped`` so
    ``CylindricalFlowStep.forward`` knows to skip the mean branch entirely
    rather than compute it from a shorter tensor.
    """
    weight = head.weight.detach()[rows:].clone()
    bias = head.bias.detach()[rows:].clone()
    del head.weight
    del head.bias
    head.weight = torch.nn.Parameter(weight)
    head.bias = torch.nn.Parameter(bias)
    head.out_features = int(head.weight.shape[0])
    head._mean_rows_stripped = int(rows)


def head_mean_rows_stripped(head) -> bool:
    """True when this head was built without mean rows."""
    return int(getattr(head, "_mean_rows_stripped", 0)) > 0


def _strip_unused_parameters(model) -> list[str]:
    """Delete parameters no gradient could ever reach, instead of zeroing them.

    Precise, not heuristic:

    * with the mean rows stripped, the trunk's output is read nowhere in the
      decode direction, so the whole decoder backbone goes;
    * with ``freeze_noise_amplitude`` the physics kernel replaces the sigma
      rows, so those rows go too.

    Only the decoder is touched. The encoder is a separate parameter set with
    no shared tensors (source-verified: 0 identical parameter objects between
    ``model.encoder`` and ``model.decoder``), so this cannot affect it.

    Returns the names that were removed.
    """
    removed: list[str] = []
    for step_index, step in enumerate(model.decoder.steps):
        amplitude_mode = str(getattr(step, "noise_amplitude_mode", "")).lower()
        trainable_amplitude = amplitude_mode == "kernel_trainable"
        # The kernel may supply the amplitude outright (nothing learned survives)
        # or merely the floor, with the head modulating it. Only the former makes
        # the sigma rows and the trunk unreachable. `structured_scale` keeps the
        # same "kernel supplies the amplitude" meaning (the frozen branch) and
        # only inserts a trainable scale in front of it, so it strips exactly like
        # the frozen arm; the head's per-event sigma rows are not used.
        noise_frozen = (
            bool(getattr(step, "freeze_noise_amplitude", False))
            and bool(getattr(step, "sigma_floor_spec", None))
            and not trainable_amplitude
        )
        # Idempotent on a second application (run_joint freezes before its
        # restores and again after them): an already-removed head is skipped
        # instead of stripped twice.
        head_present = not isinstance(step.head, torch.nn.Identity)
        if noise_frozen and head_present:
            _strip_head_sigma_rows(step.head)
            removed.append(f"decoder.steps.{step_index}.head.sigma_rows")
        # With no mean rows and a kernel-supplied noise amplitude, nothing in
        # the decode direction reads the trunk OR the head: both are removed.
        if head_present and head_mean_rows_stripped(step.head) and noise_frozen:
            if not isinstance(step.backbone, torch.nn.Identity):
                for name in list(dict(step.backbone.named_parameters())):
                    removed.append(f"decoder.steps.{step_index}.backbone.{name}")
                step.backbone = torch.nn.Identity()
                removed.append(f"decoder.steps.{step_index}.backbone")
            if getattr(step.head, "_sigma_rows_stripped", False):
                del step.head
                step.head = torch.nn.Identity()
                removed.append(f"decoder.steps.{step_index}.head")
        # Give the surviving head rows a non-zero start. Without this the
        # kernel_trainable mode would begin at an exact identity and could never
        # leave it (the 2026-10-14 defect in a new costume).
        if trainable_amplitude:
            step.sync_head_init()
    return removed


def _strip_head_sigma_rows(head) -> None:
    """Delete the sigma rows, whose value the physics kernel overwrites."""
    for name in ("weight", "bias"):
        parameter = getattr(head, name)
        keep = parameter.detach()[:6].clone()
        delattr(head, name)
        setattr(head, name, torch.nn.Parameter(keep))
    head.out_features = 6
    head._sigma_rows_stripped = True


def inactive_parameters(model) -> list[str]:
    """Names removed by the freeze contract (empty for a normal arm)."""
    return list(getattr(model, "inactive_parameters", []) or [])


def apply_declared_strips(model, config: dict) -> int:
    """Apply the freeze contract a checkpoint was TRAINED under, before restoring.

    Stripping the mean rows and the unreachable trunk changes the decoder's
    state_dict keys (2026-10-14). A model rebuilt from the config alone therefore
    has the full 18-row head and cannot accept a stripped checkpoint:

        RuntimeError: state dict mismatch: missing
        ['decoder.steps.0.head.weight', 'decoder.steps.0.head.bias', ...]

    ``run_joint`` files the freeze BEFORE its restores for exactly this reason, so
    every read-only loader has to do the same. Returns the number of heads
    stripped (0 for a normal arm, which is the common case).

    Accepts either a bare model config or a full resolved config; both are passed
    in around the codebase.
    """
    model_config = config.get("model", config) if isinstance(config, dict) else {}
    disable_mean_map = bool(model_config.get("disable_mean_map", False))
    mean_mode = str(model_config.get("mean_mode", "neural"))
    structured_mean = mean_mode in {"structured", "structured_decoder_only",
                                    "structured_decoder_learned"}
    if not (disable_mean_map or structured_mean):
        return 0
    model.mean_mode_all_components = mean_mode == "structured"
    return freeze_mean_head(model)


def trainable_parameter_count(model) -> int:
    """Parameters that can actually move, i.e. the honest headline number."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def assert_parameter_activity(model, context: str = "run") -> dict:
    """Fail if a parameter marked trainable received no gradient.

    This is the guard for the class of bug found on 2026-10-14, where 406,016
    decoder parameters were structurally unreachable while every log line and
    the config summary still said "830,536 trainable". A parameter with
    ``requires_grad=True`` and a permanently zero gradient is a defect: either
    the branch is dead (declare it via ``freeze_mean_head``) or the loss stopped
    reaching it (a real bug worth stopping the run for).

    Returns the activity report; raises ``RuntimeError`` when a trainable
    parameter has no gradient at all.
    """
    dead: list[str] = []
    live = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0:
            dead.append(name)
        else:
            live += 1
    report = {
        "context": context,
        "trainable_parameters": trainable_parameter_count(model),
        "tensors_with_gradient": live,
        "inactive_parameters": inactive_parameters(model),
        "dead_trainable_tensors": dead,
    }
    if dead:
        raise RuntimeError(
            f"[{context}] {len(dead)} parameter tensor(s) are marked trainable but "
            f"received no gradient; the first few are {dead[:5]}. Either the branch "
            "is unreachable (freeze it and declare it) or the loss stopped reaching "
            "these weights."
        )
    return report


def frozen_mean_heads(model) -> list:
    """Heads in the freeze contract (empty for a normal arm)."""
    return list(getattr(model, "_frozen_mean_heads", []) or [])


def zero_frozen_mean_gradients(model) -> int:
    """Zero the mean-row gradients of every frozen head, before the step.

    Only needed for a head that still HAS a mean row. A head stripped by
    ``freeze_mean_head`` has none, so this is a no-op for it - the row cannot
    accumulate a gradient because it does not exist.

    Why the zeroing lives here and not in a ``Tensor.register_hook``: a hook on a
    leaf parameter receives a *copy* of the gradient stream, and an in-place write
    inside it does not reach ``parameter.grad`` (measured: the hook and
    ``parameter.grad`` do not share storage). Mutating ``parameter.grad``
    directly after the backward pass is the only form that actually holds.
    """
    zeroed = 0
    for head in frozen_mean_heads(model):
        rows = int(getattr(head, "_mean_rows_frozen", 0))
        if not rows or head_mean_rows_stripped(head):
            continue
        if head.weight.grad is not None:
            head.weight.grad[:rows] = 0.0
            zeroed += 1
        if head.bias.grad is not None:
            head.bias.grad[:rows] = 0.0
            zeroed += 1
    return zeroed


def mean_map_is_frozen(model: "JointDimuonAutoencoder") -> bool:
    """True when the decoder has no usable learned mean map.

    Either the mean rows were removed outright (the current representation of
    "not wanted") or they are present and exactly zero (a checkpoint written
    before 2026-10-14, which is still loadable).
    """
    for step in model.decoder.steps:
        head = step.head
        if isinstance(head, torch.nn.Identity):
            continue
        if head_mean_rows_stripped(head):
            continue
        if bool(head.weight[:6].abs().max().item()) > 0.0:
            return False
        if bool(head.bias[:6].abs().max().item()) > 0.0:
            return False
    return True


def assert_mean_map_frozen_contract(model, config: dict, run_label: str = "<run>") -> None:
    """Keep ``model.disable_mean_map`` and the actual weights in agreement.

    Two ways to remove the learned mean map are supported and both must be
    declared: ``model.disable_mean_map`` (the head is pinned to zero, the noise
    kernel is the whole response) and ``model.mean_mode: structured`` (the head's
    mean rows are ignored and a fixed fitted table is the mean map). A model with
    a zeroed head and neither declaration is a silent change and is rejected.
    """
    disabled = bool(config.get("model", {}).get("disable_mean_map", False))
    mean_mode = str(config.get("model", {}).get("mean_mode", "neural"))
    structured = mean_mode in {"structured", "structured_decoder_only",
                              "structured_decoder_learned"}
    frozen = mean_map_is_frozen(model)
    if (disabled or structured) and not frozen:
        raise RuntimeError(
            f"{run_label} contract violation: disable_mean_map/mean_mode is declared but "
            "the decoder mean rows are not zero"
        )
    if not (disabled or structured) and frozen:
        raise RuntimeError(
            f"{run_label} contract violation: the decoder mean map is frozen but neither "
            "model.disable_mean_map nor a structured mean_mode is declared"
        )
    if structured:
        if any(step.mean_mode not in {"structured", "structured_decoder_only",
                                      "structured_decoder_learned"}
               for step in model.decoder.steps):
            raise RuntimeError(
                f"{run_label} contract violation: mean_mode is structured but the decoder "
                "still uses the neural mean"
            )
    if mean_mode == "structured":
        # Only the full structured mode requires the encoder's mean to be pinned;
        # in structured_decoder_only the encoder keeps its learned mean, which is
        # the arm that actually trains (measured: hard-wiring the encoder's mean
        # to the decoder's negation leaves the encoder unable to fit the prior -
        # jpsi_z stuck at 4.25 against 1.69 for the free encoder).
        if any(step.mean_mode != "structured" for step in model.encoder.steps):
            raise RuntimeError(
                f"{run_label} contract violation: mean_mode 'structured' requires the encoder "
                "to be structured too; use 'structured_decoder_only' to leave it learned"
            )
        if not all(
            head in getattr(model, "_frozen_mean_heads", [])
            for head in [step.head for step in model.encoder.steps]
        ):
            raise RuntimeError(
                f"{run_label} contract violation: mean_mode 'structured' requires the encoder "
                "mean rows to be frozen"
            )
