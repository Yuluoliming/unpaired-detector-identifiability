"""Balanced multi-region trainer for the ``cms_Joint`` run series."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cms_training import make_stage_loss_config

try:
    from .joint_metrics import (
        current_noise_multipliers,
        evaluate_region,
        noise_budget_metrics,
        resolve_noise_multipliers,
        score_joint_metrics,
        set_noise_multipliers,
    )
except ImportError:  # scripts_joint/ added directly to sys.path
    from joint_metrics import (
        current_noise_multipliers,
        evaluate_region,
        noise_budget_metrics,
        resolve_noise_multipliers,
        score_joint_metrics,
        set_noise_multipliers,
    )
try:
    from .joint_discriminator import ConditionalDiscriminatorTrainer
except ImportError:  # scripts_joint/ added directly to sys.path
    from joint_discriminator import ConditionalDiscriminatorTrainer
try:
    from .width_anchor import WidthAnchor
except ImportError:  # scripts_joint/ added directly to sys.path
    from width_anchor import WidthAnchor
try:
    from .joint_anchor import MeanMapAnchor
except ImportError:  # scripts_joint/ added directly to sys.path
    from joint_anchor import MeanMapAnchor
try:
    from .joint_model import (
        assert_parameter_activity,
        structured_scale_report,
        zero_frozen_mean_gradients,
    )
except ImportError:  # scripts_joint/ added directly to sys.path
    from joint_model import (
        assert_parameter_activity,
        structured_scale_report,
        zero_frozen_mean_gradients,
    )
try:
    from .noise_layout import read_sigma
except ImportError:  # scripts_joint/ added directly to sys.path
    from noise_layout import read_sigma
try:
    from .joint_train_utils import (
        _as_float,
        _build_optimizer,
        _build_scheduler,
        _coverage_batches,
        _expand_indices,
        _first,
        _full_pass_batches,
        _full_pass_step_count,
        _region_weights,
        _sample_batch,
        _scheduled_value,
        _set_trainable,
    )
except ImportError:  # scripts_joint/ added directly to sys.path
    from joint_train_utils import (
        _as_float,
        _build_optimizer,
        _build_scheduler,
        _coverage_batches,
        _expand_indices,
        _first,
        _full_pass_batches,
        _full_pass_step_count,
        _region_weights,
        _sample_batch,
        _scheduled_value,
        _set_trainable,
    )


def _accumulate_scalar(sums: dict[str, Any], key: str, value: Any) -> None:
    """Add one scalar to a running total without a device synchronisation.

    The epoch loop used to call ``_as_float`` on every loss component of every
    region on every optimizer step. Each of those is a separate GPU->CPU copy,
    and because the scalars are read out one at a time the device stalls once
    per component (~14 times per update with two regions). Here a tensor value
    is detached and added on the device; the whole dictionary is converted to
    Python floats once, after the last step. The arithmetic and the reported
    numbers are unchanged - only the moment of the host read moves.
    """
    if not isinstance(value, torch.Tensor):
        sums[key] = sums.get(key, 0.0) + float(value)
        return
    tensor = value.detach()
    current = sums.get(key)
    sums[key] = tensor if current is None else current + tensor


def _new_ema_state(model) -> dict[str, torch.Tensor]:
    """Full state_dict shadow for per-step weight averaging."""
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _update_ema_state(model, ema_state: dict[str, torch.Tensor], decay: float) -> None:
    """One per-step EMA update. Float tensors average; integer buffers copy."""
    decay = float(decay)
    if not 0.0 <= decay < 1.0:
        raise ValueError("ema_decay must be in [0, 1)")
    with torch.no_grad():
        for key, value in model.state_dict().items():
            shadow = ema_state.get(key)
            if shadow is None:
                ema_state[key] = value.detach().clone()
            elif value.is_floating_point():
                shadow.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                shadow.copy_(value)


def _load_state(model, state: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Load weights, tolerating two documented legacy differences.

    Allowed, and reported in the returned summary rather than swallowed:

    * ``tail_sigma_floors`` was added on 2026-09-23 and is absent from every
      checkpoint written before then; a config that enables the floor keeps it
      from the config.
    * ``freeze_mean_head`` REMOVES the mean rows and the dead trunk from the
      decoder instead of zeroing them (2026-10-14), so a checkpoint written when
      the head still had 18 rows no longer matches a stripped model. Those keys
      are dropped - the rows they carry are exactly the ones the model declared
      unwanted - and counted in ``dropped``.

    Any other missing or unexpected key is still a hard error: silently loading a
    partially-matching model is the defect this station exists to prevent.
    """
    target = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    dropped: list[str] = []
    for key, value in state.items():
        if key in target and tuple(target[key].shape) == tuple(value.shape):
            filtered[key] = value
        else:
            dropped.append(key)
    incompatible = model.load_state_dict(filtered, strict=False)
    allowed_missing = {
        key
        for key in incompatible.missing_keys
        if key.split(".")[-1] == "tail_sigma_floors"
    }
    failed_missing = [
        key for key in incompatible.missing_keys if key not in allowed_missing
    ]
    # A dropped key is only acceptable when the model deliberately removed it.
    tolerated_drops = {
        key for key in dropped
        if key.startswith("decoder.") and (
            key.endswith(("head.weight", "head.bias")) or ".backbone." in key
        )
    }
    unexpected_drops = [key for key in dropped if key not in tolerated_drops]
    if failed_missing or unexpected_drops:
        raise RuntimeError(
            "state dict mismatch: missing "
            f"{failed_missing} unexpected {unexpected_drops}"
        )
    return {
        "restored": len(filtered),
        "dropped": len(tolerated_drops),
        "dropped_keys": sorted(tolerated_drops),
        "missing_allowed": sorted(allowed_missing),
    }


_CYCLE_DECODER_NOISE_CHOICES = ("native", "zero")


def _resolve_cycle_decoder_noise(config: dict[str, Any], stage: dict[str, Any]) -> str:
    """Read the A1 switch: does the cycle see the decoder's noise or not?

    ``native`` (default) is the historical behaviour. ``zero`` computes
    ``x_reco`` with the decoder's injected noise switched off, so the
    reconstruction term constrains the deterministic map only and stops
    penalising the stochastic channel (the A1 hypothesis in
    docs/project_tree.md).
    """
    value = stage.get("cycle_decoder_noise", config.get("cycle_decoder_noise", "native"))
    mode = str(value).lower()
    if mode not in _CYCLE_DECODER_NOISE_CHOICES:
        raise ValueError(
            f"cycle_decoder_noise must be one of {_CYCLE_DECODER_NOISE_CHOICES}, "
            f"got {value!r}"
        )
    return mode


def _decode_cycle(model, z_encoded: torch.Tensor, mode: str) -> torch.Tensor:
    """Decode the encoded batch for the cycle term under an explicit noise policy."""
    if mode == "native":
        return _first(model.decode(z_encoded))
    if mode == "zero":
        previous = current_noise_multipliers(model)
        zeroed = dict(previous)
        zeroed["decoder_core"] = 0.0
        zeroed["decoder_tail"] = 0.0
        set_noise_multipliers(model, zeroed)
        try:
            return _first(model.decode(z_encoded))
        finally:
            set_noise_multipliers(model, previous)
    raise ValueError(f"unknown cycle decoder noise mode {mode!r}")


_Z_CYCLE_NOISE_CHOICES = ("native", "zero")


def _resolve_z_cycle_noise(config: dict[str, Any], stage: dict[str, Any]) -> str:
    """Read the D3 switch: which noise the z-space cycle sees.

    "native" (default) evaluates encode(decode(z)) at the model own operating
    point, so the term is a denoising consistency condition whose fixed point is
    the unfolding encoder. "zero" scores the deterministic composition only.
    """
    value = stage.get("z_cycle_noise", config.get("z_cycle_noise", "native"))
    mode = str(value).lower()
    if mode not in _Z_CYCLE_NOISE_CHOICES:
        raise ValueError(
            f"z_cycle_noise must be one of {_Z_CYCLE_NOISE_CHOICES}, got {value!r}"
        )
    return mode


def _z_cycle_roundtrip(model, z: torch.Tensor, mode: str) -> torch.Tensor:
    """encode(decode(z)) for the D3 term under an explicit noise policy."""
    if mode == "native":
        return _first(model.encode(_first(model.decode(z))))
    if mode == "zero":
        previous = current_noise_multipliers(model)
        zeroed = dict(previous)
        zeroed["encoder_core"] = 0.0
        zeroed["encoder_tail"] = 0.0
        zeroed["decoder_core"] = 0.0
        zeroed["decoder_tail"] = 0.0
        set_noise_multipliers(model, zeroed)
        try:
            return _first(model.encode(_first(model.decode(z))))
        finally:
            set_noise_multipliers(model, previous)
    raise ValueError(f"unknown z cycle noise mode {mode!r}")


# ---------------------------------------------------------------------------
# Paired calibration term (2026-10-18, plan A2)
# ---------------------------------------------------------------------------
#
# The known-K information programme (docs/known_k_information_2026-10-17.md
# sections 6.6-6.7; memory.md section 1.74) established that the unpaired
# marginal objective cannot identify the response amplitude. Q5 showed the
# forward width is fixable with ~1000 paired events; Q7/Q8 showed the recipe is
# "keep the full objective, add a paired reconstruction term, and start the
# amplitude at the declared calibration". This is the config-gated CMS-side
# implementation of the paired term.
#
# The term is OFF unless `paired_calibration.enabled` is true, and when off it is
# inert and zero-cost: no file is opened, no random numbers are drawn, and no
# key is added to history.json, so every earlier config is bit-identical.
#
# Two forms are implemented:
#
#   * ``lognormal_logpt`` (default; the scientific form). The bench readout is
#     ``z = (Delta log pT + sigma^2/2) / sigma`` with ``sigma`` the declared
#     per-muon resolution (Q5/Q7). The NLL therefore is
#         mean_muons [ (Delta log pT + sigma^2/2)^2 / (2 sigma^2) + log sigma ]
#     with ``Delta log pT = log pT(reco x) - log pT(decoder mean output)`` and
#     ``sigma`` read from the model's own injected core amplitude through
#     ``noise_layout.read_sigma`` (the single implementation of the head
#     layout), so the likelihood and the forward pass cannot drift apart. This
#     is what identifies the amplitude: MSE alone does not.
#   * ``mse`` (MACHINERY / DATA-PATH TEST ONLY). ``MSE(decoded, reco)`` in the
#     loss family's own standardised x-space. For a stochastic decoder
#     ``E[MSE] = bias^2 + Var(injected noise) + cross``, so its amplitude
#     gradient is positive and pulls the amplitude DOWN: it does not identify
#     sigma. It exists to exercise the data path and the config plumbing.
#
# The calibration file is external data: a DECLARED DELPHES SURROGATE until a
# CMS-simulation paired sample exists. Its README forbids using it to set the
# CMS amplitude, so the paired arm is a machinery/end-to-end demonstration and
# the config headers say so.

_PAIRED_CALIBRATION_KEYS = frozenset(
    {
        "enabled",
        "path",
        "weight",
        "n_events",
        "batch",
        "space",
        "form",
        "groups",
        "region",
        "split",
        "matched_only",
    }
)
_PAIRED_CALIBRATION_FORMS = ("lognormal_logpt", "mse")
_PAIRED_CALIBRATION_SPACES = ("standardized",)
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_paired_path(config: dict[str, Any], raw: Any) -> Path:
    """Resolve a paired-calibration path relative to the repo root."""
    candidate = Path(str(raw)).expanduser()
    if candidate.is_absolute():
        return candidate
    paths = config.get("paths") or {}
    repo_root = Path(str(paths.get("repo_root") or _REPO_ROOT)).expanduser()
    return (repo_root / candidate).resolve()


def _paired_calibration_config(
    config: dict[str, Any], *, log=print
) -> dict[str, Any]:
    """Normalise and validate the ``paired_calibration`` block.

    Returns ``{"enabled": False}`` when absent or disabled. Declared-but-inert
    settings under a disabled block are reported loudly, never silently ignored.
    """
    block = config.get("paired_calibration")
    if block is None:
        return {"enabled": False}
    if not isinstance(block, dict):
        raise ValueError("paired_calibration must be a mapping")
    unknown = sorted(set(block) - _PAIRED_CALIBRATION_KEYS)
    if unknown:
        raise ValueError(
            f"paired_calibration has unsupported keys {unknown}; allowed: "
            f"{sorted(_PAIRED_CALIBRATION_KEYS)}"
        )
    if not bool(block.get("enabled", False)):
        inert = sorted(key for key in block if key != "enabled")
        if inert:
            log(
                "[paired-calibration] WARNING: enabled=false, so the declared "
                f"settings {inert} have NO effect on this run."
            )
        return {"enabled": False}
    normalized: dict[str, Any] = {
        "enabled": True,
        "path": block.get("path"),
        "weight": float(block.get("weight", 1.0)),
        "n_events": block.get("n_events"),
        "batch": int(block.get("batch", 256)),
        "space": str(block.get("space", "standardized") or "standardized").lower(),
        "form": str(block.get("form", "lognormal_logpt") or "lognormal_logpt").lower(),
        "groups": block.get("groups"),
        "region": block.get("region"),
        "split": block.get("split", 0),
        "matched_only": bool(block.get("matched_only", True)),
    }
    if not normalized["path"]:
        raise ValueError(
            "paired_calibration.enabled is true but paired_calibration.path is unset"
        )
    if normalized["form"] not in _PAIRED_CALIBRATION_FORMS:
        raise ValueError(
            f"paired_calibration.form must be one of {_PAIRED_CALIBRATION_FORMS}, "
            f"got {normalized['form']!r}"
        )
    if normalized["space"] not in _PAIRED_CALIBRATION_SPACES:
        raise ValueError(
            f"paired_calibration.space must be one of {_PAIRED_CALIBRATION_SPACES}, "
            f"got {normalized['space']!r}"
        )
    weight = normalized["weight"]
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError(
            f"paired_calibration.weight must be finite and positive, got {weight!r}"
        )
    if normalized["batch"] < 2:
        raise ValueError("paired_calibration.batch must be at least 2")
    if normalized["n_events"] is not None:
        normalized["n_events"] = int(normalized["n_events"])
        if normalized["n_events"] < 2:
            raise ValueError("paired_calibration.n_events must be at least 2")
    if normalized["groups"] is not None:
        groups = normalized["groups"]
        if isinstance(groups, str) or not isinstance(groups, (list, tuple)):
            raise ValueError("paired_calibration.groups must be a list of group names")
        normalized["groups"] = [str(group) for group in groups]
    if normalized["region"] is not None:
        normalized["region"] = str(normalized["region"])
    if normalized["split"] is not None:
        normalized["split"] = int(normalized["split"])
    return normalized


def _flatten_pair_dataset(name: str, values: Any) -> np.ndarray:
    """(N,2,4) -> (N,8) with mu- first; pass (N,8) through; reject anything else."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 3 and array.shape[1:] == (2, 4):
        array = array.reshape(array.shape[0], 8)
    elif array.ndim != 2 or array.shape[1] != 8:
        raise ValueError(
            f"paired dataset {name!r} must have shape (N, 2, 4) or (N, 8) with "
            f"mu- first; got {array.shape}"
        )
    if array.shape[0] < 2:
        raise ValueError(f"paired dataset {name!r} has fewer than two rows")
    return array


def _read_paired_group(
    group,
    *,
    split: int | None,
    matched_only: bool,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """One row-aligned (truth, reco) block, filtered to matched training pairs."""
    truth_raw = np.asarray(group["truth"][:], dtype=np.float32)
    reco_raw = np.asarray(group["reco"][:], dtype=np.float32)
    if truth_raw.shape[0] != reco_raw.shape[0]:
        raise ValueError(
            f"paired group {name!r}: truth has {truth_raw.shape[0]} rows and reco "
            f"has {reco_raw.shape[0]}; a paired file needs one reco per truth"
        )
    mask = np.ones(int(truth_raw.shape[0]), dtype=bool)
    if matched_only and "match_status" in group:
        status = np.asarray(group["match_status"][:]).reshape(-1)
        if status.shape[0] != mask.shape[0]:
            raise ValueError(
                f"paired group {name!r}: match_status has {status.shape[0]} rows, "
                f"truth has {mask.shape[0]}"
            )
        mask &= status == 0
    if split is not None and "split" in group:
        split_values = np.asarray(group["split"][:]).reshape(-1)
        if split_values.shape[0] != mask.shape[0]:
            raise ValueError(
                f"paired group {name!r}: split has {split_values.shape[0]} rows, "
                f"truth has {mask.shape[0]}"
            )
        mask &= split_values == int(split)
    truth = _flatten_pair_dataset("truth", truth_raw)[mask]
    reco = _flatten_pair_dataset("reco", reco_raw)[mask]
    if truth.shape[0] < 2:
        raise ValueError(
            f"paired group {name!r}: only {truth.shape[0]} paired event(s) survive "
            f"(matched_only={matched_only}, split={split}); need at least two"
        )
    for label, array in (("truth", truth), ("reco", reco)):
        if not np.isfinite(array).all():
            raise ValueError(
                f"paired group {name!r}: {label} contains non-finite values after "
                "filtering; matched pairs must be finite"
            )
    return truth, reco


def load_paired_calibration_pairs(
    path: Path,
    region_names: list[str],
    *,
    groups: list[str] | None = None,
    region: str | None = None,
    split: int | None = 0,
    matched_only: bool = True,
    log=print,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read a paired-calibration HDF5 into ``{region: (truth, reco)}`` blocks.

    Supported layouts (all row-aligned pairs, mu- first, shape (N,2,4) or (N,8)):

    * root datasets ``truth`` / ``reco``;
    * ``/sample`` group holding ``truth`` / ``reco`` datasets;
    * one group per sample (e.g. ``/jpsi/truth`` + ``/jpsi/reco``), which is the
      layout of the 2026-10-18 Delphes calibration file. When ``match_status``
      and ``split`` datasets exist they are filtered to ``match_status == 0``
      and ``split == 0`` (the documented calibration-pair selection).

    Only training regions can be consumed. A group named in ``groups`` that is
    not a training region is a hard error: a config typo must not leak a held-out
    sample (Upsilon) into the training objective.
    """
    import h5py

    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"paired calibration file not found: {path}")
    region_names = [str(name) for name in region_names]

    def is_pair_group(obj) -> bool:
        return (
            isinstance(obj, h5py.Group)
            and isinstance(obj.get("truth"), h5py.Dataset)
            and isinstance(obj.get("reco"), h5py.Dataset)
        )

    with h5py.File(path, "r") as handle:
        root_flat = is_pair_group(handle)
        # `/sample` is a layout name, not a sample: never treat it as a per-sample
        # group when it holds the flat truth/reco pair.
        grouped = {
            str(key): handle[key]
            for key in handle.keys()
            if str(key) != "sample" and is_pair_group(handle[key])
        }
        sample_flat = (
            handle["sample"]
            if isinstance(handle.get("sample"), h5py.Group)
            and is_pair_group(handle["sample"])
            else None
        )
        if grouped:
            available = sorted(grouped)
            if groups is not None:
                missing = [name for name in groups if name not in grouped]
                if missing:
                    raise KeyError(
                        f"{path} has no paired group(s) {missing}; available: "
                        f"{available}"
                    )
                selected = list(groups)
            else:
                selected = [name for name in available if name in region_names]
                if not selected:
                    raise ValueError(
                        f"{path} has paired groups {available} but none matches the "
                        f"training regions {region_names}; set paired_calibration.groups"
                    )
                skipped = [name for name in available if name not in selected]
                if skipped:
                    log(
                        f"[paired-calibration] not consuming group(s) {skipped}: not "
                        "training regions (a held-out sample such as Upsilon must "
                        "stay out of the training objective)"
                    )
            pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for name in selected:
                if name not in region_names:
                    raise ValueError(
                        f"paired_calibration.groups includes {name!r}, which is not "
                        f"a training region ({region_names}); a held-out sample must "
                        "not enter the training objective"
                    )
                truth, reco = _read_paired_group(
                    grouped[name], split=split, matched_only=matched_only, name=name
                )
                pools[name] = (truth, reco)
                log(
                    f"[paired-calibration] {name}: {truth.shape[0]} paired events "
                    f"(matched_only={matched_only}, split={split})"
                )
            return pools
        if root_flat:
            node, layout = handle, "root"
        elif sample_flat is not None:
            node, layout = sample_flat, "/sample"
        else:
            raise RuntimeError(
                f"{path} contains no paired truth/reco data; root keys "
                f"{sorted(handle.keys())}. Expected root or /sample truth+reco "
                "datasets, or one group per sample"
            )
        if groups is not None:
            raise ValueError(
                f"{path} has a single flat pair pool ({layout}); "
                "paired_calibration.groups requires the per-sample group layout"
            )
        target = region
        if target is None:
            if len(region_names) == 1:
                target = region_names[0]
            else:
                raise ValueError(
                    f"{path} has a single flat pair pool ({layout}); set "
                    f"paired_calibration.region to one of {region_names} so the "
                    "standardised x-space is defined, or write the file with "
                    "per-region groups"
                )
        if target not in region_names:
            raise ValueError(
                f"paired_calibration.region={target!r} is not a training region "
                f"{region_names}"
            )
        truth, reco = _read_paired_group(
            node, split=split, matched_only=matched_only, name=f"{path.name}:{layout}"
        )
        log(
            f"[paired-calibration] {target}: {truth.shape[0]} paired events from "
            f"the flat pool ({layout})"
        )
        return {target: (truth, reco)}


def validate_paired_calibration_config(
    config: dict[str, Any],
    *,
    allow_missing_path: bool = False,
    region_order: list[str] | None = None,
    log=print,
) -> dict[str, Any]:
    """Validate the paired-calibration declaration and, if present, the file.

    ``allow_missing_path`` exists for ``--dry-run`` only, so preflight can run
    before the calibration file has been produced: a missing file is reported
    loudly and the check is skipped. A present file is always validated fully,
    and a real training run always hard-errors on a missing one.
    """
    # A typo in the block name would be silently inert in a permissive merge, so
    # name any top-level key that looks like it was meant to reach this feature.
    # Checked even when the block is disabled/absent: that is exactly the case a
    # misspelt block produces.
    suspicious = sorted(
        str(key)
        for key in config
        if str(key) != "paired_calibration"
        and ("paired" in str(key).lower() or "amplitude" in str(key).lower())
    )
    if suspicious:
        log(
            f"[config] WARNING: top-level key(s) {suspicious} look like "
            "paired-calibration/amplitude settings but are NOT read. The paired "
            "block is `paired_calibration`; the amplitude knobs live under "
            "`model.decoder_noise_overrides`."
        )
    normalized = _paired_calibration_config(config, log=log)
    if not normalized.get("enabled"):
        return normalized
    path = _resolve_paired_path(config, normalized["path"])
    normalized["resolved_path"] = str(path)
    region_names = [
        str(name)
        for name in (
            region_order if region_order is not None else (config.get("region_order") or [])
        )
    ]
    if not path.exists():
        message = f"[paired-calibration] {path} does not exist"
        if allow_missing_path:
            log(
                message + "; DRY-RUN continues and SKIPS this check. A real "
                "training run hard-errors until the file exists."
            )
            normalized["status"] = "missing_allowed_in_dry_run"
            return normalized
        raise FileNotFoundError(
            message + " but paired_calibration.enabled is true"
        )
    pools = load_paired_calibration_pairs(
        path,
        region_names,
        groups=normalized["groups"],
        region=normalized["region"],
        split=normalized["split"],
        matched_only=normalized["matched_only"],
        log=log,
    )
    total = sum(int(truth.shape[0]) for truth, _reco in pools.values())
    if total < 2:
        raise ValueError(
            f"paired_calibration: only {total} pair(s) available after filtering"
        )
    cap = normalized["n_events"]
    normalized["status"] = "validated"
    normalized["regions"] = {
        str(name): int(pair[0].shape[0]) for name, pair in sorted(pools.items())
    }
    normalized["total_pairs"] = int(total)
    normalized["used_pairs"] = int(total if cap is None else min(int(cap), total))
    log(
        f"[paired-calibration] validated {path.name}: "
        + ", ".join(
            f"{name} {count}" for name, count in normalized["regions"].items()
        )
        + f"; form={normalized['form']}, batch={normalized['batch']}, "
        f"n_events={cap}, weight={normalized['weight']}"
    )
    return normalized


def _deterministic_decode(model, values: torch.Tensor) -> torch.Tensor:
    """The decoder's MEAN output: decoder noise multipliers forced to zero."""
    previous = current_noise_multipliers(model)
    quiet = dict(previous)
    quiet["decoder_core"] = 0.0
    quiet["decoder_tail"] = 0.0
    set_noise_multipliers(model, quiet)
    try:
        return _first(model.decode(values))
    finally:
        set_noise_multipliers(model, previous)


def injected_per_muon_sigma(model, *, coordinates: torch.Tensor | None = None) -> torch.Tensor:
    """(N, 2) per-muon log-pT core sigma the decoder currently injects.

    Both flow steps are combined in quadrature, and the step's current
    ``core_noise_multiplier`` is applied exactly as the forward pass does. The
    per-coordinate sigma is read through ``noise_layout.read_sigma`` so the head
    layout and the strip flags have one implementation.

    ``coordinates=None`` uses the coordinates each step cached during its most
    recent forward pass (which is why this must be called AFTER the decode).
    """
    per_step: list[torch.Tensor] = []
    for index, step in enumerate(model.decoder.steps):
        coords = coordinates if coordinates is not None else getattr(
            step, "last_coordinates", None
        )
        condition = getattr(step, "last_condition", None)
        if coords is None or condition is None:
            raise RuntimeError(
                "injected_per_muon_sigma needs the batch the decoder just saw: "
                f"decoder step {index} has no cached last_coordinates/last_condition"
            )
        sigma = read_sigma(step, coords, condition)
        per_step.append(sigma[:, [0, 3]] * float(step.core_noise_multiplier))
    if not per_step:
        raise RuntimeError("the decoder has no flow steps")
    total = per_step[0] * per_step[0]
    for value in per_step[1:]:
        total = total + value * value
    return torch.sqrt(total + 1e-12)


def per_muon_log_pt(values: torch.Tensor) -> torch.Tensor:
    """(N, 2) log pT of the two muons, mu- first."""
    minus = torch.log(torch.sqrt(values[:, 0] ** 2 + values[:, 1] ** 2 + 1e-12))
    plus = torch.log(torch.sqrt(values[:, 4] ** 2 + values[:, 5] ** 2 + 1e-12))
    return torch.stack([minus, plus], dim=1)


def lognormal_logpt_nll(
    delta_log_pt: torch.Tensor, sigma: torch.Tensor, *, epsilon: float = 1e-8
) -> torch.Tensor:
    """Bench-mirroring paired lognormal NLL on per-muon log-pT.

    ``delta_log_pt = log pT(reco) - log pT(decoder mean)`` and ``sigma`` the
    model's injected per-muon core amplitude. The bench convention (Q5/Q7) is
    ``Delta log pT ~ Normal(-sigma^2/2, sigma^2)``, hence the mean shift::

        mean [ (delta + sigma^2/2)^2 / (2 sigma^2) + log sigma ]
    """
    if delta_log_pt.shape != sigma.shape:
        raise ValueError(
            f"lognormal NLL needs matching delta/sigma shapes, got "
            f"{tuple(delta_log_pt.shape)} vs {tuple(sigma.shape)}"
        )
    sigma = torch.clamp(sigma, min=float(epsilon))
    shifted = delta_log_pt + 0.5 * sigma * sigma
    return torch.mean(shifted * shifted / (2.0 * sigma * sigma) + torch.log(sigma))


class PairedCalibration:
    """A paired calibration sample plus the config-gated reconstruction term.

    The sample is stored as numpy on the host and one minibatch is moved to the
    device per optimizer step. Sampling is drawn from the epoch-seeded generator
    the training loop already owns, so a run is reproducible from its seed.
    """

    def __init__(
        self,
        pools: dict[str, tuple[np.ndarray, np.ndarray]],
        *,
        batch: int,
        weight: float,
        form: str,
        space: str,
        region_order: list[str],
        seed: int = 0,
    ):
        ordered = [str(name) for name in region_order if name in pools]
        if not ordered:
            raise ValueError("PairedCalibration needs at least one training region")
        truth_blocks = []
        reco_blocks = []
        codes = []
        self.pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for index, name in enumerate(ordered):
            truth = np.ascontiguousarray(np.asarray(pools[name][0], dtype=np.float32))
            reco = np.ascontiguousarray(np.asarray(pools[name][1], dtype=np.float32))
            if truth.shape != reco.shape:
                raise ValueError(
                    f"paired region {name!r}: truth {truth.shape} and reco "
                    f"{reco.shape} must match"
                )
            self.pools[name] = (truth, reco)
            truth_blocks.append(truth)
            reco_blocks.append(reco)
            codes.append(np.full(truth.shape[0], index, dtype=np.int64))
        self.region_order = ordered
        self.truth = np.concatenate(truth_blocks, axis=0)
        self.reco = np.concatenate(reco_blocks, axis=0)
        self.region_codes = np.concatenate(codes, axis=0)
        self.events = int(self.truth.shape[0])
        self.batch = int(batch)
        self.weight = float(weight)
        self.form = str(form)
        self.space = str(space)
        self.seed = int(seed)
        self.region_counts = {
            name: int(self.pools[name][0].shape[0]) for name in self.region_order
        }

    def loss(
        self,
        model,
        loss_factories: dict[str, Any],
        rng: np.random.Generator,
        device: torch.device,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """One paired minibatch; returns the RAW loss and its detail record."""
        indices = rng.choice(
            self.events, size=self.batch, replace=self.batch > self.events
        )
        z = torch.as_tensor(
            np.ascontiguousarray(self.truth[indices]),
            dtype=torch.float32,
            device=device,
        )
        x = torch.as_tensor(
            np.ascontiguousarray(self.reco[indices]),
            dtype=torch.float32,
            device=device,
        )
        detail: dict[str, Any] = {"pairs": int(self.batch)}
        if self.form == "mse":
            decoded = _first(model.decode(z))
            codes = self.region_codes[indices]
            total = x.new_tensor(0.0)
            region_losses: dict[str, float] = {}
            for index, name in enumerate(self.region_order):
                mask = torch.as_tensor(codes == index, device=device)
                count = int(mask.sum().item())
                if count == 0:
                    continue
                factory = loss_factories[name]
                value = factory.paired_mse_standardized(
                    x[mask], decoded[mask], factory.standardize_x_raw
                )
                total = total + value * (count / float(self.batch))
                region_losses[name] = float(value.detach().cpu())
            detail["regions"] = region_losses
        elif self.form == "lognormal_logpt":
            multipliers = [
                float(step.core_noise_multiplier) for step in model.decoder.steps
            ]
            if not any(value > 0.0 for value in multipliers):
                raise RuntimeError(
                    "paired_calibration.form='lognormal_logpt' needs a non-zero "
                    "decoder core noise multiplier in the current stage; this "
                    "stage switches decoder noise off, so the declared amplitude "
                    "is zero and the NLL is undefined"
                )
            x_mean = _deterministic_decode(model, z)
            sigma = injected_per_muon_sigma(model)
            delta = per_muon_log_pt(x) - per_muon_log_pt(x_mean)
            total = lognormal_logpt_nll(delta, sigma)
            with torch.no_grad():
                detail["sigma_mean"] = float(sigma.mean().cpu())
                detail["sigma_min"] = float(sigma.min().cpu())
                detail["sigma_max"] = float(sigma.max().cpu())
                detail["delta_mean"] = float(delta.mean().cpu())
                detail["delta_std"] = float(delta.std().cpu())
        else:  # pragma: no cover - validated at config time
            raise ValueError(f"unknown paired_calibration form {self.form!r}")
        detail["loss"] = float(total.detach().cpu())
        return total, detail


def build_paired_calibration(
    config: dict[str, Any],
    region_order: list[str],
    *,
    seed: int = 0,
    log=print,
) -> PairedCalibration | None:
    """Build the paired-calibration object, or ``None`` when it is disabled."""
    normalized = _paired_calibration_config(config, log=log)
    if not normalized.get("enabled"):
        return None
    path = _resolve_paired_path(config, normalized["path"])
    pools = load_paired_calibration_pairs(
        path,
        region_order,
        groups=normalized["groups"],
        region=normalized["region"],
        split=normalized["split"],
        matched_only=normalized["matched_only"],
        log=log,
    )
    total = sum(int(truth.shape[0]) for truth, _reco in pools.values())
    cap = normalized["n_events"]
    if cap is not None and total > int(cap):
        names = sorted(pools)
        truth = np.concatenate([pools[name][0] for name in names], axis=0)
        reco = np.concatenate([pools[name][1] for name in names], axis=0)
        codes = np.concatenate(
            [np.full(pools[name][0].shape[0], index, dtype=np.int64)
             for index, name in enumerate(names)],
            axis=0,
        )
        rng = np.random.default_rng(int(seed))
        chosen = np.sort(rng.permutation(total)[: int(cap)])
        truth = truth[chosen]
        reco = reco[chosen]
        codes = codes[chosen]
        pools = {
            name: (truth[codes == index], reco[codes == index])
            for index, name in enumerate(names)
        }
        log(
            f"[paired-calibration] capped {total} -> {int(cap)} pairs "
            f"(uniform deterministic subsample, seed={int(seed)})"
        )
    calibration = PairedCalibration(
        pools,
        batch=normalized["batch"],
        weight=normalized["weight"],
        form=normalized["form"],
        space=normalized["space"],
        region_order=region_order,
        seed=seed,
    )
    log(
        f"[paired-calibration] armed: form={calibration.form}, "
        f"events={calibration.events} {calibration.region_counts}, "
        f"batch={calibration.batch}, weight={calibration.weight}"
    )
    return calibration


def train_joint_epoch(
    model,
    optimizer,
    region_arrays: dict[str, dict[str, np.ndarray]],
    loss_factories: dict[str, Any],
    config: dict[str, Any],
    stage: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
    epoch_index: int | None = None,
    mean_map_anchor: MeanMapAnchor | None = None,
    paired_calibration: PairedCalibration | None = None,
    ema_state: dict[str, torch.Tensor] | None = None,
    ema_decay: float = 0.0,
) -> dict[str, float]:
    """Accumulate one independent loss per region before each shared update."""
    model.train()
    cycle_noise_mode = _resolve_cycle_decoder_noise(config, stage)
    z_cycle_noise_mode = _resolve_z_cycle_noise(config, stage)
    z_cycle_weight = float(stage.get("zeta", 0.0) or 0.0)
    # Conditional-spread term. Off unless the stage declares kappa > 0, so every
    # earlier config keeps a byte-identical history row.
    scoring_rule_weight = float(stage.get("kappa", 0.0) or 0.0)
    # Self-derived width anchor (2026-10-14, goal round 3): the stage declares
    # `width_anchor_weight`, and the term pulls the decoder's injected per-muon
    # resolution toward the value that the region's own MEASURED decoded-mass
    # width implies. Every input to the target is a measurement - no hand-entered
    # constant - which is what distinguishes it from the kernel calibration.
    width_anchor_weight = float(stage.get("width_anchor_weight", 0.0) or 0.0)
    width_anchor = (
        WidthAnchor(weight=width_anchor_weight) if width_anchor_weight > 0.0 else None
    )
    # Conditional discriminator (2026-10-14, goal round 5). The one mechanism of
    # the three that does not rest on a scalar moment of the response: it scores
    # the PAIR (z, x), so it is not a pooled distance and is not covered by the
    # remixing invariance in docs/non_identifiability_2026-10-04.md. Both classes
    # come from the independent batches unpaired training already draws - the
    # model's own (z, D(z)) as the positive and a shifted (z_i, x_j) as the
    # negative - so no paired event enters. Off unless the stage declares it.
    discriminator_weight = float(stage.get("discriminator_weight", 0.0) or 0.0)
    discriminator_trainer = None
    discriminator_config = config.get("discriminator") or {}
    discriminator_hidden = int(discriminator_config.get("hidden", 64) or 64)
    discriminator_depth = int(discriminator_config.get("depth", 2) or 2)
    discriminator_lr = float(discriminator_config.get("lr", 2e-4) or 2e-4)
    # The critic's update is deferred to after the generator's step so the two
    # never move in the same call; this holds the pending discriminator loss.
    discriminator_pending = None
    scoring_rule = config.get("scoring_rule") or {}
    scoring_rule_draws = int(scoring_rule.get("draws", 2) or 2)
    scoring_rule_batch = scoring_rule.get("score_batch")
    scoring_rule_batch = None if scoring_rule_batch in (None, 0) else int(scoring_rule_batch)
    if scoring_rule_weight > 0.0 and scoring_rule_draws < 2:
        raise ValueError(
            "scoring_rule.draws must be at least 2: the energy score needs two "
            "draws per event for its within-model term"
        )
    loaders = config.get("loaders", {})
    batch_size = int(loaders.get("train_batch_size", 1024))
    # Mechanism fix for the flat-loss diagnosis: pad every stream whose
    # per-update batch falls below this floor. Zero keeps the historical
    # behaviour exactly (back-compatible default).
    min_events_per_update = int(loaders.get("min_events_per_update", 0) or 0)
    if min_events_per_update < 0:
        raise ValueError("loaders.min_events_per_update must be non-negative")
    epoch_definition = str(loaders.get("epoch_definition", "fixed_steps")).lower()
    if epoch_definition not in {"fixed_steps", "full_pass"}:
        raise ValueError(
            "loaders.epoch_definition must be 'fixed_steps' or 'full_pass'"
        )
    if epoch_definition == "full_pass":
        steps = _full_pass_step_count(
            region_arrays, list(config["region_order"]), batch_size
        )
    else:
        steps = int(loaders.get("steps_per_epoch", 100))
        if steps < 1:
            raise ValueError("loaders.steps_per_epoch must be positive")
    weights = _region_weights(config)
    rng = np.random.default_rng(seed)
    sums: dict[str, float] = {"loss": 0.0, "grad_norm": 0.0}
    # Updates dropped because a gradient was non-finite. Reported per epoch in
    # the returned train dict (and therefore in history.json) so the count is
    # auditable rather than silently swallowed.
    nonfinite_skips = 0
    applied_steps = 0
    # Mean-map ablation bookkeeping: how many frozen mean-row gradient tensors
    # were pinned to zero. Nonzero only when model.disable_mean_map is declared.
    mean_rows_zeroed = 0
    # Parameter-activity guard (2026-10-14): checked once, on the first applied
    # optimizer update, and its report returned in the train dict so the number
    # of parameters that can actually move is on the record next to the nominal
    # count.
    activity_checked = False
    global_activity_report: dict = {"report": None}

    sampling = str(loaders.get("sampling", "random")).lower()
    if sampling not in {"random", "cycling_without_replacement"}:
        raise ValueError(
            "loaders.sampling must be 'random' or 'cycling_without_replacement'"
        )
    coverage: dict[tuple[str, str], Any] = {}
    if sampling == "cycling_without_replacement":
        if epoch_index is None or int(epoch_index) < 1:
            raise ValueError(
                "cycling_without_replacement requires a positive epoch_index"
            )
        base_seed = int(config.get("seed", 0))
        for region_index, name in enumerate(config["region_order"]):
            arrays = region_arrays[name]
            for domain_index, key in enumerate(("x_train", "z_train")):
                if epoch_definition == "full_pass":
                    coverage[(name, key)] = _full_pass_batches(
                        arrays[key],
                        steps,
                        int(epoch_index),
                        seed=base_seed,
                        stream=2 * region_index + domain_index,
                    )
                else:
                    coverage[(name, key)] = _coverage_batches(
                        arrays[key],
                        batch_size,
                        steps,
                        int(epoch_index),
                        seed=base_seed,
                        stream=2 * region_index + domain_index,
                    )
    elif epoch_definition == "full_pass":
        raise ValueError(
            "loaders.epoch_definition='full_pass' requires "
            "loaders.sampling='cycling_without_replacement'"
        )

    for step_index in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for name in config["region_order"]:
            arrays = region_arrays[name]
            if sampling == "cycling_without_replacement":
                x_index = _expand_indices(
                    coverage[(name, "x_train")][step_index],
                    len(arrays["x_train"]),
                    min_events_per_update,
                    rng,
                )
                z_index = _expand_indices(
                    coverage[(name, "z_train")][step_index],
                    len(arrays["z_train"]),
                    min_events_per_update,
                    rng,
                )
                x = torch.as_tensor(
                    np.ascontiguousarray(arrays["x_train"][x_index]),
                    dtype=torch.float32,
                    device=device,
                )
                z = torch.as_tensor(
                    np.ascontiguousarray(arrays["z_train"][z_index]),
                    dtype=torch.float32,
                    device=device,
                )
            else:
                effective_batch = max(batch_size, min_events_per_update)
                x = _sample_batch(arrays["x_train"], effective_batch, rng, device)
                z = _sample_batch(arrays["z_train"], effective_batch, rng, device)
            factory = loss_factories[name]
            factory.reset_components()

            z_encoded = _first(model.encode(x))
            x_reco = _decode_cycle(model, z_encoded, cycle_noise_mode)
            x_loss = factory.x_reco_loss(x, x_reco)
            z_loss = factory.z_prior_loss(z, z_encoded)
            direct_loss = x.new_tensor(0.0)
            decoder_anchor = x.new_tensor(0.0)
            discriminator_loss = x.new_tensor(0.0)
            generator_adversarial = x.new_tensor(0.0)
            x_from_z = None
            if stage["tau"] > 0.0 or stage["nu_d"] > 0.0 or discriminator_weight > 0.0:
                x_from_z = _first(model.decode(z))
                if stage["tau"] > 0.0 or stage["nu_d"] > 0.0:
                    direct_loss = factory.x_sim_loss(x, x_from_z)
                if stage["nu_d"] > 0.0:
                    decoder_anchor = factory.decoder_anchor_loss(z, x_from_z)
            # Conditional discriminator: build both classes from THIS batch and an
            # INDEPENDENT one, so the labels come from the model's own pairing and
            # never from a paired event.
            if discriminator_weight > 0.0:
                # The two batches are drawn INDEPENDENTLY and under
                # `sampling: cycling_without_replacement` they are expanded from
                # different pool sizes (x_train is 2.9M events, z_train 501k), so
                # their lengths differ. A discriminator scores PAIRS, so both
                # classes must be formed from the same events: take the common
                # prefix, which keeps every pair internally consistent and drops
                # nothing that the term needs. The marginal losses still see the
                # full batches.
                n_pair = min(int(z.shape[0]), int(x.shape[0]), int(x_from_z.shape[0]))
                if n_pair < 2:
                    raise RuntimeError(
                        "the conditional discriminator needs at least two paired "
                        f"events per step; got z={int(z.shape[0])}, x={int(x.shape[0])}"
                    )
                z_pair = z[:n_pair]
                x_pair = ConditionalDiscriminatorTrainer.flatten_x(x[:n_pair])
                fake_pair = ConditionalDiscriminatorTrainer.flatten_x(x_from_z[:n_pair])
                if discriminator_trainer is None:
                    discriminator_trainer = ConditionalDiscriminatorTrainer(
                        model,
                        z_dim=int(z_pair.shape[-1]),
                        x_dim=int(fake_pair.shape[-1]),
                        hidden=int(discriminator_hidden),
                        depth=int(discriminator_depth),
                        lr=float(discriminator_lr),
                        weight=discriminator_weight,
                        device=device,
                    )
                discriminator_loss = discriminator_trainer.discriminator_loss(
                    z_pair, x_pair, fake_pair
                )
                generator_adversarial = discriminator_trainer.generator_loss(
                    z_pair, fake_pair
                )
                # Deferred so the critic moves after the generator, once per
                # optimizer step. Every region contributes one critic loss to
                # that step; the previous code overwrote the pending loss on
                # each region, so only the LAST region's critic ever moved
                # (audit F02, 2026-10-17). Summing the per-region losses and
                # taking one backward gives the same total critic gradient the
                # two sequential updates would accumulate.
                discriminator_pending = (
                    discriminator_loss
                    if discriminator_pending is None
                    else discriminator_pending + discriminator_loss
                )
            encoder_anchor = (
                factory.encoder_anchor_loss(z_encoded, x)
                if stage["nu_e"] > 0.0
                else x.new_tensor(0.0)
            )
            # D3: z-space consistency cycle encode(decode(z)) ~ z. Off unless
            # the stage declares zeta > 0, so every earlier config is unchanged.
            z_cycle_loss = x.new_tensor(0.0)
            if z_cycle_weight > 0.0:
                z_reco = _z_cycle_roundtrip(model, z, z_cycle_noise_mode)
                z_cycle_loss = factory.z_cycle_loss(z, z_reco)
            # Conditional-spread term: the energy score of independently decoded
            # x's for a subset of this batch's truth events, evaluated at each
            # event's own realised x. The subset is scored at the model's current
            # decoder noise, which is what makes the conditional spread visible.
            scoring_rule_loss = x.new_tensor(0.0)
            if scoring_rule_weight > 0.0:
                n_score = x.shape[0] if scoring_rule_batch is None else min(
                    int(scoring_rule_batch), x.shape[0]
                )
                z_score = z[:n_score]
                x_score = x[:n_score]
                decoded = [
                    _first(model.decode(z_score)) for _ in range(scoring_rule_draws)
                ]
                x_draws = torch.stack(decoded, dim=0)
                scoring_rule_loss = factory.energy_score_loss(x_score, x_draws)
            # Self-derived width anchor. Evaluated AFTER the decodes above, so the
            # flow steps have cached the coordinates and condition of the batch
            # this loss is being computed for. Region-keyed because the required
            # per-muon resolution differs by 4.11x across the three scales
            # (memory 1.57), so a single global target would be the wrong shape.
            width_anchor_loss = x.new_tensor(0.0)
            width_anchor_detail: dict[str, float] = {}
            if width_anchor is not None:
                width_anchor_loss, anchor_detail = width_anchor.loss(model, name)
                width_anchor_detail = anchor_detail
            region_loss = (
                stage["beta"] * x_loss
                + stage["lamb"] * z_loss
                + stage["tau"] * direct_loss
                + stage["nu_e"] * encoder_anchor
                + stage["nu_d"] * decoder_anchor
                + z_cycle_weight * z_cycle_loss
                + scoring_rule_weight * scoring_rule_loss
                + width_anchor_weight * width_anchor_loss
                + discriminator_weight * generator_adversarial
            )
            weighted_loss = weights[name] * region_loss
            if not torch.isfinite(weighted_loss):
                raise FloatingPointError(f"Non-finite joint loss in region {name}")
            # Backward immediately: the J/psi graph is released before the Z
            # graph is built, keeping memory near one-region peak usage.
            weighted_loss.backward()
            _accumulate_scalar(sums, "loss", weighted_loss)
            components = {
                "loss": region_loss,
                "x_loss": x_loss,
                "z_loss": z_loss,
                "direct_loss": direct_loss,
                "encoder_anchor": encoder_anchor,
                "decoder_anchor": decoder_anchor,
            }
            # Only register the D3 component when the stage actually uses it, so
            # every earlier config keeps a byte-identical history row.
            if z_cycle_weight > 0.0:
                components["z_cycle_loss"] = z_cycle_loss
            # Same contract for the conditional-spread term. Both the raw score
            # and its WEIGHTED contribution are registered, so the weight can be
            # judged from a single epoch of history.json rather than guessed: the
            # raw log score is of order 1/scale-floor^2 and is far larger than the
            # reconstruction terms, so the weighted size is what matters.
            if scoring_rule_weight > 0.0:
                components["energy_score_loss"] = scoring_rule_loss
                components["energy_score_weighted"] = scoring_rule_weight * scoring_rule_loss
                raw_score = factory.latest_components.get("energy_score_raw")
                if raw_score is not None:
                    components["energy_score_raw"] = raw_score
            # Same contract for the self-derived width anchor: register the raw
            # deviation, its weighted contribution, and the measured ratio of the
            # injected amplitude to the derived target. The ratio is the number the
            # goal is about - if it settles near 1.0 the constraint worked, and if
            # it walks to a bound it did not - so it must be in the history rather
            # than inferred afterwards.
            if width_anchor_weight > 0.0:
                components["width_anchor_loss"] = width_anchor_loss
                components["width_anchor_weighted"] = (
                    width_anchor_weight * width_anchor_loss
                )
                components["width_anchor_target"] = x.new_tensor(
                    float(width_anchor_detail.get("target", 0.0))
                )
                components["width_anchor_ratio"] = x.new_tensor(
                    float(width_anchor_detail.get("ratio", 0.0))
                )
            # Conditional discriminator. The ACCURACY is the pre-declared readout,
            # not the loss: near 1.0 the critic has found a shortcut (a marginal
            # difference it can exploit) and its gradient is not about the
            # conditional; near 0.5 it has learned nothing. The usable signal is
            # in between, and it must be in the history to be judged.
            if discriminator_weight > 0.0 and discriminator_trainer is not None:
                components["discriminator_loss"] = discriminator_loss
                components["discriminator_weighted"] = (
                    discriminator_weight * generator_adversarial
                )
                for key, value in discriminator_trainer.last_detail.items():
                    components[key] = x.new_tensor(float(value))
            for key, value in components.items():
                _accumulate_scalar(sums, f"{name}_{key}", value)

        # Frozen mean-map anchor. The invariant-mass guard forbids a physical
        # mass anchor; this is the complementary contract: later stochastic
        # stages may not move the deterministic map captured from the declared
        # noiseless reference stage. The core/tail noise stays on and trainable.
        anchor_weight = float(stage.get("mean_map_anchor_weight", 0.0) or 0.0)
        if anchor_weight > 0.0:
            if mean_map_anchor is None:
                raise RuntimeError(
                    f"stage {stage.get('name')!r} sets mean_map_anchor_weight="
                    f"{anchor_weight} but no mean-map anchor was constructed; "
                    "declare mean_map_anchor in the config"
                )
            anchor_loss, anchor_terms = mean_map_anchor.loss(model)
            if not torch.isfinite(anchor_loss):
                raise FloatingPointError("Non-finite mean-map anchor loss")
            (anchor_weight * anchor_loss).backward()
            _accumulate_scalar(sums, "mean_map_anchor", anchor_loss)
            _accumulate_scalar(sums, "loss", anchor_weight * anchor_loss)
            for key, value in anchor_terms.items():
                sums[f"mean_map_anchor_{key}"] = sums.get(
                    f"mean_map_anchor_{key}", 0.0
                ) + float(value)

        # Paired-calibration reconstruction term (2026-10-18, plan A2). ONE
        # shared term per optimizer step, because the calibration sample and the
        # decoder are shared by every region. It is registered after the
        # per-region backwards so its gradient accumulates onto the same step.
        # Inert and zero-cost when the block is disabled/absent: this branch is
        # not even entered, so no RNG is drawn and no history key is added.
        if paired_calibration is not None:
            paired_value, paired_detail = paired_calibration.loss(
                model, loss_factories, rng, device
            )
            if not torch.isfinite(paired_value):
                raise FloatingPointError(
                    f"Non-finite paired-calibration loss "
                    f"({paired_detail.get('form', paired_calibration.form)})"
                )
            weighted_paired = paired_calibration.weight * paired_value
            weighted_paired.backward()
            _accumulate_scalar(sums, "paired_calibration_loss", paired_value)
            _accumulate_scalar(sums, "paired_calibration_weighted", weighted_paired)
            _accumulate_scalar(sums, "paired_calibration_pairs", paired_detail["pairs"])
            for key in ("sigma_mean", "sigma_min", "sigma_max", "delta_mean", "delta_std"):
                value = paired_detail.get(key)
                if value is not None:
                    _accumulate_scalar(sums, f"paired_calibration_{key}", value)
            # The reported training loss includes the weighted paired term, so
            # the epoch line is the objective actually optimised.
            _accumulate_scalar(sums, "loss", weighted_paired)

        # Structural mean-map ablation (model.disable_mean_map): the mean rows of
        # the decoder heads were pinned to zero at build time. Zero their
        # gradients here, immediately before the step, because a tensor hook
        # cannot do it (its in-place write does not reach ``parameter.grad``).
        mean_rows_zeroed += zero_frozen_mean_gradients(model)

        parameters = [
            p for p in model.parameters() if p.requires_grad and p.grad is not None
        ]
        clip = float(stage.get("gradient_clip_norm", 0.0))
        grad_norm = None
        if not parameters:
            # Historical no-op: ``optimizer.step()`` with nothing to update.
            applied_steps += 1
        else:
            # Two distinct hazards are dropped rather than allowed to end a
            # multi-hour run:
            #   1. a non-finite entry, e.g. from a decoded p4 that cancels to an
            #      exactly zero pair mass (SqrtBackward0 = inf), and
            #   2. every entry finite but so large that the float32 total norm
            #      overflows, which `clip_grad_norm_` also reports as
            #      "non-finite".
            # The total-norm reduction is the check. A per-tensor
            # ``torch.isfinite(grad).all()`` scan used to run first, but it cost
            # one device synchronisation per parameter tensor (~55 syncs per
            # optimizer update for this model) and could not catch anything the
            # total norm does not: any non-finite entry makes the total norm
            # non-finite. Scaling either form with `error_if_nonfinite=False`
            # would write NaN into the weights, so the update is skipped and
            # counted instead.
            # The count lands in history.json as ``nonfinite_gradient_skips``
            # (and ``optimizer_updates`` records how many updates were actually
            # applied), so a systematic recurrence is visible, not hidden.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                parameters,
                max_norm=clip if clip > 0.0 else math.inf,
                error_if_nonfinite=False,
            )
            grads_usable = bool(torch.isfinite(grad_norm))
            if grads_usable:
                optimizer.step()
                applied_steps += 1
                # The discriminator steps AFTER the generator, on the same batch,
                # so the generator's update cannot be undone by a critic that
                # moved in the same call. Its parameters were frozen during the
                # generator's backward (see generator_loss), so `optimizer` above
                # never saw them.
                if discriminator_trainer is not None and discriminator_pending is not None:
                    discriminator_trainer.step_discriminator(discriminator_pending)
                    discriminator_pending = None
                # Guard for the 2026-10-14 defect class: parameters advertised as
                # trainable that no gradient can reach. It is checked once, on the
                # first applied update, because that is the first moment every
                # live parameter must have a gradient; a permanent dead branch
                # fails the run here instead of silently wasting it.
                if not activity_checked:
                    global_activity_report["report"] = assert_parameter_activity(
                        model, context=f"{stage.get('name', '?')} epoch "
                                       f"{epoch_index if epoch_index is not None else '?'}"
                    )
                    activity_checked = True
                if ema_state is not None and ema_decay > 0.0:
                    _update_ema_state(model, ema_state, ema_decay)
            else:
                nonfinite_skips += 1
                optimizer.zero_grad(set_to_none=True)
                grad_norm = None
                print(
                    f"[warn] {stage.get('name', '?')} epoch "
                    f"{epoch_index if epoch_index is not None else '?'} step "
                    f"{step_index + 1}/{steps}: non-finite gradient; optimizer "
                    f"update skipped (skips this epoch: {nonfinite_skips})",
                    flush=True,
                )
        if grad_norm is not None:
            _accumulate_scalar(sums, "grad_norm", grad_norm)
    # One host read per accumulated key instead of one per component per step.
    for key, value in list(sums.items()):
        if isinstance(value, torch.Tensor):
            sums[key] = _as_float(value)
    divisor = max(1, applied_steps)
    result = {
        key: value / divisor if key == "grad_norm" else value / max(1, steps)
        for key, value in sums.items()
    }
    result["optimizer_updates"] = float(applied_steps)
    result["optimizer_steps_attempted"] = float(steps)
    result["nonfinite_gradient_skips"] = float(nonfinite_skips)
    if mean_rows_zeroed:
        # Auditable only when the ablation is active, so every earlier config
        # keeps a byte-identical history row.
        result["frozen_mean_row_gradients"] = float(mean_rows_zeroed)
    activity = global_activity_report.get("report")
    if activity is not None:
        # Honest headline counts: how many parameters can actually move, versus
        # how many the model nominally owns. They differ whenever the freeze
        # contract deactivates an unreachable branch.
        result["trainable_parameters"] = float(activity["trainable_parameters"])
        result["parameters_with_gradient"] = float(activity["tensors_with_gradient"])
        result["inactive_parameter_tensors"] = float(len(activity["inactive_parameters"]))
    # Structured-amplitude readout (2026-10-18). The one learned calibration
    # number is the whole point of that mode, so it must be in history.json, not
    # inferable only from a checkpoint. Only added when the mode is active, so
    # every earlier config keeps a byte-identical history row.
    scale_report = structured_scale_report(model)
    if scale_report:
        result["structured_scale"] = scale_report
    for name in config["region_order"]:
        if epoch_definition == "full_pass":
            result[f"{name}_x_events"] = float(len(region_arrays[name]["x_train"]))
            result[f"{name}_z_events"] = float(len(region_arrays[name]["z_train"]))
        else:
            events = float(batch_size * steps)
            result[f"{name}_x_events"] = events
            result[f"{name}_z_events"] = events
        # Effective per-update cardinalities actually fed to the loss. When
        # min_events_per_update is active the small stream reports the padded
        # size, so the training log states the floor that applies to each term.
        if sampling == "cycling_without_replacement":
            x_per_update = max(
                len(coverage[(name, "x_train")][0]), min_events_per_update
            )
            z_per_update = max(
                len(coverage[(name, "z_train")][0]), min_events_per_update
            )
        else:
            x_per_update = z_per_update = max(batch_size, min_events_per_update)
        result[f"{name}_x_batch_per_update"] = float(x_per_update)
        result[f"{name}_z_batch_per_update"] = float(z_per_update)
    return result


def validate_joint(
    model,
    region_arrays: dict[str, dict[str, np.ndarray]],
    loss_factories: dict[str, Any],
    config: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    loaders = config.get("loaders", {})
    # Validation is deterministic by default. Scoring at the stage's training
    # noise level makes stage scores incomparable and hides deterministic-map
    # degeneration; override with loaders.validation_noise_multipliers only for
    # an explicit noisy diagnostic.
    validation_noise = resolve_noise_multipliers(
        loaders.get("validation_noise_multipliers")
    )
    metrics = {}
    for offset, name in enumerate(config["region_order"]):
        metrics[name] = evaluate_region(
            model,
            region_arrays[name],
            loss_factories[name],
            daughter_masses=config["model"].get("daughter_masses"),
            device=device,
            batch_size=int(loaders.get("eval_batch_size", 2048)),
            max_events=loaders.get("validation_events", 8192),
            decoder_draws=int(loaders.get("validation_draws", 2)),
            seed=seed + 1000 * offset,
            noise_multipliers=validation_noise,
        )

    # A0.3: optional fixed-z noise budget. Diagnostic only; it adds keys to the
    # region metrics but never to the configured selection targets. The
    # evaluate_region calls restore the model multipliers, so the stage policy
    # read here is the live training policy.
    budget_cfg = loaders.get("validation_noise_budget") or {}
    if budget_cfg.get("enabled"):
        stage_noise = current_noise_multipliers(model)
        core = float(budget_cfg.get("core_multiplier", stage_noise["decoder_core"]))
        tail = float(budget_cfg.get("tail_multiplier", stage_noise["decoder_tail"]))
        for offset, name in enumerate(config["region_order"]):
            metrics[name].update(
                noise_budget_metrics(
                    model,
                    region_arrays[name]["z_val"],
                    daughter_masses=config["model"].get("daughter_masses"),
                    device=device,
                    batch_size=int(loaders.get("eval_batch_size", 2048)),
                    draws=int(budget_cfg.get("draws", 8)),
                    max_events=budget_cfg.get("max_events", 1024),
                    seed=seed + 2000 * offset,
                    core=core,
                    tail=tail,
                )
            )
        selection_note = {
            "enabled": True,
            "decoder_core": core,
            "decoder_tail": tail,
            "draws": int(budget_cfg.get("draws", 8)),
            "events_cap": budget_cfg.get("max_events", 1024),
        }
    else:
        selection_note = {"enabled": False}

    selection = score_joint_metrics(metrics, config)
    selection["validation_noise_multipliers"] = validation_noise
    selection["validation_noise_budget"] = selection_note
    return metrics, selection


def _checkpoint(
    model,
    optimizer,
    config,
    stage,
    global_epoch,
    local_epoch,
    metrics,
    selection,
) -> dict[str, Any]:
    first_step = model.encoder.steps[0]
    # SNAPSHOT, not a view. ``model.state_dict()`` returns live parameter
    # tensors; a payload that keeps them is mutated by the next ``_load_state``
    # or ``optimizer.step`` call. That is exactly what happened to every
    # EMA-selected checkpoint before 2026-10-17: the EMA weights were loaded,
    # the payload was built from them, and then the live weights were restored
    # into the same tensors before the payload was saved, so the file labelled
    # "ema" contained the RAW weights (2026-10-17 audit F01; reproduced with
    # |saved-live| = 0 and |saved-ema| = 0.25 on a controlled perturb).
    model_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    return {
        "schema_version": 1,
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "stage": dict(stage),
        "global_epoch": int(global_epoch),
        "stage_epoch": int(local_epoch),
        "region_validation": metrics,
        "joint_selection": selection,
        "joint_contract_sha256": config.get("_joint_contract_sha256"),
        "noise_multipliers": {
            # "core"/"tail" stay for backward compatibility with checkpoints
            # and readers that predate the encoder/decoder split; they carry
            # the ENCODER values, which is what ``first_step`` has always been.
            "core": float(first_step.core_noise_multiplier),
            "tail": float(first_step.tail_noise_multiplier),
            "encoder_core": float(model.encoder.steps[0].core_noise_multiplier),
            "encoder_tail": float(model.encoder.steps[0].tail_noise_multiplier),
            "decoder_core": float(model.decoder.steps[0].core_noise_multiplier),
            "decoder_tail": float(model.decoder.steps[0].tail_noise_multiplier),
        },
    }


def restore_joint_checkpoint(model, checkpoint: dict[str, Any]) -> None:
    # _load_state tolerates the optional tail_sigma_floors buffer added
    # 2026-09-23, so pre-change checkpoints still initialize a model whose
    # config enables the floor.
    _load_state(model, checkpoint["model_state_dict"])
    noise = checkpoint.get("noise_multipliers") or {}
    shared_core = float(noise.get("core", 1.0))
    shared_tail = float(noise.get("tail", 1.0))
    # Checkpoints written before the encoder/decoder split carry only the
    # shared pair; restoring them must reproduce the old behaviour exactly.
    model.set_component_noise_multipliers(
        encoder_core=float(noise.get("encoder_core", shared_core)),
        encoder_tail=float(noise.get("encoder_tail", shared_tail)),
        decoder_core=float(noise.get("decoder_core", shared_core)),
        decoder_tail=float(noise.get("decoder_tail", shared_tail)),
    )



def _stage_run_prefix(config, output_dir: Path) -> str:
    """Return a human-friendly run prefix for stage-best checkpoint files.

    Example: Run_E -> RunE, Run_A -> RunA, Run_C_fullScale -> RunCfullScale.
    """
    raw = str(config.get("run_name") or output_dir.name)
    return raw.replace("_", "")


def _stage_short_name(stage) -> str:
    """Strip a leading runA_/runB_/... prefix from a stage name."""
    name = str(stage["name"])
    return name.split("_", 1)[1] if name.startswith("run") and "_" in name else name


def _stage_best_path(output_dir: Path, stage, config) -> Path:
    """Return the run-prefixed stage-best path, with legacy fallback.

    New runs write best_RunE_stage1_*.pt instead of the inherited
    best_runA_stage1_*.pt. When an old run directory still contains only the
    legacy filename, that legacy file is used for compatibility.
    """
    new_path = output_dir / (
        f"best_{_stage_run_prefix(config, output_dir)}_{_stage_short_name(stage)}.pt"
    )
    legacy_path = output_dir / f"best_{stage['name']}.pt"
    if new_path.exists():
        return new_path
    if legacy_path.exists():
        return legacy_path
    return new_path


def _stage_last_path(output_dir: Path, stage, config) -> Path:
    """Return the run-prefixed per-stage LAST-checkpoint path.

    ``last_model.pt`` is the last evaluated epoch of the whole run, i.e. the
    last stage's last epoch. It therefore cannot answer "what did stage 2 look
    like when it ended?" after a later stage has overwritten it. This path keeps
    one such file per stage: last_<Run>_<stage>.pt, overwritten at every
    validation so it always holds the latest evaluated epoch of that stage.

    No legacy fallback: the file is new (2026-09-10) and absent for old runs.
    """
    return output_dir / (
        f"last_{_stage_run_prefix(config, output_dir)}_{_stage_short_name(stage)}.pt"
    )


def run_joint_training(
    model,
    config: dict[str, Any],
    region_arrays: dict[str, dict[str, np.ndarray]],
    loss_factories: dict[str, Any],
    device: torch.device,
    output_dir: Path,
    *,
    resume: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all stages, restoring each stage's worst-region-best checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    anchor_config = config.get("mean_map_anchor") or {}
    mean_map_anchor: MeanMapAnchor | None = None
    anchor_reference_stage = ""
    if anchor_config.get("enabled", False):
        anchor_reference_stage = str(anchor_config.get("reference_stage", ""))
        mean_map_anchor = MeanMapAnchor(
            events_per_region=int(anchor_config.get("events_per_region", 256))
        )
        mean_map_anchor.build_inputs(region_arrays, config["region_order"], device)
        print(
            f"[mean-map-anchor] armed: reference_stage={anchor_reference_stage!r}, "
            f"events_per_region={mean_map_anchor.events_per_region}"
        )
        # Resume-past-the-reference-stage: the reference weights are already on
        # disk, so capture from that checkpoint instead of waiting for a stage
        # that will not run again.
        reference_stage_dict = next(
            (
                stage
                for stage in config["stages"]
                if str(stage.get("name")) == anchor_reference_stage
            ),
            None,
        )
        if reference_stage_dict is not None:
            reference_path = _stage_best_path(
                output_dir, reference_stage_dict, config
            )
            if reference_path.exists():
                live_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
                live_noise = current_noise_multipliers(model)
                restore_joint_checkpoint(
                    model,
                    torch.load(reference_path, map_location="cpu", weights_only=False),
                )
                info = mean_map_anchor.capture(model, anchor_reference_stage)
                model.load_state_dict(live_state, strict=True)
                set_noise_multipliers(model, live_noise)
                print(
                    f"[mean-map-anchor] captured reference from existing "
                    f"checkpoint {reference_path.name}: {info}"
                )
    ema_decay = float((config.get("loaders") or {}).get("ema_decay", 0.0) or 0.0)
    ema_state = _new_ema_state(model) if ema_decay > 0.0 else None
    if ema_state is not None:
        print(f"[ema] per-step weight EMA enabled, decay={ema_decay}")
    # Paired-calibration term (plan A2, 2026-10-18): built once per run from the
    # configured file. None when the block is absent or disabled, which keeps
    # every earlier config on exactly the old code path.
    paired_calibration = build_paired_calibration(
        config, list(config["region_order"]), seed=int(config.get("seed", 0))
    )
    history_path = output_dir / "history.json"
    history: list[dict[str, Any]] = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            # history.json is the run's auditable record: the resume path uses
            # it to truncate to the checkpoint epoch and to rebuild
            # global_best_score. Silently resetting it to [] would renumber the
            # run, drop the earlier rows and forget which checkpoint was best -
            # the 2026-10-17 audit's F07 class of "silent wrong reference".
            # A corrupt file is an explicit repair decision, not a routine
            # condition, so refuse to continue.
            raise RuntimeError(
                f"{history_path} exists but cannot be parsed ({exc}). Refusing to "
                "silently restart the history of a resumed run; repair the file or "
                "move it aside explicitly, then resume."
            ) from exc
        if not isinstance(history, list) or any(
            not isinstance(row, dict) for row in history
        ):
            raise RuntimeError(
                f"{history_path} must contain a JSON list of per-epoch objects; "
                "refusing to continue with an unreadable history contract."
            )
    else:
        history = []

    resume_stage = str((resume or {}).get("stage", {}).get("name", ""))
    resume_local = int((resume or {}).get("stage_epoch", 0))
    resume_optimizer = (resume or {}).get("optimizer_state_dict")
    # State carried from the previous stage's restored best weights (not the
    # last epoch) so a warm-started stage starts from a matched (theta, moments).
    previous_optimizer_state = resume_optimizer
    global_epoch = int((resume or {}).get("global_epoch", 0))
    if resume:
        history = [row for row in history if int(row.get("global_epoch", 0)) <= global_epoch]

    global_best_score = math.inf
    global_best_path = output_dir / "best_model.pt"
    # Only trust a historical score when the checkpoint it refers to is still on
    # disk; otherwise the first improvement of this run must be free to write it.
    if global_best_path.exists():
        for row in history:
            selection = row.get("joint_selection") or {}
            if not selection:
                continue
            global_best_score = min(
                global_best_score, float(selection.get("selection_score", math.inf))
            )

    reached_resume_stage = not bool(resume_stage)
    last_payload = None
    for stage in config["stages"]:
        if not stage.get("enabled", True):
            continue
        name = str(stage["name"])
        if resume_stage and not reached_resume_stage:
            if name != resume_stage:
                continue
            reached_resume_stage = True
        start_epoch = resume_local + 1 if name == resume_stage else 1
        if start_epoch > int(stage["epochs"]):
            # This stage finished before the interruption. The non-resume path
            # restores the stage-best weights here, so the resume path must too.
            completed_best = _stage_best_path(output_dir, stage, config)
            if completed_best.exists():
                restore_joint_checkpoint(
                    model,
                    torch.load(completed_best, map_location="cpu", weights_only=False),
                )
                print(f"Resume: restored {name} stage-best weights before continuing")
            resume_stage = ""
            resume_local = 0
            resume_optimizer = None
            continue

        _set_trainable(model, stage)
        parameters = [p for p in model.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError(f"Stage {name!r} has no trainable parameters")
        optimizer = _build_optimizer(parameters, stage)
        if name == resume_stage and resume_optimizer:
            try:
                optimizer.load_state_dict(resume_optimizer)
            except (ValueError, RuntimeError):
                pass
        elif (
            bool(stage.get("carry_optimizer_state", False))
            and previous_optimizer_state
        ):
            try:
                # Carry the AdamW moments only. ``load_state_dict`` would also
                # restore the previous stage's param_groups (lr, weight_decay),
                # silently overriding this stage's schedule, so re-apply the
                # fresh stage hyperparameters afterwards.
                fresh_groups = [dict(group) for group in optimizer.param_groups]
                optimizer.load_state_dict(previous_optimizer_state)
                for group, fresh in zip(optimizer.param_groups, fresh_groups):
                    group.update(
                        {key: value for key, value in fresh.items() if key != "params"}
                    )
                print(
                    f"Stage {name!r}: carried optimizer state from the previous stage"
                )
            except (ValueError, RuntimeError) as error:
                print(
                    f"Stage {name!r}: could not carry optimizer state ({error}); "
                    "starting from a fresh optimizer"
                )
        scheduler = _build_scheduler(optimizer, stage, start_epoch)
        stage_best_score = math.inf
        stage_best_path = _stage_best_path(output_dir, stage, config)
        if stage_best_path.exists() and start_epoch > 1:
            # Resuming inside a stage: recover the score the saved stage-best
            # actually represents, otherwise any later epoch overwrites it.
            for row in history:
                if str(row.get("stage", "")) != name:
                    continue
                selection = row.get("joint_selection") or {}
                if not selection:
                    continue
                stage_best_score = min(
                    stage_best_score, float(selection.get("selection_score", math.inf))
                )
            if math.isfinite(stage_best_score):
                print(
                    f"Resume: {name} stage-best score restored as {stage_best_score:.6g}"
                )

        for local_epoch in range(start_epoch, int(stage["epochs"]) + 1):
            global_epoch += 1
            started = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            stage_resolved = dict(stage)
            stage_resolved.update(
                make_stage_loss_config(stage, local_epoch, int(stage["epochs"]))
            )
            # Shared defaults, then optional per-component overrides. A stage
            # that names only ``core_noise_multiplier`` / ``tail_noise_``
            # behaves exactly as it did before the split, so every existing
            # config and every completed run is reproducible unchanged.
            core = _scheduled_value(
                stage.get("core_noise_multiplier", 1.0),
                local_epoch,
                int(stage["epochs"]),
            )
            tail = _scheduled_value(
                stage.get("tail_noise_multiplier", 0.0),
                local_epoch,
                int(stage["epochs"]),
            )
            component_noise = {}
            for component in ("encoder", "decoder"):
                for kind, shared in (("core", core), ("tail", tail)):
                    key = f"{component}_{kind}_noise_multiplier"
                    component_noise[f"{component}_{kind}"] = (
                        _scheduled_value(
                            stage[key], local_epoch, int(stage["epochs"])
                        )
                        if key in stage
                        else shared
                    )
            model.set_component_noise_multipliers(**component_noise)
            for factory in loss_factories.values():
                factory.set_num_slices(int(stage_resolved["num_slices"]))
            train = train_joint_epoch(
                model,
                optimizer,
                region_arrays,
                loss_factories,
                config,
                stage_resolved,
                device=device,
                seed=int(config.get("seed", 0)) + 10000 * global_epoch,
                epoch_index=global_epoch,
                mean_map_anchor=mean_map_anchor,
                paired_calibration=paired_calibration,
                ema_state=ema_state,
                ema_decay=ema_decay,
            )
            if scheduler is not None:
                scheduler.step()
            row: dict[str, Any] = {
                "global_epoch": global_epoch,
                "stage": name,
                "stage_epoch": local_epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "core_noise_multiplier": core,
                "tail_noise_multiplier": tail,
                "encoder_core_noise_multiplier": component_noise["encoder_core"],
                "encoder_tail_noise_multiplier": component_noise["encoder_tail"],
                "decoder_core_noise_multiplier": component_noise["decoder_core"],
                "decoder_tail_noise_multiplier": component_noise["decoder_tail"],
                "num_slices": int(stage_resolved["num_slices"]),
                "seconds": time.time() - started,
                "train": train,
            }
            should_eval = (
                local_epoch == 1
                or local_epoch == int(stage["epochs"])
                or local_epoch % int(stage.get("eval_every", 5)) == 0
            )
            train_loss = float(train["loss"])
            eval_loss = None
            if should_eval:
                # Validation uses ONE fixed subset for the whole run. Until
                # 2026-10-17 the subset seed was offset by the global epoch, so
                # every validation drew a different 8192-event validation
                # subset and consecutive scores were not comparable; the
                # epoch-to-epoch scatter this injects (measured floor-KS
                # 0.0033-0.0042 against 0.03-0.04 targets) is a selection
                # artefact, not model noise (audit F06). The training epoch
                # still gets a per-epoch seed below.
                validation_seed = int(config.get("seed", 0))
                metrics, selection = validate_joint(
                    model,
                    region_arrays,
                    loss_factories,
                    config,
                    device=device,
                    seed=validation_seed,
                )
                checkpoint_state = "raw"
                if ema_state is not None:
                    # Score the live weights and their EMA; keep the better one.
                    # The live weights are restored either way so training
                    # continues from the un-averaged iterate.
                    raw_state = {
                        key: value.detach().clone()
                        for key, value in model.state_dict().items()
                    }
                    _load_state(model, ema_state)
                    ema_metrics, ema_selection = validate_joint(
                        model,
                        region_arrays,
                        loss_factories,
                        config,
                        device=device,
                        seed=validation_seed,
                    )
                    _load_state(model, raw_state)
                    ema_score = float(ema_selection["selection_score"])
                    raw_score = float(selection["selection_score"])
                    row["ema_selection_score"] = ema_score
                    if ema_score < raw_score:
                        metrics, selection = ema_metrics, ema_selection
                        checkpoint_state = "ema"
                row["region_validation"] = metrics
                row["joint_selection"] = selection
                validation_noise = selection.get("validation_noise_multipliers") or {}
                row["validation_noise_multipliers"] = validation_noise
                weights = _region_weights(config)
                eval_loss = float(sum(
                    weights[name] * float(metrics[name].get("base_loss", 0.0))
                    for name in config["region_order"]
                ))
                row["eval_loss"] = eval_loss
                row["checkpoint_state"] = checkpoint_state
                if checkpoint_state == "ema":
                    live_state = {
                        key: value.detach().clone()
                        for key, value in model.state_dict().items()
                    }
                    _load_state(model, ema_state)
                    payload = _checkpoint(
                        model, optimizer, config, stage, global_epoch, local_epoch,
                        metrics, selection,
                    )
                    _load_state(model, live_state)
                else:
                    payload = _checkpoint(
                        model, optimizer, config, stage, global_epoch, local_epoch,
                        metrics, selection,
                    )
                last_payload = payload
                score = float(selection["selection_score"])
                if not stage_best_path.exists() or score < stage_best_score:
                    stage_best_score = score
                    torch.save(payload, stage_best_path)
                if not global_best_path.exists() or score < global_best_score:
                    global_best_score = score
                    torch.save(payload, global_best_path)
                # Global last (last stage's last eval) and per-stage last. The
                # per-stage file answers "what did this stage look like when it
                # ended?" without a later stage overwriting it.
                torch.save(payload, output_dir / "last_model.pt")
                torch.save(payload, _stage_last_path(output_dir, stage, config))
                print(
                    f"[{name} {local_epoch}/{stage['epochs']}] "
                    f"train_loss={train_loss:.6g} eval_loss={eval_loss:.6g} "
                    f"score={score:.4g} worst={selection['worst_region']} "
                    f"val_noise=enc{validation_noise.get('encoder_core', 0.0):.3g}"
                    f"/{validation_noise.get('encoder_tail', 0.0):.3g}"
                    f",dec{validation_noise.get('decoder_core', 0.0):.3g}"
                    f"/{validation_noise.get('decoder_tail', 0.0):.3g}"
                    + (
                        f" peak_cuda={torch.cuda.max_memory_reserved(device) / 1024**3:.2f}GiB"
                        if device.type == "cuda"
                        else ""
                    ),
                    flush=True,
                )
            else:
                print(
                    f"[{name} {local_epoch}/{stage['epochs']}] "
                    f"train_loss={train_loss:.6g}",
                    flush=True,
                )
            if device.type == "cuda":
                row["peak_cuda_allocated_gb"] = (
                    torch.cuda.max_memory_allocated(device) / 1024**3
                )
                row["peak_cuda_reserved_gb"] = (
                    torch.cuda.max_memory_reserved(device) / 1024**3
                )
            history.append(row)
            history_path.write_text(
                json.dumps(history, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

        if not stage_best_path.exists():
            raise RuntimeError(f"Stage {name!r} produced no validation checkpoint")
        stage_best = torch.load(stage_best_path, map_location="cpu", weights_only=False)
        restore_joint_checkpoint(model, stage_best)
        # Carry the optimizer state that belongs to the restored stage-best
        # weights, so `carry_optimizer_state: true` warm-starts the next stage.
        previous_optimizer_state = stage_best.get("optimizer_state_dict")
        if ema_state is not None:
            ema_state = _new_ema_state(model)
        if (
            mean_map_anchor is not None
            and name == anchor_reference_stage
            and not mean_map_anchor.ready
        ):
            info = mean_map_anchor.capture(model, name)
            print(
                f"[mean-map-anchor] captured reference from stage {name!r}: {info}"
            )
        resume_stage = ""
        resume_local = 0
        resume_optimizer = None

    if not global_best_path.exists():
        if last_payload is None:
            raise RuntimeError("No joint training checkpoint was produced")
        torch.save(last_payload, global_best_path)
    best = torch.load(global_best_path, map_location="cpu", weights_only=False)
    restore_joint_checkpoint(model, best)
    return history, best
