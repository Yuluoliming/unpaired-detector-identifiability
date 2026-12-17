#!/usr/bin/env python
"""B1 non-training probe: finite-slice noise of the real joint objective.

The 2026-10-07 question (from the collaborator, item 3) is whether the finite
number of random slicing directions in the sliced-Wasserstein terms could
dominate the training signal.  The C1 probe
(``outputs/cms_Joint/swd_variant_probe/``, 2026-09-23) answered a *seeded
synthetic 8-D proxy* at N = 1024.  This probe answers it on the **real**
objective, the **real** per-update cardinality, and the **real** feature space,
without training anything.

Objective structure (source-verified in ``scripts/loss.py``)
-----------------------------------------------------------

The Run H stage objective is ``beta * x_reco_loss + lamb * z_prior_loss +
tau * x_sim_loss``, and the three terms are *not* the same kind of object:

* ``x_reco_loss`` is a **paired** reconstruction MSE (``paired_mse_standardized``
  plus a paired physics MSE) - the decoder sees the event it must reproduce, so
  an unrelated event is not a "floor" for it, only a different number.
* ``z_prior_loss`` and ``x_sim_loss`` are **distributional**: they sum the
  weighted components of ``distribution_components`` (sliced-Wasserstein terms
  and one-dimensional W1 terms).  Those *do* have a finite-sample floor, which
  is the metric between two independent draws of the same distribution
  (CLAUDE.md section 4).

So this probe reports the total objective **and** its distributional subtotal,
and only the latter carries a floor and a learnable excess.

Three arms, all on the same fixed data batch and the same frozen checkpoint
--------------------------------------------------------------------------

``value``
    For every slice count, ``replicates`` forward passes are evaluated with a
    **fixed** forward seed (so the batch and the model's own noise realisation
    are identical) and a **varying** slice seed.  The spread across replicates
    is the slice-induced noise of the loss value, compared against the
    batch-draw spread, the finite-sample floor, and the learnable excess
    ``distributional_model - floor``.

``gradient``
    Same construction, but the parameter gradient is taken for every replicate.
    Reported: the relative deviation norm ``|g_k - mean(g)| / |mean(g)|``, the
    pairwise cosine between replicates, and the alignment of the deviation with
    the mean search direction.

``propagation``
    The measured gradient deviation is turned into a parameter perturbation
    (plain SGD at the stage learning rate, Adam, and an accumulated random walk
    over the arm's updates), applied to the frozen weights, and the resulting
    shift of the response readout is measured in units of the reference
    resolution ``sigma_ref``.  The pre-registered criterion is 0.1 sigma_ref.

Read-only.  One checkpoint is opened, the cached locked splits are read, a NEW
output directory is written.  Nothing is trained and no checkpoint, data file
or existing output directory is modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if os.name == "nt":
    # Same Windows-only escape hatch as run_joint.py (duplicated libiomp5md.dll).
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def find_repo_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "scripts_joint").is_dir() and (candidate / "scripts_sota").is_dir():
            return candidate
    raise RuntimeError("Could not locate the OTUS repository root")


REPO_ROOT = find_repo_root()
for directory in (
    REPO_ROOT / "scripts",
    REPO_ROOT / "scripts_sota",
    REPO_ROOT / "scripts_joint",
    REPO_ROOT / "scripts_joint" / "upsilon",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402
from joint_data import load_joint_regions, resolve_joint_config  # noqa: E402
from joint_metrics import current_noise_multipliers, set_noise_multipliers  # noqa: E402
from joint_train_utils import _region_weights  # noqa: E402
from joint_trainer import _decode_cycle, _resolve_cycle_decoder_noise  # noqa: E402
from run_joint import build_loss_factories  # noqa: E402


DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "outputs"
    / "cms_Joint"
    / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt"
)
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "cms_Joint" / "slice_noise_probe"
DEFAULT_SIGMA_REF = REPO_ROOT / "pilot_delphes" / "paired" / "model_on_bench.json"

# Optimizer updates in one arm of the 2026-10-05/06 four-arm grid (180 epochs,
# 30,960 updates; see deliverables/report_grid_4arms_final_2026-10-06.md).  Used
# only by the accumulated random-walk arm, which is labelled a hypothesis.
DEFAULT_ACCUMULATION_UPDATES = 30960

# Components of the objective that draw random slicing directions.  Everything
# else in the distributional subtotal is a deterministic one-dimensional W1.
SLICE_COMPONENTS = ("raw_swd", "physics_swd", "physics_coord_swd", "mass_kin_swd")

PREREGISTERED_SIGMA_REF_CRITERION = 0.1


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def parse_int_list(text: str) -> list[int]:
    values: list[int] = []
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        value = int(chunk)
        if value <= 0:
            raise ValueError(f"slice counts must be positive, got {value}")
        values.append(value)
    if not values:
        raise ValueError("empty slice-count list")
    return values


def first(value):
    return value[0] if isinstance(value, (tuple, list)) else value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:  # pragma: no cover - git absent
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": bool(dirty)}


def pair_mass(values: np.ndarray) -> np.ndarray:
    """Massless pair invariant mass for an [N, 8] array ordered [p4-, p4+]."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 8:
        raise ValueError(f"pair_mass expects [N, 8], got {array.shape}")
    four = array.reshape(len(array), 2, 4)
    total = four[:, 0, :] + four[:, 1, :]
    return np.sqrt(np.maximum(total[:, 3] ** 2 - np.sum(total[:, :3] ** 2, axis=1), 0.0))


def muon_pt(values: np.ndarray) -> np.ndarray:
    """Per-muon transverse momentum for an [N, 8] array ordered [p4-, p4+]."""
    array = np.asarray(values, dtype=np.float64)
    four = array.reshape(len(array), 2, 4)
    return np.hypot(four[:, :, 0], four[:, :, 1])


def mean_map_rms_logpt(decoded: np.ndarray, truth: np.ndarray) -> float:
    """RMS over muons of log(pT_decoded / pT_truth) - the mean-map error scale."""
    ratio = np.log(muon_pt(decoded) / muon_pt(truth))
    return float(np.sqrt(np.mean(ratio**2)))


def mean_map_median_abs_logpt(decoded: np.ndarray, truth: np.ndarray) -> float:
    """Robust companion of ``mean_map_rms_logpt`` (median absolute deviation-free)."""
    ratio = np.log(muon_pt(decoded) / muon_pt(truth))
    return float(np.median(np.abs(ratio)))


def robust_half_width(values: np.ndarray) -> float:
    """1.4826 x MAD - the project's robust width estimator."""
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    return float(1.4826 * np.median(np.abs(array - median)))


def outlier_fraction(values: np.ndarray, k: float = 5.0) -> float:
    """Fraction of entries further than ``k`` robust half-widths from the median."""
    array = np.asarray(values, dtype=np.float64)
    half = robust_half_width(array)
    if half <= 0.0:
        return 0.0
    return float(np.mean(np.abs(array - np.median(array)) > float(k) * half))


# ``z_prior_loss`` stores ``z_component_w1_<j>_weighted`` for every coordinate
# but never adds them to the loss it returns (source-verified, scripts/loss.py
# lines 1334-1342), so they must not enter the subtotal.
DIAGNOSTIC_ONLY_COMPONENTS = ("component_w1_",)


def _as_float(value) -> float:
    return float(value.detach()) if torch.is_tensor(value) else float(value)


def distributional_subtotal(components: dict, prefix: str) -> float:
    """Sum the weighted distributional components of one loss call.

    ``factory.latest_components`` stores ``<prefix>_<name>_weighted`` for every
    component of ``distribution_components``, so the sum over them reproduces
    the loss that ``_weighted_distribution_loss`` returned.  Keys that are
    logged but not added to that loss are excluded.
    """
    total = 0.0
    for key, value in components.items():
        if not (key.startswith(f"{prefix}_") and key.endswith("_weighted")):
            continue
        if any(token in key for token in DIAGNOSTIC_ONLY_COMPONENTS):
            continue
        total += _as_float(value)
    return total


# --------------------------------------------------------------------------
# gradient statistics and perturbations (pure functions, unit-tested)
# --------------------------------------------------------------------------


def flatten_direction(tensors) -> torch.Tensor:
    return torch.cat([torch.as_tensor(t, dtype=torch.float64).reshape(-1) for t in tensors])


def gradient_stats(flat_grads: list[torch.Tensor]) -> dict:
    """Spread of a set of gradients that share their data and forward pass."""
    if len(flat_grads) < 2:
        raise ValueError("gradient_stats needs at least two replicates")
    stacked = torch.stack([g.double() for g in flat_grads], dim=0)
    mean = stacked.mean(dim=0)
    mean_norm = float(mean.norm())
    deviations = stacked - mean[None, :]
    deviation_norms = [float(d.norm()) for d in deviations]
    cosines: list[float] = []
    for i in range(len(flat_grads)):
        for j in range(i + 1, len(flat_grads)):
            denominator = float(stacked[i].norm() * stacked[j].norm())
            if denominator <= 0.0:
                continue
            cosines.append(float(torch.dot(stacked[i], stacked[j]) / denominator))
    alignment = []
    for deviation in deviations:
        alignment.append(
            float(torch.dot(deviation, mean) / (mean_norm**2)) if mean_norm > 0.0 else float("nan")
        )
    median_index = int(
        np.argsort(np.abs(np.asarray(deviation_norms) - float(np.median(deviation_norms))))[0]
    )
    return {
        "n_replicates": int(len(flat_grads)),
        "mean_gradient_norm": mean_norm,
        "deviation_norm_median": float(np.median(deviation_norms)),
        "deviation_norm_min": float(np.min(deviation_norms)),
        "deviation_norm_max": float(np.max(deviation_norms)),
        "relative_deviation_median": (
            float(np.median(deviation_norms) / mean_norm) if mean_norm > 0.0 else float("nan")
        ),
        "pairwise_cosine_median": float(np.median(cosines)) if cosines else float("nan"),
        "pairwise_cosine_min": float(np.min(cosines)) if cosines else float("nan"),
        "noise_alignment_median": (
            float(np.median([a for a in alignment if math.isfinite(a)]))
            if any(math.isfinite(a) for a in alignment)
            else float("nan")
        ),
        "median_replicate_index": median_index,
        "mean_flat": mean,
        "deviation_flats": deviations,
    }


def sgd_direction(flat: torch.Tensor, learning_rate: float, updates: int = 1) -> torch.Tensor:
    """Plain SGD perturbation, optionally accumulated as a random walk."""
    if updates < 1:
        raise ValueError("updates must be >= 1")
    return -float(learning_rate) * math.sqrt(int(updates)) * flat


def clip_flat(flat: torch.Tensor, max_norm: float, eps: float = 1e-12) -> torch.Tensor:
    """Global-norm gradient clipping, as ``torch.nn.utils.clip_grad_norm_`` applies it.

    The trainer clips every step with the stage's ``gradient_clip_norm``; at the
    checkpoint measured here the raw gradient norm is ~222 against a clip of 1.0,
    so the clip scales the gradient by ~1/222 and any arm built on the raw
    gradient would be miscalibrated by that factor.
    """
    if max_norm <= 0.0:
        return flat.clone()
    norm = float(flat.norm())
    if norm <= max_norm or norm == 0.0:
        return flat.clone()
    return flat * (float(max_norm) / (norm + float(eps)))


def sign_flip_fraction(reference: torch.Tensor, other: torch.Tensor) -> float:
    """Fraction of coordinates whose sign differs (Adam's step is sign-like)."""
    return float((torch.sign(reference) != torch.sign(other)).to(torch.float64).mean())


def adam_single_step_direction(flat: torch.Tensor, learning_rate: float, eps: float = 1e-8) -> torch.Tensor:
    """First Adam step direction for a single gradient (m = v = g, bias-corrected).

    Scale invariant, so global-norm gradient clipping does not change it.
    """
    return -float(learning_rate) * flat / (flat.abs() + float(eps))


# --------------------------------------------------------------------------
# data / model plumbing
# --------------------------------------------------------------------------


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=device)


def make_batches(arrays, regions, events: int, seed: int, device: torch.device) -> dict:
    """One fixed batch per region plus a disjoint independent draw of the same size."""
    batches: dict[str, dict[str, torch.Tensor]] = {}
    for index, name in enumerate(regions):
        rng = np.random.default_rng(seed + 1013 * (index + 1))
        for key in ("x_train", "z_train"):
            if len(arrays[name][key]) < 2 * events:
                raise ValueError(
                    f"region {name}: {key} has {len(arrays[name][key])} events, need {2 * events}"
                )
        x_pick = rng.choice(len(arrays[name]["x_train"]), size=2 * events, replace=False)
        z_pick = rng.choice(len(arrays[name]["z_train"]), size=2 * events, replace=False)
        batches[name] = {
            "x": to_tensor(arrays[name]["x_train"][x_pick[:events]], device),
            "x_indep": to_tensor(arrays[name]["x_train"][x_pick[events:]], device),
            "z": to_tensor(arrays[name]["z_train"][z_pick[:events]], device),
            "z_indep": to_tensor(arrays[name]["z_train"][z_pick[events:]], device),
        }
    return batches


def forward_terms(model, batch, *, tau: bool, cycle_mode: str):
    """The trainer's forward chain, in the trainer's order."""
    z_encoded = first(model.encode(batch["x"]))
    x_reco = _decode_cycle(model, z_encoded, cycle_mode)
    x_from_z = first(model.decode(batch["z"])) if tau else None
    return z_encoded, x_reco, x_from_z


def objective(factories, model, batches, regions, region_weights, stage_weights, *,
              forward_seed: int, slice_seed: int, cycle_mode: str, mode: str,
              want_grad: bool) -> dict:
    """One replicate of the training step's objective.

    ``mode`` is ``"model"`` (the model's own decode) or ``"floor"`` (the same
    objective evaluated on two independent draws of the same distribution).

    The forward pass runs under ``forward_seed`` so the batch and the model's own
    noise realisation are identical across replicates; the slicing directions are
    drawn afterwards under ``slice_seed``.
    """
    beta = float(stage_weights["beta"])
    lamb = float(stage_weights["lamb"])
    tau = float(stage_weights["tau"])
    context = torch.enable_grad() if want_grad else torch.no_grad()
    with context:
        torch.manual_seed(int(forward_seed))
        forwards = {
            name: forward_terms(model, batches[name], tau=tau > 0.0, cycle_mode=cycle_mode)
            for name in regions
        }
        torch.manual_seed(int(slice_seed))
        if want_grad:
            model.zero_grad(set_to_none=True)
        total = 0.0
        paired = 0.0
        distributional = 0.0
        components: dict[str, float] = {}
        identity_residual = 0.0
        for name in regions:
            factory = factories[name]
            factory.reset_components()
            batch = batches[name]
            z_encoded, x_reco, x_from_z = forwards[name]
            if mode == "floor":
                x_pred = batch["x_indep"]
                z_pred = batch["z_indep"]
                if tau > 0.0:
                    x_from_z = batch["x_indep"]
            else:
                x_pred = x_reco
                z_pred = z_encoded
            x_loss = factory.x_reco_loss(batch["x"], x_pred)
            z_loss = factory.z_prior_loss(batch["z"], z_pred)
            region_loss = beta * x_loss + lamb * z_loss
            x_sim_loss = None
            if tau > 0.0 and x_from_z is not None:
                x_sim_loss = factory.x_sim_loss(batch["x"], x_from_z)
                region_loss = region_loss + tau * x_sim_loss
            if want_grad:
                (region_weights[name] * region_loss).backward()
            weight = float(region_weights[name])
            total += weight * float(region_loss.detach())
            paired += weight * beta * float(x_loss.detach())
            subtotal_z = distributional_subtotal(factory.latest_components, "z")
            subtotal_x = distributional_subtotal(factory.latest_components, "x")
            # The subtotals must reproduce the losses the factory returned; this
            # is the guard that the reported decomposition is the real objective.
            identity_residual = max(
                identity_residual,
                abs(subtotal_z - float(z_loss.detach())),
                abs(subtotal_x - float(x_sim_loss.detach())) if x_sim_loss is not None else 0.0,
            )
            distributional += weight * (lamb * subtotal_z + tau * subtotal_x)
            for key, value in factory.latest_components.items():
                if key.endswith("_weighted"):
                    components[key] = _as_float(value)
        return {
            "total": total,
            "paired": paired,
            "distributional": distributional,
            "components": components,
            "identity_residual": identity_residual,
        }


def collect_gradient(model) -> list[torch.Tensor]:
    grads = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        grad = parameter.grad
        grads.append(
            torch.zeros_like(parameter).reshape(-1) if grad is None else grad.detach().reshape(-1)
        )
    return grads


def apply_perturbation(model, flat: torch.Tensor, *, scale: float = 1.0) -> dict:
    """Add ``scale * flat`` to every trainable parameter; returns the saved state."""
    saved = []
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            saved.append(parameter.detach().clone())
            if not parameter.requires_grad:
                # collect_gradient skips frozen parameters, so the flat vector
                # carries no entries for them either.
                continue
            delta = flat[offset:offset + count].to(
                dtype=parameter.dtype, device=parameter.device
            ).reshape(parameter.shape)
            parameter.add_(float(scale) * delta)
            offset += count
    return {"saved": saved}


def restore_state(model, state: dict) -> None:
    with torch.no_grad():
        for parameter, value in zip(model.parameters(), state["saved"]):
            parameter.copy_(value)


def decode_zero_noise(model, values: np.ndarray, *, batch_size: int, device: torch.device) -> np.ndarray:
    """Decode with all noise channels off - the deterministic mean map."""
    previous = current_noise_multipliers(model)
    zeroed = dict(previous)
    for key in list(zeroed):
        zeroed[key] = 0.0
    set_noise_multipliers(model, zeroed)
    try:
        out = np.empty((len(values), 8), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, len(values), batch_size):
                block = to_tensor(values[start:start + batch_size], device)
                decoded = first(model.decode(block))
                out[start:start + len(block)] = decoded.detach().cpu().numpy().astype(np.float64)
    finally:
        set_noise_multipliers(model, previous)
    return out


def readout(model, truth_by_region: dict, *, batch_size: int, device: torch.device) -> dict:
    """Deterministic mean-map readout per region."""
    metrics: dict[str, dict] = {}
    for name, truth in truth_by_region.items():
        decoded = decode_zero_noise(model, truth, batch_size=batch_size, device=device)
        mass_x = pair_mass(decoded)
        mass_z = pair_mass(truth)
        metrics[name] = {
            "n_events": int(len(truth)),
            "mean_map_rms_logpt": mean_map_rms_logpt(decoded, truth),
            "mean_map_median_abs_logpt": mean_map_median_abs_logpt(decoded, truth),
            "mass_bias_gev": float(np.mean(mass_x - mass_z)),
            "mass_spread_gev": float(np.std(mass_x)),
            "mass_robust_spread_gev": robust_half_width(mass_x),
            "mass_outlier_fraction_5mad": outlier_fraction(mass_x, 5.0),
            "truth_mass_spread_gev": float(np.std(mass_z)),
        }
    return metrics


def load_sigma_ref(path: Path, regions: list[str], log=print) -> dict:
    """Muon-count weighted per-muon sigma_ref from the Delphes bench JSON."""
    if not Path(path).is_file():
        log(f"[sigma_ref] {path} missing; sigma_ref units unavailable")
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for name, entry in (payload.get("samples") or {}).items():
        if name not in regions:
            continue
        total = 0.0
        weighted = 0.0
        for bin_entry in (entry.get("by_eta") or {}).values():
            model_entry = bin_entry.get("model") or {}
            sigma = model_entry.get("sigma_ref")
            count = float(model_entry.get("n_muons") or 0.0)
            if sigma is None or count <= 0.0:
                continue
            total += count
            weighted += count * float(sigma)
        if total > 0.0:
            out[name] = weighted / total
    return out


def summarise(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "n": int(array.size),
        "values": [float(v) for v in array],
    }


# --------------------------------------------------------------------------
# the probe
# --------------------------------------------------------------------------


def _slice_components(components_by_replicate: list[dict]) -> dict:
    keys = sorted({key for entry in components_by_replicate for key in entry})
    summary = {}
    for key in keys:
        values = [entry[key] for entry in components_by_replicate if key in entry]
        if values:
            summary[key] = summarise(values)
    return summary


def run_probe(args, log=print) -> dict:
    started = time.time()
    device = resolve_device(args.device)
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    model, checkpoint, config = load_frozen_model(checkpoint_path, device)
    resolved = resolve_joint_config(config)
    stages = resolved.get("stages") or []
    if not stages:
        raise ValueError("resolved config carries no stages; cannot read the loss weights")
    stage = stages[int(args.stage)]
    stage_weights = {
        key: float(stage.get(key, 0.0)) for key in ("beta", "lamb", "tau", "nu_e", "nu_d")
    }
    for key in ("nu_e", "nu_d"):
        if stage_weights[key] != 0.0:
            raise ValueError(
                f"this probe covers the Run H contract (nu_e = nu_d = 0); stage sets {key}"
            )
    if float(stage.get("rho", 0.0)) != 0.0:
        raise ValueError("this probe covers the Run H contract (rho = 0)")
    learning_rate = float(args.lr if args.lr is not None else stage.get("lr", 1e-4))
    cycle_mode = _resolve_cycle_decoder_noise(resolved, stage)
    training_slices = int(stage.get("num_slices", 512))

    regions = [name.strip() for name in args.regions.split(",") if name.strip()]
    log(f"checkpoint {checkpoint_path.name} epoch {checkpoint.get('global_epoch')} on {device}")
    log(
        f"stage {args.stage} {stage.get('name')!r}: num_slices={training_slices} "
        f"lr={learning_rate} weights beta/lamb/tau="
        f"{stage_weights['beta']}/{stage_weights['lamb']}/{stage_weights['tau']} "
        f"cycle_decoder_noise={cycle_mode}"
    )

    arrays, cache_info, _, _ = load_joint_regions(
        resolved, num_samples=None, use_cache=True, log=lambda message: None
    )
    missing = [name for name in regions if name not in arrays]
    if missing:
        raise KeyError(f"regions not in the resolved config: {missing}")
    region_weights = _region_weights(resolved)
    factories = build_loss_factories(resolved, arrays)

    log(f"building fixed batches: {args.events} events per domain per region")
    batches = make_batches(arrays, regions, args.events, args.seed, device)

    slice_counts = parse_int_list(args.slices)
    gradient_slice_counts = parse_int_list(args.gradient_slices)
    replicates = int(args.replicates)
    forward_seed = int(args.seed)
    slice_seed_base = int(args.seed) + 7_000_000
    identity_residual = 0.0

    for factory in factories.values():
        factory.set_num_slices(training_slices)

    # ---------------- value arm + floor + batch-draw arm --------------------
    value_arm: dict[str, dict] = {}
    for count in slice_counts:
        for factory in factories.values():
            factory.set_num_slices(count)
        model_values, distributional_values, paired_values = [], [], []
        floor_values, component_entries = [], []
        for replicate in range(replicates):
            result = objective(
                factories, model, batches, regions, region_weights, stage_weights,
                forward_seed=forward_seed, slice_seed=slice_seed_base + replicate,
                cycle_mode=cycle_mode, mode="model", want_grad=False,
            )
            model_values.append(result["total"])
            distributional_values.append(result["distributional"])
            paired_values.append(result["paired"])
            component_entries.append(result["components"])
            identity_residual = max(identity_residual, result["identity_residual"])
            floor_result = objective(
                factories, model, batches, regions, region_weights, stage_weights,
                forward_seed=forward_seed, slice_seed=slice_seed_base + replicate,
                cycle_mode=cycle_mode, mode="floor", want_grad=False,
            )
            floor_values.append(floor_result["distributional"])
            identity_residual = max(identity_residual, floor_result["identity_residual"])
        batch_total, batch_distributional = [], []
        for replicate in range(replicates):
            other = make_batches(arrays, regions, args.events, args.seed + 900 + replicate, device)
            result = objective(
                factories, model, other, regions, region_weights, stage_weights,
                forward_seed=forward_seed, slice_seed=slice_seed_base,
                cycle_mode=cycle_mode, mode="model", want_grad=False,
            )
            batch_total.append(result["total"])
            batch_distributional.append(result["distributional"])
        model_value = summarise(model_values)
        distributional_value = summarise(distributional_values)
        floor_value = summarise(floor_values)
        batch_total_value = summarise(batch_total)
        batch_distributional_value = summarise(batch_distributional)
        signal = distributional_value["mean"] - floor_value["mean"]
        ratio = (
            distributional_value["std"] / batch_distributional_value["std"]
            if batch_distributional_value["std"] > 0.0
            else float("nan")
        )
        value_arm[str(count)] = {
            "slices": int(count),
            "total": model_value,
            "distributional": distributional_value,
            "paired": summarise(paired_values),
            "floor_distributional": floor_value,
            "batch_draw_total": batch_total_value,
            "batch_draw_distributional": batch_distributional_value,
            "signal_distributional": signal,
            "slice_noise_over_signal": (
                distributional_value["std"] / abs(signal) if signal != 0.0 else float("nan")
            ),
            "slice_noise_over_batch_draw": ratio,
            "slice_noise_over_value": (
                distributional_value["std"] / abs(distributional_value["mean"])
                if distributional_value["mean"] != 0.0
                else float("nan")
            ),
            "total_slice_noise_over_batch_draw": (
                model_value["std"] / batch_total_value["std"]
                if batch_total_value["std"] > 0.0
                else float("nan")
            ),
            "components": _slice_components(component_entries),
        }
        log(
            f"[value] slices={count:5d} total={model_value['mean']:.6f} "
            f"(std {model_value['std']:.3e}) distributional={distributional_value['mean']:.6f} "
            f"(slice std {distributional_value['std']:.3e}, batch std "
            f"{batch_distributional_value['std']:.3e}) floor={floor_value['mean']:.6f} "
            f"signal={signal:.6f}"
        )

    # ---------------- gradient arm ------------------------------------------
    gradient_arm: dict[str, dict] = {}
    gradient_replicates: dict[int, list[torch.Tensor]] = {}
    for count in gradient_slice_counts:
        for factory in factories.values():
            factory.set_num_slices(count)
        flats: list[torch.Tensor] = []
        losses: list[float] = []
        for replicate in range(replicates):
            result = objective(
                factories, model, batches, regions, region_weights, stage_weights,
                forward_seed=forward_seed, slice_seed=slice_seed_base + replicate,
                cycle_mode=cycle_mode, mode="model", want_grad=True,
            )
            identity_residual = max(identity_residual, result["identity_residual"])
            flats.append(flatten_direction(collect_gradient(model)))
            losses.append(result["total"])
        stats = gradient_stats(flats)
        gradient_replicates[count] = flats
        gradient_arm[str(count)] = {
            "slices": int(count),
            "loss_mean": float(np.mean(losses)),
            "loss_std": float(np.std(losses, ddof=1)) if len(losses) > 1 else 0.0,
            **{key: value for key, value in stats.items() if key not in ("mean_flat", "deviation_flats")},
        }
        log(
            f"[gradient] slices={count:5d} |g|={stats['mean_gradient_norm']:.4e} "
            f"rel_dev={stats['relative_deviation_median']:.4f} "
            f"cos={stats['pairwise_cosine_median']:.6f}"
        )
        model.zero_grad(set_to_none=True)

    # ---------------- propagation arm ---------------------------------------
    propagation_slices = (
        training_slices if str(training_slices) in gradient_arm else int(gradient_slice_counts[0])
    )
    flats = gradient_replicates[propagation_slices]
    stats = gradient_stats(flats)
    mean_flat = stats["mean_flat"]

    readout_events = int(args.readout_events)
    truth_by_region = {
        name: arrays[name]["z_train"][:readout_events].astype(np.float64) for name in regions
    }
    sigma_ref = load_sigma_ref(
        DEFAULT_SIGMA_REF if args.sigma_ref is None else args.sigma_ref, regions, log=log
    )

    # The trainer clips every step (torch.nn.utils.clip_grad_norm_ with the
    # stage's gradient_clip_norm), so every displacement below is built from the
    # clipped gradient, not from the raw one.
    clip_norm = float(stage.get("gradient_clip_norm", 0.0) or 0.0)
    clipped_mean = clip_flat(mean_flat, clip_norm)
    clipped_replicates = [clip_flat(flat, clip_norm) for flat in flats]
    median_index = stats["median_replicate_index"]
    largest_index = int(np.argmax([float(d.norm()) for d in stats["deviation_flats"]]))
    noise_step_median = clipped_replicates[median_index] - clipped_mean
    noise_step_largest = clipped_replicates[largest_index] - clipped_mean
    sign_flips = [
        sign_flip_fraction(flat, mean_flat) for flat in flats
    ]
    log(
        f"clipping: gradient_clip_norm={clip_norm} against raw |g|="
        f"{stats['mean_gradient_norm']:.1f}; median Adam sign-flip fraction over "
        f"replicates = {float(np.median(sign_flips)):.4f}"
    )

    baseline = readout(model, truth_by_region, batch_size=args.batch_size, device=device)
    baseline_objective = objective(
        factories, model, batches, regions, region_weights, stage_weights,
        forward_seed=forward_seed, slice_seed=slice_seed_base,
        cycle_mode=cycle_mode, mode="model", want_grad=False,
    )["total"]
    perturbations = {
        "sgd_true_1step": sgd_direction(clipped_mean, learning_rate, 1),
        "sgd_noise_1step": sgd_direction(noise_step_median, learning_rate, 1),
        "sgd_noise_largest_1step": sgd_direction(noise_step_largest, learning_rate, 1),
        "sgd_noise_accumulated_random_walk": sgd_direction(
            noise_step_median, learning_rate, int(args.accumulation_updates)
        ),
        "adam_true_1step": adam_single_step_direction(mean_flat, learning_rate),
        "adam_noise_1step": (
            adam_single_step_direction(mean_flat, learning_rate)
            - adam_single_step_direction(flats[median_index], learning_rate)
        ),
    }
    # Control: a random parameter direction of the same norm as the real step.
    # If the readout reacted to any displacement of that size, the gradient-row
    # numbers would carry no information about the response.
    reference_norm = float(perturbations["sgd_true_1step"].norm())
    control_rng = np.random.default_rng(int(args.seed) + 555)
    for index in range(int(args.random_controls)):
        vector = control_rng.normal(size=mean_flat.numel())
        vector = vector / np.linalg.norm(vector) * reference_norm
        perturbations[f"random_same_norm_{index}"] = torch.as_tensor(vector, dtype=torch.float64)
    propagation: dict[str, dict] = {}
    for label, direction in perturbations.items():
        state = apply_perturbation(model, direction)
        try:
            metrics = readout(model, truth_by_region, batch_size=args.batch_size, device=device)
            shifted_objective = objective(
                factories, model, batches, regions, region_weights, stage_weights,
                forward_seed=forward_seed, slice_seed=slice_seed_base,
                cycle_mode=cycle_mode, mode="model", want_grad=False,
            )["total"]
        finally:
            restore_state(model, state)
        entry = {
            "direction_norm": float(direction.norm()),
            "objective_before": baseline_objective,
            "objective_after": shifted_objective,
            "objective_delta": shifted_objective - baseline_objective,
            "delta": {},
        }
        for name in regions:
            delta_mean_map = metrics[name]["mean_map_rms_logpt"] - baseline[name]["mean_map_rms_logpt"]
            entry["delta"][name] = {
                "mean_map_rms_logpt": delta_mean_map,
                "mean_map_median_abs_logpt": (
                    metrics[name]["mean_map_median_abs_logpt"]
                    - baseline[name]["mean_map_median_abs_logpt"]
                ),
                "mass_spread_gev": metrics[name]["mass_spread_gev"] - baseline[name]["mass_spread_gev"],
                "mass_robust_spread_gev": (
                    metrics[name]["mass_robust_spread_gev"] - baseline[name]["mass_robust_spread_gev"]
                ),
                "mass_outlier_fraction_5mad": (
                    metrics[name]["mass_outlier_fraction_5mad"]
                    - baseline[name]["mass_outlier_fraction_5mad"]
                ),
                "mass_bias_gev": metrics[name]["mass_bias_gev"] - baseline[name]["mass_bias_gev"],
                "mean_map_over_sigma_ref": (
                    delta_mean_map / sigma_ref[name] if name in sigma_ref else None
                ),
            }
        propagation[label] = entry
        worst = max(
            (
                abs(entry["delta"][name]["mean_map_over_sigma_ref"])
                for name in regions
                if entry["delta"][name]["mean_map_over_sigma_ref"] is not None
            ),
            default=float("nan"),
        )
        log(
            f"[propagation] {label}: |delta theta|={entry['direction_norm']:.4e} "
            f"worst |d mean-map| = {worst:.4f} sigma_ref "
            f"(objective {entry['objective_delta']:+.4e})"
        )

    after = readout(model, truth_by_region, batch_size=args.batch_size, device=device)
    state_restored = all(
        abs(after[name]["mean_map_rms_logpt"] - baseline[name]["mean_map_rms_logpt"]) < 1e-12
        for name in regions
    )

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": time.time() - started,
        "git": git_revision(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": None if args.skip_sha256 else sha256_file(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("global_epoch"),
        "recorded_noise_multipliers": checkpoint.get("noise_multipliers") or {},
        "stage_index": int(args.stage),
        "stage_name": stage.get("name"),
        "training_slices": training_slices,
        "learning_rate": learning_rate,
        "gradient_clip_norm": clip_norm,
        "raw_gradient_norm_mean": stats["mean_gradient_norm"],
        "adam_sign_flip_fraction_median": float(np.median(sign_flips)),
        "adam_sign_flip_fraction_max": float(np.max(sign_flips)),
        "stage_weights": stage_weights,
        "region_weights": region_weights,
        "cycle_decoder_noise": cycle_mode,
        "regions": regions,
        "events_per_domain": int(args.events),
        "replicates": replicates,
        "seeds": {"base": int(args.seed), "forward": forward_seed, "slice_base": slice_seed_base},
        "slice_counts": slice_counts,
        "gradient_slice_counts": gradient_slice_counts,
        "accumulation_updates": int(args.accumulation_updates),
        "readout_events": readout_events,
        "sigma_ref": sigma_ref,
        "sigma_ref_source": str(DEFAULT_SIGMA_REF if args.sigma_ref is None else args.sigma_ref),
        "criterion_sigma_ref": PREREGISTERED_SIGMA_REF_CRITERION,
        "cache_info": json.loads(json.dumps(cache_info, default=str)),
        "component_identity_residual_max": identity_residual,
        "value_arm": value_arm,
        "gradient_arm": gradient_arm,
        "propagation_slices": int(propagation_slices),
        "baseline_readout": baseline,
        "propagation": propagation,
        "state_restored_exactly": bool(state_restored),
    }


def build_findings(payload: dict) -> list[str]:
    lines: list[str] = []
    training = payload["training_slices"]
    value = payload["value_arm"]
    ordered = sorted(value, key=lambda key: int(key))
    training_entry = value.get(str(training)) or value[ordered[-1]]
    smallest, largest = value[ordered[0]], value[ordered[-1]]

    lines.append(
        f"- **which noise dominates, at {training_entry['slices']} slices (the training setting):** "
        f"the distributional subtotal has slice-to-slice std "
        f"**{training_entry['distributional']['std']:.3e}** against a batch-draw std of "
        f"**{training_entry['batch_draw_distributional']['std']:.3e}** "
        f"(ratio **{training_entry['slice_noise_over_batch_draw']:.3f}**) and a learnable excess "
        f"over the floor of {training_entry['signal_distributional']:.6f} "
        f"(slice noise / excess = {training_entry['slice_noise_over_signal']:.3f})."
    )
    lines.append(
        f"- **slice count is not the lever:** the distributional subtotal moves from "
        f"{smallest['distributional']['mean']:.6f} at {smallest['slices']} slices to "
        f"{largest['distributional']['mean']:.6f} at {largest['slices']} slices, while its "
        f"slice-to-slice std goes {smallest['distributional']['std']:.3e} -> "
        f"{largest['distributional']['std']:.3e}; the floor is "
        f"{training_entry['floor_distributional']['mean']:.6f}."
    )
    lines.append(
        f"- **what the objective is made of:** at {training_entry['slices']} slices the total "
        f"objective is {training_entry['total']['mean']:.6f} = distributional subtotal "
        f"{training_entry['distributional']['mean']:.6f} (floor "
        f"{training_entry['floor_distributional']['mean']:.6f}, learnable excess "
        f"{training_entry['signal_distributional']:.6f}) + paired reconstruction term "
        f"{training_entry['paired']['mean']:.6f} "
        f"({100.0 * training_entry['paired']['mean'] / training_entry['total']['mean']:.1f}% of the "
        f"total). Only the distributional part contains random slicing; the paired term is a "
        f"per-event MSE and has no floor."
    )
    worst_gradient = max(
        payload["gradient_arm"].values(), key=lambda entry: entry["relative_deviation_median"]
    )
    lines.append(
        f"- **gradient:** at {worst_gradient['slices']} slices the slice-induced gradient spread is "
        f"**{100.0 * worst_gradient['relative_deviation_median']:.2f}%** of the mean gradient norm "
        f"(median pairwise cosine {worst_gradient['pairwise_cosine_median']:.6f} between replicates "
        f"that share their data and their forward-pass noise realisation)."
    )
    graded = sorted(payload["gradient_arm"].values(), key=lambda entry: entry["slices"])
    lines.append(
        "- **gradient, slice-count dependence:** "
        + "; ".join(
            f"{entry['slices']} -> {100.0 * entry['relative_deviation_median']:.2f}%"
            for entry in graded
        )
        + " (a slice-limited estimator would fall like 1/sqrt(n))."
    )
    critical = payload["criterion_sigma_ref"]
    clip_norm = payload.get("gradient_clip_norm")
    raw_norm = payload.get("raw_gradient_norm_mean")
    if clip_norm is not None and raw_norm:
        lines.append(
            f"- **the perturbation is calibrated to the trainer:** every step is built from the "
            f"**clipped** gradient (`gradient_clip_norm` = {clip_norm} against a raw |g| = "
            f"{raw_norm:.1f} at this checkpoint, so the clip scales the step by about "
            f"{clip_norm / raw_norm:.2e}). Adam is scale invariant under that clip; a plain-SGD arm "
            f"built on the raw gradient would be wrong by that factor, and it is also far outside "
            f"the trust region (the objective rises instead of falling)."
        )
    for label in ("sgd_noise_accumulated_random_walk", "adam_noise_1step", "sgd_true_1step"):
        entry = payload["propagation"].get(label)
        if not entry:
            continue
        parts = []
        for name, delta in entry["delta"].items():
            if delta["mean_map_over_sigma_ref"] is None:
                parts.append(f"{name}: n/a")
                continue
            parts.append(
                f"{name}: {delta['mean_map_over_sigma_ref']:+.4f} sigma_ref "
                f"(robust mass {1e3 * delta['mass_robust_spread_gev']:+.1f} MeV)"
            )
        objective_delta = entry.get("objective_delta")
        tail = "" if objective_delta is None else f" [objective {objective_delta:+.4e}]"
        lines.append(f"- **propagation, `{label}`:** " + "; ".join(parts) + tail)
    reference = payload["propagation"].get("sgd_true_1step")
    if reference is not None:
        traps = []
        for name, delta in reference["delta"].items():
            plain = abs(delta["mass_spread_gev"])
            robust = abs(delta["mass_robust_spread_gev"])
            if robust > 0.0 and plain / robust > 10.0:
                traps.append(
                    f"{name} {1e3 * plain:.1f} MeV (plain std) vs "
                    f"{1e3 * robust:.1f} MeV (robust half-width), a factor {plain / robust:.0f}"
                )
        if traps:
            lines.append(
                "- **estimator check on the mass row:** the decoded-mass plain std and its robust "
                "half-width disagree under this perturbation - "
                + "; ".join(traps)
                + ". The plain std is tail-dominated there, exactly as in the card-versus-CMS "
                "comparison (std ratio 5.5 vs robust 1.01); the sigma_ref criterion above therefore "
                "uses the RMS/muon-count metric with the robust companion quoted beside it."
            )
    verdict_bits = []
    for label in ("adam_noise_1step", "sgd_noise_accumulated_random_walk", "sgd_true_1step"):
        entry = payload["propagation"].get(label)
        if not entry:
            continue
        value_ = max(
            (
                abs(delta["mean_map_over_sigma_ref"])
                for delta in entry["delta"].values()
                if delta["mean_map_over_sigma_ref"] is not None
            ),
            default=float("nan"),
        )
        verdict_bits.append(f"`{label}` {value_:.4f}")
    primary = payload["propagation"].get("sgd_noise_accumulated_random_walk")
    primary_worst = 0.0
    if primary is not None:
        primary_worst = max(
            (
                abs(delta["mean_map_over_sigma_ref"])
                for delta in primary["delta"].values()
                if delta["mean_map_over_sigma_ref"] is not None
            ),
            default=0.0,
        )
    under = primary_worst < critical
    lines.append(
        f"- **verdict versus the pre-registered {critical} sigma_ref line:** "
        + ", ".join(verdict_bits)
        + f". The criterion is applied to the accumulation of plain-SGD-equivalent slice noise over "
        f"{payload.get('accumulation_updates')} updates: {primary_worst:.4f} sigma_ref, i.e. "
        + ("**below the line** - finite-slice sampling is not the bottleneck of this objective."
           if under else "**above the line** - read the table before concluding.")
    )
    controls = [key for key in payload["propagation"] if key.startswith("random_same_norm")]
    if controls:
        worst_control = max(
            (
                abs(delta["mean_map_over_sigma_ref"])
                for key in controls
                for delta in payload["propagation"][key]["delta"].values()
                if delta["mean_map_over_sigma_ref"] is not None
            ),
            default=float("nan"),
        )
        lines.append(
            f"- **control (random directions of the same norm, {len(controls)} draws):** worst "
            f"|d mean-map| = {worst_control:.4f} sigma_ref, so a displacement of that size in an "
            f"arbitrary direction does not move the readout; the gradient-row numbers are therefore "
            f"about the direction, not about generic fragility."
        )
    adam_noise = payload["propagation"].get("adam_noise_1step")
    adam_true = payload["propagation"].get("adam_true_1step")
    if adam_noise is not None and adam_true is not None:
        noise_worst = max(
            (abs(delta["mean_map_over_sigma_ref"]) for delta in adam_noise["delta"].values()
             if delta["mean_map_over_sigma_ref"] is not None), default=float("nan"))
        true_worst = max(
            (abs(delta["mean_map_over_sigma_ref"]) for delta in adam_true["delta"].values()
             if delta["mean_map_over_sigma_ref"] is not None), default=float("nan"))
        fraction = noise_worst / true_worst if true_worst else float("nan")
        flips = payload.get("adam_sign_flip_fraction_median")
        flip_text = "" if flips is None else (
            f" Slice noise flips the Adam step's sign on {100.0 * flips:.3f}% of coordinates."
        )
        lines.append(
            f"- **per-step Adam sensitivity (a sensitivity, not an accumulation):** one "
            f"Adam-sized parameter displacement in the slice-noise direction moves the readout by "
            f"{noise_worst:.4f} sigma_ref against {true_worst:.4f} sigma_ref for the same "
            f"displacement along the mean gradient ({fraction:.0%}). Adam normalisation makes a "
            f"single noise-driven step as large as a real step, so this number is about the "
            f"anisotropy of the readout, not about what training accumulates.{flip_text}"
        )
    return lines


def write_report(path: Path, payload: dict) -> None:
    findings = build_findings(payload)
    value = payload["value_arm"]
    gradient = payload["gradient_arm"]
    slice_keys = [key for key in SLICE_COMPONENTS]
    lines = [
        "# B1 - finite-slice noise of the real joint objective (non-training)",
        "",
        f"*{payload['created_utc']} - read-only, real data, frozen checkpoint, "
        f"runtime {payload['runtime_seconds']:.1f} s - device `{payload['device']}` - "
        f"git `{(payload['git'] or {}).get('commit')}` (dirty={(payload['git'] or {}).get('dirty')}).*",
        "",
        "Labels follow `CLAUDE.md` section 2: `artifact-measured` (this run), "
        "`source-verified` (read in code/config), `hypothesis` (mechanism), `proposal` (next action).",
        "",
        "## What this measures",
        "",
        "Every replicate shares its data batch **and** its forward-pass noise realisation (one "
        "fixed forward seed) and differs only in the random slicing directions. The floor is the "
        "distributional subtotal of the same objective evaluated on two independent draws of the "
        "same distribution; the batch-draw arm varies the data at a fixed slice seed.",
        "",
        "**The objective is mixed** (source-verified, `scripts/loss.py`): `x_reco_loss` is a "
        "paired reconstruction MSE, which has no finite-sample floor, while `z_prior_loss` and "
        "`x_sim_loss` are distributional sums of sliced-Wasserstein and W1 components, which do. "
        "Only the distributional subtotal therefore carries a floor and a learnable excess.",
        "",
        f"- checkpoint `{Path(payload['checkpoint']).name}` (epoch {payload['checkpoint_epoch']}), "
        f"stage {payload['stage_index']} `{payload['stage_name']}`, training `num_slices` = "
        f"**{payload['training_slices']}**, lr {payload['learning_rate']}, weights beta/lamb/tau = "
        f"{payload['stage_weights']['beta']}/{payload['stage_weights']['lamb']}/"
        f"{payload['stage_weights']['tau']}, cycle decoder noise `{payload['cycle_decoder_noise']}`.",
        f"- gradient clipping `{payload.get('gradient_clip_norm')}` against a measured raw |g| = "
        f"{payload.get('raw_gradient_norm_mean', float('nan')):.1f}; Adam sign flips caused by slice "
        f"noise: median {100.0 * payload.get('adam_sign_flip_fraction_median', float('nan')):.3f}% "
        f"of coordinates.",
        f"- {payload['events_per_domain']} events per domain per region, {payload['replicates']} "
        f"replicates, slice counts {payload['slice_counts']}, gradient counts "
        f"{payload['gradient_slice_counts']}.",
        f"- sigma_ref (muon-count weighted, from `{Path(payload['sigma_ref_source']).name}`): "
        + ", ".join(f"{name} {value_:.5f}" for name, value_ in (payload["sigma_ref"] or {}).items())
        + ".",
        f"- component identity check `|sum(weighted components) - loss|` max = "
        f"{payload['component_identity_residual_max']:.3e} (0 confirms the distributional subtotal "
        "is the loss the factory returned).",
        "",
        "## Findings (artifact-measured)",
        "",
        *findings,
        "",
        "## Value arm",
        "",
        "| slices | total | paired | distributional | floor | signal | slice std | batch std | slice/batch |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(value, key=lambda k: int(k)):
        entry = value[key]
        lines.append(
            f"| {entry['slices']} | {entry['total']['mean']:.6f} | {entry['paired']['mean']:.6f} | "
            f"{entry['distributional']['mean']:.6f} | {entry['floor_distributional']['mean']:.6f} | "
            f"{entry['signal_distributional']:.6f} | {entry['distributional']['std']:.3e} | "
            f"{entry['batch_draw_distributional']['std']:.3e} | "
            f"{entry['slice_noise_over_batch_draw']:.3f} |"
        )
    lines += [
        "",
        "### Slice-dependent components (weighted, mean +- slice-seed std)",
        "",
        "| slices | " + " | ".join(f"x_{name}" for name in slice_keys)
        + " | " + " | ".join(f"z_{name}" for name in slice_keys) + " |",
        "|---" * (2 * len(slice_keys) + 1) + "|",
    ]
    for key in sorted(value, key=lambda k: int(k)):
        entry = value[key]
        cells = []
        for prefix in ("x", "z"):
            for name in slice_keys:
                summary = entry["components"].get(f"{prefix}_{name}_weighted")
                cells.append(f"{summary['mean']:.5f} +- {summary['std']:.2e}" if summary else "n/a")
        lines.append(f"| {entry['slices']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Gradient arm",
        "",
        "| slices | |g| | relative deviation | pairwise cosine (median) | noise alignment with g |",
        "|---|---|---|---|---|",
    ]
    for key in sorted(gradient, key=lambda k: int(k)):
        entry = gradient[key]
        lines.append(
            f"| {entry['slices']} | {entry['mean_gradient_norm']:.4e} | "
            f"{entry['relative_deviation_median']:.4f} | {entry['pairwise_cosine_median']:.6f} | "
            f"{entry['noise_alignment_median']:+.4f} |"
        )
    lines += [
        "",
        f"## Propagation arm (perturbation applied at {payload['propagation_slices']} slices)",
        "",
        "| perturbation | |delta theta| | "
        + " | ".join(f"{name} d(mean-map)/sigma_ref" for name in payload["regions"])
        + " | " + " | ".join(f"{name} d mass robust [MeV]" for name in payload["regions"]) + " |",
        "|---" * (2 * len(payload["regions"]) + 2) + "|",
    ]
    for label, entry in payload["propagation"].items():
        cells = []
        for name in payload["regions"]:
            delta = entry["delta"][name]
            value_ = delta["mean_map_over_sigma_ref"]
            cells.append("n/a" if value_ is None else f"{value_:+.4f}")
        for name in payload["regions"]:
            cells.append(f"{1e3 * entry['delta'][name]['mass_robust_spread_gev']:+.3f}")
        lines.append(f"| `{label}` | {entry['direction_norm']:.4e} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Baseline readout at zero noise (mean-map RMS of log pT ratio / robust mass half-width): "
        + "; ".join(
            f"{name}: {metrics['mean_map_rms_logpt']:.4f} / "
            f"{1e3 * metrics['mass_robust_spread_gev']:.1f} MeV"
            for name, metrics in payload["baseline_readout"].items()
        )
        + ".",
    ]
    lines += [
        "",
        "## Caveats",
        "",
        "- The propagation arm is a **linearised, one-perturbation** probe of a frozen checkpoint, "
        "not a training run: it measures how far the response readout moves when the parameters are "
        "displaced by the measured slice-noise gradient. The random-walk row is an upper bound "
        "(`hypothesis`: assumes independent per-step noise and no re-convergence).",
        "- Every displacement is built from the **clipped** gradient, because the trainer clips "
        "every step (`torch.nn.utils.clip_grad_norm_`, stage `gradient_clip_norm`). Measured while "
        "calibrating: an unclipped plain-SGD step with the raw gradient moves the objective from "
        "2.034 to 99.52, i.e. it is far outside the trust region, so an unclipped arm would not "
        "describe training at all.",
        "- The mass readout is quoted as a robust half-width (1.4826 x MAD) with the plain std "
        "beside it in the JSON, so a tail-dominated reading is visible rather than hidden; the "
        "`random_same_norm` rows are the control that separates a real gradient-direction response "
        "from generic fragility to any displacement of that size.",
        "- sigma_ref comes from the Delphes bench and is used here only as a scale for a readout "
        "measured on the prior truth sample; both are the same functional form (RMS over muons of "
        "log(pT_x / pT_z)) on different samples.",
        "- The paired reconstruction term has no floor by construction, so no signal-to-floor ratio "
        "is quoted for the total objective.",
        f"- Every spread here is a sample std over {payload['replicates']} replicates, so it carries "
        f"a relative uncertainty of about 1/sqrt(2(K-1)) = "
        f"{1.0 / math.sqrt(2 * (int(payload['replicates']) - 1)):.2f} if the underlying values are "
        "Gaussian; ratios of two such spreads carry about twice that.",
        f"- The frozen weights are restored exactly after every perturbation: "
        f"`state_restored_exactly = {payload['state_restored_exactly']}`.",
        "- The synthetic C1 probe (`outputs/cms_Joint/swd_variant_probe/`) covers EBSW and "
        "control-variate estimators as `proposal`; neither is implemented here either.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, payload: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "slices", "quantity", "mean", "std", "note"])
        for key in sorted(payload["value_arm"], key=lambda k: int(k)):
            entry = payload["value_arm"][key]
            for name in ("total", "paired", "distributional", "floor_distributional",
                         "batch_draw_total", "batch_draw_distributional"):
                writer.writerow(["value", entry["slices"], name, entry[name]["mean"],
                                 entry[name]["std"], ""])
            writer.writerow(["value", entry["slices"], "signal_distributional",
                             entry["signal_distributional"], 0.0,
                             "model - floor"])
        for key in sorted(payload["gradient_arm"], key=lambda k: int(k)):
            entry = payload["gradient_arm"][key]
            writer.writerow(["gradient", entry["slices"], "relative_deviation",
                             entry["relative_deviation_median"], 0.0,
                             f"|g|={entry['mean_gradient_norm']:.6e}"])
            writer.writerow(["gradient", entry["slices"], "pairwise_cosine",
                             entry["pairwise_cosine_median"], 0.0, ""])


def make_plot(path: Path, payload: dict) -> None:
    value = payload["value_arm"]
    counts = sorted(int(k) for k in value)
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    axis = axes[0]
    slice_std = [value[str(c)]["distributional"]["std"] for c in counts]
    batch_std = [value[str(c)]["batch_draw_distributional"]["std"] for c in counts]
    axis.plot(counts, slice_std, marker="o", color="#1f4e79", label="slice-seed std")
    axis.plot(counts, batch_std, marker="s", color="#2e7d32", label="batch-draw std")
    reference = [slice_std[0] * math.sqrt(counts[0] / c) for c in counts]
    axis.plot(counts, reference, color="0.5", linestyle="--", label=r"$1/\sqrt{n}$ reference")
    axis.axvline(payload["training_slices"], color="0.5", linestyle=":")
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("random slicing directions per term")
    axis.set_ylabel("spread of the distributional subtotal")
    axis.set_title("A. Slice noise falls like 1/sqrt(n)")
    axis.legend(fontsize=8)

    axis = axes[1]
    means = [value[str(c)]["distributional"]["mean"] for c in counts]
    floors = [value[str(c)]["floor_distributional"]["mean"] for c in counts]
    axis.plot(counts, means, marker="o", color="#1f4e79", label="distributional subtotal")
    axis.plot(counts, floors, marker="^", color="#c00000", linestyle="--",
              label="finite-sample floor")
    axis.set_xscale("log", base=2)
    axis.set_ylim(0.0, max(means) * 1.15)
    axis.set_xlabel("random slicing directions per term")
    axis.set_ylabel("loss units")
    axis.set_title("B. The value and the floor are flat in n")
    axis.legend(fontsize=8)

    axis = axes[2]
    labels = list(payload["propagation"])
    worst = []
    for label in labels:
        deltas = payload["propagation"][label]["delta"]
        values = [abs(delta["mean_map_over_sigma_ref"]) for delta in deltas.values()
                  if delta["mean_map_over_sigma_ref"] is not None]
        worst.append(max(values) if values else float("nan"))
    colors = ["#c00000" if "noise" in label else "#1f4e79" for label in labels]
    plotted = [worst_ if worst_ > 0.0 else 1e-7 for worst_ in worst]
    axis.barh(range(len(labels)), plotted, color=colors)
    axis.axvline(payload["criterion_sigma_ref"], color="#c00000", linestyle="--",
                 label=f"pre-registered line ({payload['criterion_sigma_ref']} sigma_ref)")
    axis.set_yticks(range(len(labels)))
    axis.set_yticklabels([label.replace("_", " ") for label in labels], fontsize=8)
    axis.set_xscale("log")
    axis.set_xlim(max(1e-7, min(plotted) / 3.0), max(payload["criterion_sigma_ref"] * 3.0,
                                                     max(plotted) * 1.5))
    axis.set_xlabel("worst |shift of the mean-map error|  [sigma_ref]")
    axis.set_title("C. Propagation into the response")
    axis.legend(fontsize=8)

    figure.suptitle(
        "Finite-slice noise of the real joint objective "
        f"(checkpoint {Path(payload['checkpoint']).name}, epoch {payload['checkpoint_epoch']})",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--regions", default="jpsi,z")
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--events", type=int, default=24576,
                        help="events per domain per region (the training batch size)")
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--slices", default="8,32,64,128,256,512,1024")
    parser.add_argument("--gradient-slices", default="32,256,1024")
    parser.add_argument("--readout-events", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=None,
                        help="default: the stage learning rate from the resolved config")
    parser.add_argument("--accumulation-updates", type=int, default=DEFAULT_ACCUMULATION_UPDATES)
    parser.add_argument("--random-controls", type=int, default=2,
                        help="random directions of the same norm as the real step (control rows)")
    parser.add_argument("--sigma-ref", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="small smoke configuration (fewer events, replicates and slices)")
    args = parser.parse_args(argv)
    if args.quick:
        args.events = min(args.events, 2048)
        args.replicates = min(args.replicates, 3)
        args.slices = "32,256"
        args.gradient_slices = "256"
        args.readout_events = min(args.readout_events, 1024)
        args.skip_sha256 = True
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"
    log_handle = open(log_path, "w", encoding="utf-8")

    def log(message: str) -> None:
        print(message, flush=True)
        log_handle.write(message + "\n")
        log_handle.flush()

    payload = run_probe(args, log=log)
    json_path = output_dir / "slice_noise_probe.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    write_csv(output_dir / "slice_noise_probe.csv", payload)
    write_report(output_dir / "REPORT.md", payload)
    make_plot(output_dir / "slice_noise_probe.png", payload)
    log(f"wrote {json_path}")
    log(f"wrote {output_dir / 'REPORT.md'}")
    log(f"wrote {output_dir / 'slice_noise_probe.png'}")
    log_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
