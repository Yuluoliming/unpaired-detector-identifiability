#!/usr/bin/env python
"""Q1 of the known-K information programme: unpaired (0 % pairing) identifiability.

Contract: ``docs/known_k_information_plan_2026-10-17.md`` section 3 Q1 (owner:
teammate ``unpaired``).  Data + metric contract: ``scripts_bench/bench_common.py``
(imported, never forked here).  Bench: the P1a paired Delphes pilot, which is
**Delphes 3.5.1 with a fixed card, not CMS** - no number here is a CMS measurement.

What this script measures
-------------------------
Trains a sliced-Wasserstein autoencoder on the two **marginals only** - the truth
sample and the reco sample, with no pair correspondence - for each of ``jpsi``,
``upsilon1s``, ``z`` and each training seed (0, 1, 2).  Each step draws one truth
train batch and one independent reco train batch and minimises

    SWD(E(reco), truth) + SWD(D(truth), reco)

where SWD is the exact sliced-Wasserstein-1 (mean over random unit projections of
the exact equal-count 1-D W1).  Training split 0 marginals only; validation split
1 marginals only (early stop on the val SWD); split 2 only for the final reads.

**Two models, because the pre-declared plain MLP was measured to fail.**

* ``anchored`` (primary, fixed after the probe): residual maps started EXACTLY at
  identity, ``E(x) = x + g(x)``, ``D(z) = z + f(z)`` (last layers zero-initialised),
  plus a learned bounded per-muon log-pT amplitude
  ``s(z) = sigma_max * sigmoid(head(z))`` applied as a full 4-momentum scale
  ``exp(-s^2/2 + s * eps)`` per muon.  This is the response family the project
  itself uses (identity mean map + learned diagonal amplitude; memory 1.48-1.50)
  and it starts at the near-optimal baseline instead of at a random point.
* ``plain`` (pre-declared control): plain deterministic MLPs ``E: 8 -> 8``,
  ``D: 8 -> 8``, deterministic.  With the honest disjoint-batch protocol it
  reaches the identity-level value of the marginal objective (decoder term
  0.0469/0.0440/0.0487 against identity 0.0476 and floor 0.0479 for jpsi), yet
  its decoded response is 4-36x wrong in injected width and its decoded
  pair-mass marginal is 100x+ the finite-sample floor.  That is a
  **non-identifiability** result, not a failed optimisation; an earlier probe
  reading of "local minimum worse than identity" was a bias of an overlapping-
  batch protocol and is corrected here.

A model-independent **known-answer sensitivity panel** is measured as well: the
value of the training objective for the declared card response at amplitude
factors ``k = 0 .. 3``, for wrong |eta|-dependencies, and for 30 % common-mode
muon noise, always against the two-independent-sample floor.  This quantifies
what the marginal objective can see of the declared response at all.

Pre-declared reads (fixed in the plan before any result), answered for every
sample x seed and every failed configuration kept:

1. **Encoder** on held-out paired test events: ``bench_common.normalised_error``
   of ``E(reco)`` vs IDENTITY / GLOBAL SHIFT / MEAN PREDICTOR from
   ``bench_common.reference_panel(train, test)``, per sample per seed, and the
   fraction of (sample, seed) cells beating identity.
2. **Decoder response recovery** against the declared card law
   ``log(pT_reco/pT_truth) ~ N(-s^2/2, s^2)`` in (|eta|, pT) cells, measured on
   the replay split 2 by applying the learned decoder to replay truth: learned/card
   scatter ratio per cell, mean bias, and the mu-/mu+ residual correlation
   (factorisation).  For the anchored model the learned amplitude ``s(z)`` is also
   compared to the card sigma directly (no sampling noise).
3. **Known-answer baselines** for the same response metric: identity decoder
   (``D(z) = z``) and card decoder (the declared law applied to ``z``), plus the
   bench's own Delphes reco realisation and a flat-sigma control.

Supplementary measurements (labelled as such, not pre-declared reads): the
objective-value panel for identity / card / learned decoders on the training
protocol with two-independent-sample floors; a mass-marginal fit panel with
W1/KS + identity + finite-sample floor + ``bench_common.gauge`` (``CLAUDE.md``
section 4); a large-sample cross-check of the decoder read on the paired test
split; and the four-event raw-space printout that diagnosed the probe.

Standardisation: one shared ``bench_common.Standardizer`` fitted with
``fit_pooled`` on the **train-split truth and reco marginals**; all reported
metrics are in raw (inverse-transformed) space.

Card-comparison convention (Lead note, 2026-10-17): the declared per-muon
resolution ``s`` varies strongly with |eta| and the muon |eta| distribution fills
the high bins, so a POOLED ratio against a single card ``s`` is eta-mixed.  This
script therefore NEVER pools ``s``: every card comparison is per (|eta|, pT) cell,
and the audit's per-muon ``z = (log(pT_reco/pT_truth) + s^2/2) / s`` is reported
as ``std(z)`` pooled - never ``std(residual)/mean(s)``.

Labels (``CLAUDE.md`` section 2): every number written here is
``artifact-measured`` on the known-K Delphes bench.  Predictions quoted in
RESULTS.md are ``hypothesis``; proposed next actions are ``proposal``.

Commands::

    # self-check (1000-event train subset, 10 epochs, CPU, assertions; writes
    # only <output-dir>/selfcheck.json)
    conda run --no-capture-output -n cms python scripts_bench/known_k_unpaired.py --mode self-check --device cpu

    # full run (both models, 3 samples x 3 seeds)
    conda run --no-capture-output -n cms python scripts_bench/known_k_unpaired.py --mode full --device cpu

Hard rules honoured: new files only; nothing outside this script and the
``outputs/cms_Joint/bench_information/unpaired/`` directory is written; ``data/``,
existing checkpoints, existing run directories, ``memory.md``, ``CLAUDE.md`` and
``bench_common.py`` are never modified.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# CPU-thread cap agreed with the Lead (2026-10-17): the bench jobs were
# saturating all 32 cores and starving the CMS seed training's data loader.
# Set the BLAS/OpenMP environment before numpy/torch are imported so the cap is
# actually honoured; explicit env vars from the caller win (setdefault).
for _thread_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_thread_key, "4")

import numpy as np
import torch
from torch import nn

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_common as bc  # noqa: E402

TRACK = "Q1_unpaired"
CONTRACT = "docs/known_k_information_plan_2026-10-17.md section 3 Q1"
DEFAULT_OUTPUT = bc.RESULTS_ROOT / "unpaired"

# ------------------------------------------------------------------ read design
# (|eta|, pT) cells for the decoder-response read: the |eta| bins are the card's
# declared bins, the pT bins are the ones the project already uses (memory 1.51).
ETA_EDGES: tuple[float, ...] = (0.0, 0.5, 1.5, 2.5)
PT_EDGES: tuple[float, ...] = (2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 40.0, math.inf)
PT_LABELS = ("2-3", "3-4", "4-6", "6-9", "9-14", "14-40", "40+")
# A cell enters pooled summary statistics only with this many replay truth events:
# the learned decoder's per-cell scatter then has a finite-sample error of about
# 1/sqrt(2 * 2 * n_events).  All cells are still reported (empty ones with n = 0).
CELL_MIN_EVENTS = 20
CELL_MIN_ROWS = 4
ENVELOPE_ETA = 2.4
ENVELOPE_PT = 2.0
MODEL_TYPES = ("anchored", "plain")


# ------------------------------------------------------------------------- utils
def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    print(message, flush=True)


def _clean(value):
    """JSON-safe copy: numpy types -> Python, non-finite floats -> None."""
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    return value


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def mean_or_none(values):
    values = [v for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def se_or_none(values):
    values = [v for v in values if v is not None and math.isfinite(float(v))]
    if len(values) < 2:
        return None
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or len(a) != len(b):
        return None
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))


# ------------------------------------------------------------------ SWD pieces
def unit_projections(dim: int, n_proj: int, generator: torch.Generator) -> torch.Tensor:
    """(dim, n_proj) random unit projections, drawn on CPU for device independence."""
    matrix = torch.randn(dim, n_proj, generator=generator, dtype=torch.float32)
    return matrix / matrix.norm(dim=0, keepdim=True).clamp_min(1e-12)


def sliced_w1(a: torch.Tensor, b: torch.Tensor, projections: torch.Tensor) -> torch.Tensor:
    """Exact sliced-Wasserstein-1 with EQUAL sample counts, mean of sorted quantiles."""
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"SWD needs equal counts, got {a.shape[0]} and {b.shape[0]}")
    proj = projections.to(a.device)
    pa = torch.sort(a @ proj, dim=0).values
    pb = torch.sort(b @ proj, dim=0).values
    return (pa - pb).abs().mean()


def sliced_w1_numpy(a: np.ndarray, b: np.ndarray, projections: torch.Tensor) -> float:
    return float(
        sliced_w1(
            torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32),
            torch.as_tensor(np.ascontiguousarray(b), dtype=torch.float32),
            projections,
        )
    )


class MLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int = 128, n_layers: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = d_in
        for _ in range(n_layers):
            layers.append(nn.Linear(last, hidden))
            layers.append(nn.SiLU())
            last = hidden
        layers.append(nn.Linear(last, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _zero_last_layer(module: MLP) -> None:
    with torch.no_grad():
        module.net[-1].weight.zero_()
        module.net[-1].bias.zero_()


class PlainAutoencoder(nn.Module):
    """Pre-declared control: plain deterministic MLPs ``E: 8->8``, ``D: 8->8``."""

    name = "plain"

    def __init__(self, dim: int = 8, hidden: int = 128, n_layers: int = 3) -> None:
        super().__init__()
        self.encoder = MLP(dim, dim, hidden, n_layers)
        self.decoder = MLP(dim, dim, hidden, n_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode_mean(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def decode(self, z: torch.Tensor, eps=None) -> torch.Tensor:
        return self.decoder(z)


class AnchoredAutoencoder(nn.Module):
    """Fixed model: identity-anchored mean maps + learned per-muon log-pT amplitude.

    ``E(x) = x + g(x)`` and ``D_mean(z) = z + f(z)`` start EXACTLY at identity
    (zero last layers).  The stochastic channel is
    ``s(z) = sigma_max * sigmoid(head(z))`` per muon, applied as a full 4-momentum
    scale ``exp(-s^2/2 + s*eps)`` (so ``log(pT_out/pT_in) = -s^2/2 + s*eps``
    exactly, the declared card form).  Bounded, physics-parameterised, and the
    response family the project itself uses.
    """

    name = "anchored"

    def __init__(
        self,
        dim: int = 8,
        hidden: int = 128,
        n_layers: int = 3,
        sigma_max: float = 0.2,
        sigma_init: float = 0.01,
    ) -> None:
        super().__init__()
        self.encoder_residual = MLP(dim, dim, hidden, n_layers)
        self.decoder_mean_residual = MLP(dim, dim, hidden, n_layers)
        self.decoder_sigma_head = MLP(dim, 2, hidden, n_layers)
        self.sigma_max = float(sigma_max)
        _zero_last_layer(self.encoder_residual)
        _zero_last_layer(self.decoder_mean_residual)
        with torch.no_grad():
            head = self.decoder_sigma_head.net[-1]
            head.weight.zero_()
            probability = min(max(float(sigma_init) / float(sigma_max), 1e-6), 1 - 1e-6)
            head.bias.fill_(math.log(probability / (1.0 - probability)))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.encoder_residual(x)

    def decode_mean(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.decoder_mean_residual(z)

    def decode_sigma(self, z: torch.Tensor) -> torch.Tensor:
        return self.sigma_max * torch.sigmoid(self.decoder_sigma_head(z))

    def decode(self, z: torch.Tensor, eps: torch.Tensor | None = None) -> torch.Tensor:
        raise RuntimeError("anchored decoder needs the standardizer; use sample_decoder()")


def build_model(model_type: str, config: dict) -> nn.Module:
    if model_type == "plain":
        return PlainAutoencoder(
            dim=8, hidden=int(config["hidden"]), n_layers=int(config["layers"])
        )
    return AnchoredAutoencoder(
        dim=8,
        hidden=int(config["hidden"]),
        n_layers=int(config["layers"]),
        sigma_max=float(config["sigma_max"]),
        sigma_init=float(config["sigma_init"]),
    )


# --------------------------------------------------- standardiser + response map
def standardizer_tensors(standardizer: bc.Standardizer, device: torch.device):
    mean = torch.as_tensor(standardizer.mean, dtype=torch.float32, device=device)
    scale = torch.as_tensor(standardizer.scale, dtype=torch.float32, device=device)
    return mean, scale


def scale_response_std(
    mean_std: torch.Tensor,
    sigma: torch.Tensor,
    eps: torch.Tensor,
    st_mean: torch.Tensor,
    st_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply the per-muon log-pT response ``exp(-s^2/2 + s*eps)`` in RAW space."""
    raw = mean_std * st_scale + st_mean
    factor = torch.exp(-0.5 * sigma ** 2 + sigma * eps)
    out = raw.clone()
    out[:, 0:4] = raw[:, 0:4] * factor[:, 0:1]
    out[:, 4:8] = raw[:, 4:8] * factor[:, 1:2]
    return (out - st_mean) / st_scale


def sample_decoder_std(
    model: nn.Module,
    z_std: torch.Tensor,
    standardizer: bc.Standardizer,
    eps: torch.Tensor | None = None,
) -> torch.Tensor:
    """One decoder draw in STANDARDISED space (``eps`` (B, 2); None == mean draw)."""
    mean_std = model.decode_mean(z_std)
    if model.name == "plain":
        return mean_std
    if eps is None:
        return mean_std
    device = mean_std.device
    st_mean, st_scale = standardizer_tensors(standardizer, device)
    sigma = model.decode_sigma(z_std)
    return scale_response_std(mean_std, sigma, eps.to(device), st_mean, st_scale)


def decoded_events_std(
    model: nn.Module,
    z_std: torch.Tensor,
    standardizer: bc.Standardizer,
    n_draws: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """(n_draws * B, 8) decoder draws in standardised space; mean draw for plain."""
    if model.name == "plain":
        return model.decode_mean(z_std)
    eps = torch.randn((n_draws,) + tuple(z_std.shape[:1]) + (2,), generator=generator)
    draws = [
        sample_decoder_std(model, z_std, standardizer, eps[index]) for index in range(n_draws)
    ]
    return torch.cat(draws, dim=0)


def anchor_scale_events(raw_events: np.ndarray, sigma: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Numpy version of the per-muon log-pT response on raw events."""
    out = np.array(raw_events, dtype=np.float64, copy=True)
    factor = np.exp(-0.5 * sigma ** 2 + sigma * eps)
    out[:, 0:4] *= factor[:, 0:1]
    out[:, 4:8] *= factor[:, 1:2]
    return out


# ------------------------------------------------------------------------ data
def subsample_rows(array: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    if n is None or n >= len(array):
        return np.asarray(array, dtype=np.float64)
    return np.asarray(bc.subsample(array, n=n, seed=seed)[0], dtype=np.float64)


def load_training_data(
    sample: str, *, subsample_train: int | None = None, subsample_val: int | None = None
) -> dict:
    """Train/val marginals for one sample, plus the full split blocks for reads."""
    blocks = bc.load_splits(sample)
    train, val, test = blocks["train"], blocks["val"], blocks["test"]
    train_truth = subsample_rows(train["truth"], subsample_train, seed=101)
    train_reco = subsample_rows(train["reco"], subsample_train, seed=202)
    val_truth = subsample_rows(val["truth"], subsample_val, seed=303)
    val_reco = subsample_rows(val["reco"], subsample_val, seed=404)
    standardizer = bc.Standardizer.fit_pooled(train_truth, train_reco)
    return {
        "sample": sample,
        "blocks": blocks,
        "train_truth": train_truth,
        "train_reco": train_reco,
        "val_truth": val_truth,
        "val_reco": val_reco,
        "standardizer": standardizer,
        "n_train": int(len(train_truth)),
        "n_val": int(len(val_truth)),
        "n_test": int(len(test["truth"])),
    }


def to_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32, device=device)


# -------------------------------------------------------------------- training
def evaluate_swd(
    model: nn.Module,
    standardizer: bc.Standardizer,
    val_truth: torch.Tensor,
    val_reco: torch.Tensor,
    projections: torch.Tensor,
    noise_generator: torch.Generator,
) -> tuple[float, float, float]:
    """Validation SWD on DISJOINT halves of the val marginals.

    The val truth/reco rows are paired (same events), so comparing the two full
    arrays would reward any near-identity map with an artificially small SWD.
    The marginal objective, as trained, compares two *independent* samples; this
    evaluation draws truth from one half of the val split and reco from the other
    (each n/2), which is exactly the two-independent-sample regime and matches
    the halving floor.
    """
    model.eval()
    n = val_truth.shape[0]
    half = max(2, n // 2)
    val_truth = val_truth[:half]
    val_reco = val_reco[half:2 * half]
    with torch.no_grad():
        enc = sliced_w1(model.encode(val_reco), val_truth, projections)
        if model.name == "plain":
            dec = sliced_w1(model.decode_mean(val_truth), val_reco, projections)
        else:
            draws = [
                sliced_w1(
                    sample_decoder_std(
                        model, val_truth, standardizer,
                        torch.randn((val_truth.shape[0], 2), generator=noise_generator),
                    ),
                    val_reco,
                    projections,
                )
                for _ in range(4)
            ]
            dec = torch.stack(draws).mean()
    model.train()
    return float(enc), float(dec), float(enc + dec)


def same_distribution_swd_floor(
    values: torch.Tensor, projections: torch.Tensor, seed: int = 0
) -> float:
    """SWD between two disjoint finite halves of one marginal: the floor."""
    values = values.detach()
    n = values.shape[0]
    half = n // 2
    if half < 2:
        return float("nan")
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(n, generator=generator).to(values.device)
    with torch.no_grad():
        return float(sliced_w1(values[order[:half]], values[order[half:2 * half]],
                               projections))


def train_one(
    model_type: str,
    sample: str,
    sample_index: int,
    seed: int,
    data: dict,
    config: dict,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    standardizer: bc.Standardizer = data["standardizer"]
    train_truth = to_tensor(standardizer.transform(data["train_truth"]), device)
    train_reco = to_tensor(standardizer.transform(data["train_reco"]), device)
    val_truth = to_tensor(standardizer.transform(data["val_truth"]), device)
    val_reco = to_tensor(standardizer.transform(data["val_reco"]), device)
    n_train = int(train_truth.shape[0])

    set_seed(seed)
    model = build_model(model_type, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=int(config["lr_patience_checks"]),
        min_lr=float(config["min_lr"]),
    )
    projection_generator = torch.Generator().manual_seed(
        int(seed) * 1000 + int(sample_index) * 79 + 17)
    permutation_generator = torch.Generator().manual_seed(
        int(seed) * 2000 + int(sample_index) * 97 + 23)
    noise_generator = torch.Generator().manual_seed(
        int(seed) * 3000 + int(sample_index) * 131 + 41)
    val_projection_generator = torch.Generator().manual_seed(
        int(sample_index) * 331 + int(config["val_projections"]) + 11)
    val_projections = unit_projections(
        8, int(config["val_projections"]), val_projection_generator).to(device)
    val_noise_generator = torch.Generator().manual_seed(int(seed) * 5000 + 7)
    st_mean, st_scale = standardizer_tensors(standardizer, device)

    batch = int(config["batch"])
    # Disjoint truth/reco batches: two independent marginal samples.  Drawing both
    # from the same permutation guarantees no row index is in both batches, which
    # removes the paired-sample coupling bias a shared row would introduce.
    batch = max(2, min(batch, n_train // 2))
    steps_per_epoch = max(1, int(math.ceil(n_train / batch)))
    epochs = int(config["epochs"])
    val_every = int(config["val_every"])
    min_epochs = int(config["min_epochs"])
    patience_epochs = int(config["patience_epochs"])
    if model.name == "anchored":
        min_epochs = int(config.get("anchored_min_epochs", min_epochs))
        patience_epochs = int(config.get("anchored_patience_epochs", patience_epochs))
    eps_cycle = float(config["eps_cycle"])

    curve = {"epoch": [], "train_loss": [], "val_swd": [], "val_swd_encoder": [],
             "val_swd_decoder": [], "lr": []}
    finite_train = True
    grad_finite = True
    best_val = math.inf
    best_epoch = 0
    best_state = None
    epochs_since_best = 0
    epoch = 0
    started = time.perf_counter()
    last_train_loss = float("nan")
    for epoch in range(1, epochs + 1):
        epoch_losses = []
        model.train()
        for step in range(steps_per_epoch):
            order = torch.randperm(n_train, generator=permutation_generator)
            truth_index = order[:batch].to(device)
            reco_index = order[batch:2 * batch].to(device)
            truth_batch = train_truth[truth_index]
            reco_batch = train_reco[reco_index]
            projections = unit_projections(
                8, int(config["projections"]), projection_generator).to(device)
            encoded = model.encode(reco_batch)
            loss = sliced_w1(encoded, truth_batch, projections)
            if model.name == "plain":
                loss = loss + sliced_w1(model.decode_mean(truth_batch), reco_batch,
                                        projections)
            else:
                eps = torch.randn((batch, 2), generator=noise_generator).to(device)
                decoded = scale_response_std(
                    model.decode_mean(truth_batch), model.decode_sigma(truth_batch),
                    eps, st_mean, st_scale)
                loss = loss + sliced_w1(decoded, reco_batch, projections)
                if eps_cycle > 0.0:
                    cycle = ((model.encode(model.decode_mean(truth_batch)) - truth_batch)
                             ** 2).mean()
                    cycle = cycle + ((model.decode_mean(encoded) - reco_batch) ** 2).mean()
                    loss = loss + eps_cycle * cycle
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not math.isfinite(float(loss.detach())):
                finite_train = False
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e6)
            if not math.isfinite(float(norm)):
                grad_finite = False
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        last_train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        if epoch % val_every == 0 or epoch == epochs:
            val_enc, val_dec, val_sum = evaluate_swd(
                model, standardizer, val_truth, val_reco, val_projections,
                val_noise_generator)
            scheduler.step(val_sum)
            curve["epoch"].append(epoch)
            curve["train_loss"].append(last_train_loss)
            curve["val_swd"].append(val_sum)
            curve["val_swd_encoder"].append(val_enc)
            curve["val_swd_decoder"].append(val_dec)
            curve["lr"].append(float(optimizer.param_groups[0]["lr"]))
            if val_sum < best_val * (1.0 - 1e-4):
                best_val = val_sum
                best_epoch = epoch
                epochs_since_best = 0
                best_state = {name: tensor.detach().clone()
                              for name, tensor in model.state_dict().items()}
            else:
                epochs_since_best += val_every
            if epoch >= min_epochs and epochs_since_best >= patience_epochs:
                break
    elapsed = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    floor_enc = same_distribution_swd_floor(val_truth, val_projections, seed=17)
    floor_dec = same_distribution_swd_floor(val_reco, val_projections, seed=19)
    record = {
        "seed": int(seed),
        "model": model_type,
        "device": str(device),
        "steps_per_epoch": int(steps_per_epoch),
        "epochs_run": int(epoch),
        "best_epoch": int(best_epoch),
        "best_val_swd": float(best_val),
        "final_train_loss": float(last_train_loss),
        "losses_finite": bool(finite_train),
        "gradients_finite": bool(grad_finite),
        "wall_seconds": float(elapsed),
        "val_swd_final_epoch": {
            "encoder": float(curve["val_swd_encoder"][-1]),
            "decoder": float(curve["val_swd_decoder"][-1]),
            "sum": float(curve["val_swd"][-1]),
        },
        "val_swd_floor": {
            "encoder_same_distribution_halves": float(floor_enc),
            "decoder_same_distribution_halves": float(floor_dec),
        },
        "curve": curve,
    }
    if model.name == "anchored":
        sigma = model.decode_sigma(to_tensor(standardizer.transform(data["val_truth"]),
                                             device)).detach().cpu().numpy()
        record["sigma_summary"] = {
            "mean": float(sigma.mean()),
            "min": float(sigma.min()),
            "max": float(sigma.max()),
            "p16": float(np.quantile(sigma, 0.16)),
            "p84": float(np.quantile(sigma, 0.84)),
        }
    return model, record


# --------------------------------------------------------------- encoder read
def evaluate_encoder(model: nn.Module, data: dict) -> dict:
    """Read 1: E(reco) on held-out test pairs vs identity / global shift / mean."""
    standardizer: bc.Standardizer = data["standardizer"]
    blocks = data["blocks"]
    panel = bc.reference_panel(blocks["train"], blocks["test"])
    truth = blocks["test"]["truth"]
    reco = blocks["test"]["reco"]
    scale = bc.truth_scale(truth)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        predicted = standardizer.inverse(
            model.encode(to_tensor(standardizer.transform(reco), device)).cpu().numpy())
        decoded_truth = standardizer.inverse(
            model.decode_mean(to_tensor(standardizer.transform(truth), device)).cpu().numpy())
        predicted_owndec = standardizer.inverse(
            model.encode(to_tensor(standardizer.transform(decoded_truth), device))
            .cpu().numpy())
    error = bc.normalised_error(predicted, truth, scale)
    identity = float(panel["identity"])
    shift = float(panel["global_shift"])
    mean_predictor = float(panel["mean_predictor"])
    owndec_error = bc.normalised_error(predicted_owndec, truth, scale)
    return {
        "n_test": int(len(truth)),
        "scale": scale.tolist(),
        "reference_panel": panel,
        "encoder_error": float(error),
        "encoder_error_vs_identity": float(error / identity) if identity else None,
        "beats_identity": bool(error < identity),
        "beats_global_shift": bool(error < shift),
        "beats_mean_predictor": bool(error < mean_predictor),
        "latent_spread_ratio": float(np.mean(predicted.std(axis=0) / scale)),
        "supplementary_owndec": {
            "encoder_error": float(owndec_error),
            "normalised_error_vs_identity": float(owndec_error / identity) if identity else None,
            "beats_identity": bool(owndec_error < identity),
        },
    }


# --------------------------------------------------------------- decoder read
def cell_index(eta_abs: np.ndarray, pt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eta_abs = np.asarray(eta_abs, dtype=np.float64)
    pt = np.asarray(pt, dtype=np.float64)
    eta_index = np.full(eta_abs.shape, -1, dtype=np.int64)
    for i in range(len(ETA_EDGES) - 1):
        low, high = ETA_EDGES[i], ETA_EDGES[i + 1]
        mask = (eta_abs > low) & (eta_abs <= high)
        eta_index[mask] = i
    pt_index = np.full(pt.shape, -1, dtype=np.int64)
    for j in range(len(PT_EDGES) - 1):
        low = PT_EDGES[j]
        high = PT_EDGES[j + 1]
        mask = (pt >= low) if not math.isfinite(high) else ((pt >= low) & (pt < high))
        pt_index[mask] = j
    cell = np.where((eta_index >= 0) & (pt_index >= 0),
                    eta_index * (len(PT_EDGES) - 1) + pt_index, -1)
    return cell, eta_index, pt_index


def cell_label(cell: int) -> str:
    n_pt = len(PT_EDGES) - 1
    eta_i, pt_i = divmod(int(cell), n_pt)
    return f"|eta| {ETA_EDGES[eta_i]:g}-{ETA_EDGES[eta_i + 1]:g}, pT {PT_LABELS[pt_i]}"


def distribution_stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n_muons": 0}
    low, high = np.quantile(values, [0.16, 0.84])
    return {
        "n_muons": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else None,
        "median": float(np.median(values)),
        "robust_half_width": float((high - low) / 2.0),
    }


def _bootstrap_ratio(residual, cell, ref_sigma, cell_id, rng, n_boot):
    member = np.asarray(cell == cell_id)
    rows = np.flatnonzero(member.any(axis=1))
    if rows.size < 2:
        return None
    std_draws, mean_draws = [], []
    for _ in range(int(n_boot)):
        pick = rows[rng.integers(0, rows.size, size=rows.size)]
        selected = member[pick]
        values = residual[pick][selected]
        if values.size < 2:
            continue
        std_draws.append(float(values.std(ddof=1)))
        mean_draws.append(float(values.mean()))
    def interval(draws):
        if not draws:
            return None
        return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]
    return {"std_ci": interval(std_draws), "mean_ci": interval(mean_draws)}


def _bootstrap_corr(residual, rows, rng, n_boot):
    if rows.size < CELL_MIN_ROWS:
        return None
    draws = []
    for _ in range(int(n_boot)):
        pick = rows[rng.integers(0, rows.size, size=rows.size)]
        value = pearson(residual[pick, 0], residual[pick, 1])
        if value is not None:
            draws.append(value)
    if not draws:
        return None
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def analyze_residuals(
    residual: np.ndarray,
    cell: np.ndarray,
    ref_sigma: np.ndarray,
    valid: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> dict:
    """Per-cell and pooled statistics of a per-muon log-pT residual panel.

    ``residual``, ``cell``, ``ref_sigma``, ``valid`` are all (m, 2): ``m``
    independent rows, column 0 = mu-, column 1 = mu+.
    """
    residual = np.asarray(residual, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.int64)
    ref_sigma = np.asarray(ref_sigma, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & (cell >= 0) & np.isfinite(residual)
    n_cells = (len(ETA_EDGES) - 1) * (len(PT_EDGES) - 1)
    cells: list[dict] = []
    for cell_id in range(n_cells):
        member = (cell == cell_id) & valid
        values = residual[member]
        reference = ref_sigma[member]
        n_events = int(member.any(axis=1).sum())
        entry = {
            "cell": int(cell_id),
            "label": cell_label(cell_id),
            "eta_bin": int(cell_id // (len(PT_EDGES) - 1)),
            "pt_bin": int(cell_id % (len(PT_EDGES) - 1)),
            "n_events": n_events,
            "card_sigma": float(reference.mean()) if reference.size else None,
            "card_mean": float((-0.5 * reference ** 2).mean()) if reference.size else None,
        }
        stats = distribution_stats(values)
        entry.update(stats)
        if stats.get("std") is not None and entry["card_sigma"]:
            entry["ratio_std"] = float(stats["std"] / entry["card_sigma"])
            entry["ratio_robust"] = float(stats["robust_half_width"] / entry["card_sigma"])
            entry["bias"] = float(stats["mean"] - entry["card_mean"])
            bootstrap = _bootstrap_ratio(residual, cell, ref_sigma, cell_id, rng, n_boot)
            if bootstrap:
                entry.update({f"bootstrap_{k}": v for k, v in bootstrap.items()})
        both = (cell[:, 0] == cell_id) & (cell[:, 1] == cell_id) & valid[:, 0] & valid[:, 1]
        rows_both = np.flatnonzero(both)
        entry["n_factorization_rows"] = int(rows_both.size)
        if rows_both.size >= CELL_MIN_ROWS:
            entry["corr_mu"] = pearson(residual[rows_both, 0], residual[rows_both, 1])
            entry["corr_mu_ci"] = _bootstrap_corr(residual, rows_both, rng, n_boot)
        cells.append(entry)

    def group_stats(group_mask):
        mask = group_mask & valid
        values = residual[mask]
        reference = ref_sigma[mask]
        stats = distribution_stats(values)
        out = dict(stats)
        if reference.size:
            out["card_sigma"] = float(reference.mean())
            out["card_mean"] = float((-0.5 * reference ** 2).mean())
        if out.get("std") is not None and out.get("card_sigma"):
            out["ratio_std"] = float(out["std"] / out["card_sigma"])
            out["ratio_robust"] = float(out["robust_half_width"] / out["card_sigma"])
            out["bias"] = float(out["mean"] - out["card_mean"])
        # audit convention: per-muon z = (residual + s^2/2) / s, pooled
        z_values = (values + 0.5 * reference ** 2) / reference
        z_values = z_values[np.isfinite(z_values)]
        if z_values.size > 1:
            out["std_z_pooled"] = float(z_values.std(ddof=1))
            out["mean_z_pooled"] = float(z_values.mean())
            out["n_z"] = int(z_values.size)
        return out

    n_pt = len(PT_EDGES) - 1
    eta_marginal = [{"eta_bin": eta_i, "label": f"|eta| {ETA_EDGES[eta_i]:g}-{ETA_EDGES[eta_i+1]:g}",
                     **group_stats((cell // n_pt) == eta_i)}
                    for eta_i in range(len(ETA_EDGES) - 1)]
    pt_marginal = [{"pt_bin": pt_i, "label": PT_LABELS[pt_i],
                    **group_stats((cell % n_pt) == pt_i)} for pt_i in range(n_pt)]
    pooled = group_stats(np.ones_like(valid))
    both_valid = valid[:, 0] & valid[:, 1]
    rows_both = np.flatnonzero(both_valid)
    factorization = {
        "pooled": {
            "corr_mu": pearson(residual[rows_both, 0], residual[rows_both, 1])
            if rows_both.size >= CELL_MIN_ROWS else None,
            "n_rows": int(rows_both.size),
            "ci": _bootstrap_corr(residual, rows_both, rng, n_boot),
        },
        "by_eta": [],
    }
    for eta_i in range(len(ETA_EDGES) - 1):
        same_eta = (cell[:, 0] // n_pt == eta_i) & (cell[:, 1] // n_pt == eta_i)
        rows = np.flatnonzero(both_valid & same_eta)
        factorization["by_eta"].append({
            "eta_bin": eta_i,
            "corr_mu": pearson(residual[rows, 0], residual[rows, 1])
            if rows.size >= CELL_MIN_ROWS else None,
            "n_rows": int(rows.size),
        })
    return {"cells": cells, "eta_marginal": eta_marginal, "pt_marginal": pt_marginal,
            "pooled": pooled, "factorization": factorization}


def read_panel_from_draws(
    residual_draws: np.ndarray, valid_draws: np.ndarray, cell: np.ndarray,
    ref_sigma: np.ndarray, *, seed: int, n_boot: int
) -> dict:
    """Flatten (draws, n, 2) panel rows and analyse; invalid draws dropped."""
    residual_draws = np.asarray(residual_draws, dtype=np.float64)
    valid_draws = np.asarray(valid_draws, dtype=bool)
    n_draws, n_events = valid_draws.shape
    rows = valid_draws.reshape(-1)
    residual = residual_draws.reshape(-1, 2)[rows]
    cell_rows = np.broadcast_to(cell, (n_draws, n_events, 2)).reshape(-1, 2)[rows]
    ref_rows = np.broadcast_to(ref_sigma, (n_draws, n_events, 2)).reshape(-1, 2)[rows]
    valid_rows = np.ones_like(cell_rows, dtype=bool)
    rng = np.random.default_rng(int(seed) * 7919 + 13)
    return analyze_residuals(residual, cell_rows, ref_rows, valid_rows,
                             rng=rng, n_boot=n_boot)


def card_decoder_residual(ref_sigma: np.ndarray, n_draws: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    eps = rng.standard_normal((n_draws,) + ref_sigma.shape)
    return -0.5 * ref_sigma ** 2 + ref_sigma * eps


def flat_card_decoder_residual(
    ref_sigma: np.ndarray, n_draws: int, *, seed: int
) -> tuple[np.ndarray, float]:
    finite = ref_sigma[np.isfinite(ref_sigma) & (ref_sigma > 0)]
    sigma_flat = float(np.sqrt(np.mean(finite ** 2))) if finite.size else float("nan")
    rng = np.random.default_rng(int(seed))
    eps = rng.standard_normal((n_draws,) + ref_sigma.shape)
    return -0.5 * sigma_flat ** 2 + sigma_flat * eps, sigma_flat


def replay_context(sample: str) -> dict:
    """Replay split 2, restricted to truth events inside the declared envelope."""
    replay = bc.load_replay(sample, split=bc.SPLIT_TEST)
    truth = replay["truth"]
    reco = replay["reco"]
    eta_abs = np.abs(bc.muon_eta(truth))
    pt = bc.muon_pt(truth)
    inside = (eta_abs <= ENVELOPE_ETA).all(axis=1) & (pt >= ENVELOPE_PT).all(axis=1)
    truth_env = truth[inside]
    reco_env = reco[:, inside, :]
    status_env = replay["status"][:, inside]
    matched = bc.replay_matched_mask({"reco": reco_env, "status": status_env})
    eta_env = eta_abs[inside]
    pt_env = pt[inside]
    cell, eta_index, pt_index = cell_index(eta_env, pt_env)
    ref_sigma = bc.card_sigma_logpt(eta_env, pt_env)
    valid = cell >= 0
    if not np.all(np.isfinite(ref_sigma[valid])):
        raise RuntimeError(f"{sample}: card sigma is not finite inside the declared cells")
    return {
        "sample": sample,
        "n_truth_total": int(len(truth)),
        "n_truth_envelope": int(truth_env.shape[0]),
        "n_envelope_fraction": float(truth_env.shape[0] / max(len(truth), 1)),
        "n_draws": int(reco_env.shape[0]),
        "n_matched_draw_events": int(matched.sum()),
        "truth": truth_env,
        "reco": reco_env,
        "matched": matched,
        "cell": cell,
        "eta_index": eta_index,
        "pt_index": pt_index,
        "ref_sigma": ref_sigma,
        "valid": valid,
    }


def _replay_real_residual(replay: dict) -> np.ndarray:
    truth = replay["truth"]
    reco = replay["reco"]
    return np.stack(
        [bc.per_muon_logpt_residual(truth, reco[draw])[0] for draw in range(reco.shape[0])],
        axis=0)


def decoder_baselines(replay: dict, *, n_boot: int, seed: int = 20261017) -> dict:
    """Read 3: known-answer decoder baselines on the same replay truth panel."""
    truth = replay["truth"]
    n_env = truth.shape[0]
    n_draws = replay["n_draws"]
    cell = replay["cell"]
    ref = replay["ref_sigma"]
    valid_draws = np.ones((n_draws, n_env), dtype=bool)
    panels = {
        "identity_decoder": read_panel_from_draws(
            np.zeros((1, n_env, 2)), np.ones((1, n_env), dtype=bool), cell, ref,
            seed=seed + 1, n_boot=n_boot),
        "card_decoder": read_panel_from_draws(
            card_decoder_residual(ref, n_draws, seed=seed + 2), valid_draws, cell, ref,
            seed=seed + 3, n_boot=n_boot),
        "real_delphes_reco": read_panel_from_draws(
            _replay_real_residual(replay), replay["matched"], cell, ref,
            seed=seed + 4, n_boot=n_boot),
    }
    flat_residual, sigma_flat = flat_card_decoder_residual(ref, n_draws, seed=seed + 5)
    panels["flat_card_decoder"] = read_panel_from_draws(
        flat_residual, valid_draws, cell, ref, seed=seed + 6, n_boot=n_boot)
    panels["flat_card_decoder"]["sigma_flat"] = sigma_flat
    return panels


def learned_decoder_panel(
    model: nn.Module, standardizer: bc.Standardizer, replay: dict, *,
    seed: int, n_boot: int, device: torch.device
) -> tuple[dict, dict | None]:
    """Read 2: the learned decoder applied to replay truth.

    For the anchored model the decoder is sampled with 64 fixed eps draws (the
    same number as the detector replays), and the learned amplitude ``s(z)`` is
    also returned per cell for a sampling-free amplitude read.
    """
    truth = replay["truth"]
    n_env = truth.shape[0]
    n_draws = replay["n_draws"]
    cell = replay["cell"]
    ref = replay["ref_sigma"]
    ones = np.ones((1, n_env), dtype=bool)
    z_std = to_tensor(standardizer.transform(truth), device)
    with torch.no_grad():
        if model.name == "plain":
            mean_std = model.decode_mean(z_std)
            decoded = standardizer.inverse(mean_std.cpu().numpy())
            residual = bc.per_muon_logpt_residual(truth, decoded)[0]
            panel = read_panel_from_draws(
                residual[None, :, :], ones, cell, ref, seed=seed, n_boot=n_boot)
            return panel, None
        generator = torch.Generator().manual_seed(int(seed) * 613 + 29)
        residual_draws = np.empty((n_draws, n_env, 2), dtype=np.float64)
        for draw in range(n_draws):
            sample_std = sample_decoder_std(
                model, z_std, standardizer,
                torch.randn((n_env, 2), generator=generator))
            decoded = standardizer.inverse(sample_std.cpu().numpy())
            residual_draws[draw] = bc.per_muon_logpt_residual(truth, decoded)[0]
        sigma = model.decode_sigma(z_std).cpu().numpy()
    panel = read_panel_from_draws(
        residual_draws, np.ones((n_draws, n_env), dtype=bool), cell, ref,
        seed=seed, n_boot=n_boot)
    n_cells = (len(ETA_EDGES) - 1) * (len(PT_EDGES) - 1)
    amplitude = []
    for cell_id in range(n_cells):
        member = (cell == cell_id) & (cell >= 0)
        if not member.any():
            amplitude.append({"cell": cell_id, "label": cell_label(cell_id),
                              "n_muons": 0})
            continue
        learned = sigma[member]
        reference = ref[member]
        amplitude.append({
            "cell": cell_id, "label": cell_label(cell_id),
            "n_events": int(member.any(axis=1).sum()),
            "n_muons": int(learned.size),
            "learned_sigma_mean": float(learned.mean()),
            "learned_sigma_p16": float(np.quantile(learned, 0.16)),
            "learned_sigma_p84": float(np.quantile(learned, 0.84)),
            "card_sigma": float(reference.mean()),
            "ratio_amplitude": float(learned.mean() / reference.mean()),
        })
    return panel, {"cells": amplitude,
                   "sigma_summary": {
                       "mean": float(sigma.mean()), "p16": float(np.quantile(sigma, 0.16)),
                       "p84": float(np.quantile(sigma, 0.84))}}


def paired_test_context(data: dict) -> dict:
    truth = data["blocks"]["test"]["truth"]
    eta_abs = np.abs(bc.muon_eta(truth))
    pt = bc.muon_pt(truth)
    cell, _, _ = cell_index(eta_abs, pt)
    ref_sigma = bc.card_sigma_logpt(eta_abs, pt)
    return {"truth": truth, "cell": cell, "ref_sigma": ref_sigma, "valid": cell >= 0}


def paired_test_baselines(data: dict, *, n_boot: int, seed: int = 20261017) -> dict:
    context = paired_test_context(data)
    truth = context["truth"]
    n_events = truth.shape[0]
    cell = context["cell"]
    ref = context["ref_sigma"]
    ones = np.ones((1, n_events), dtype=bool)
    reco = data["blocks"]["test"]["reco"][None, :, :]
    real = bc.per_muon_logpt_residual(truth, reco[0])[0][None, :, :]
    return {
        "identity_decoder": read_panel_from_draws(
            np.zeros((1, n_events, 2)), ones, cell, ref, seed=seed + 7, n_boot=n_boot),
        "card_decoder": read_panel_from_draws(
            card_decoder_residual(ref, 1, seed=seed + 8), ones, cell, ref,
            seed=seed + 9, n_boot=n_boot),
        "real_delphes_reco": read_panel_from_draws(
            real, ones, cell, ref, seed=seed + 10, n_boot=n_boot),
    }


def paired_learned_panel(
    model: nn.Module, standardizer: bc.Standardizer, data: dict, *,
    seed: int, n_boot: int, device: torch.device
) -> dict:
    context = paired_test_context(data)
    truth = context["truth"]
    n_events = truth.shape[0]
    z_std = to_tensor(standardizer.transform(truth), device)
    with torch.no_grad():
        if model.name == "plain":
            decoded = standardizer.inverse(model.decode_mean(z_std).cpu().numpy())
            residual = bc.per_muon_logpt_residual(truth, decoded)[0][None, :, :]
        else:
            generator = torch.Generator().manual_seed(int(seed) * 877 + 31)
            sample_std = sample_decoder_std(
                model, z_std, standardizer,
                torch.randn((n_events, 2), generator=generator))
            decoded = standardizer.inverse(sample_std.cpu().numpy())
            residual = bc.per_muon_logpt_residual(truth, decoded)[0][None, :, :]
    return read_panel_from_draws(
        residual, np.ones((1, n_events), dtype=bool), context["cell"],
        context["ref_sigma"], seed=seed, n_boot=n_boot)


# ------------------------------------------------- supplementary marginal fit
def finite_sample_floor_ks(values: np.ndarray, seed: int = 0) -> float:
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if len(values) < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(values))
    half = len(values) // 2
    return bc.ks_1d(values[order[:half]], values[order[half:2 * half]])


def marginal_fit_panel(
    model: nn.Module, standardizer: bc.Standardizer, data: dict, *,
    seed: int, device: torch.device
) -> dict:
    """Does the decoded truth reproduce the reco mass marginal? W1/KS + floor + gauge."""
    truth = data["blocks"]["test"]["truth"]
    reco = data["blocks"]["test"]["reco"]
    z_std = to_tensor(standardizer.transform(truth), device)
    with torch.no_grad():
        if model.name == "plain":
            decoded = standardizer.inverse(model.decode_mean(z_std).cpu().numpy())
        else:
            generator = torch.Generator().manual_seed(int(seed) * 991 + 37)
            draws = decoded_events_std(model, z_std, standardizer, 8, generator)
            decoded = standardizer.inverse(draws.cpu().numpy())
    mass_model = bc.mass_of(decoded)
    mass_truth = bc.mass_of(truth)
    mass_reco = bc.mass_of(reco)
    model_w1 = bc.w1_1d(mass_model, mass_reco)
    identity_w1 = bc.w1_1d(mass_truth, mass_reco)
    floor_w1 = bc.finite_sample_floor(mass_reco, seed=seed)
    model_ks = bc.ks_1d(mass_model, mass_reco)
    identity_ks = bc.ks_1d(mass_truth, mass_reco)
    floor_ks = finite_sample_floor_ks(mass_reco, seed=seed)
    reco_half_width = bc.robust_half_width(mass_reco)
    model_half_width = bc.robust_half_width(mass_model)
    return {
        "mass_w1_model_vs_reco": float(model_w1),
        "mass_w1_identity_truth_vs_reco": float(identity_w1),
        "mass_w1_floor": float(floor_w1),
        "mass_w1_gauge": bc.gauge(model_w1, identity_w1, floor_w1),
        "mass_ks_model_vs_reco": float(model_ks),
        "mass_ks_identity_truth_vs_reco": float(identity_ks),
        "mass_ks_floor": float(floor_ks),
        "mass_ks_gauge": bc.gauge(model_ks, identity_ks, floor_ks),
        "mass_mean_model_gev": float(np.nanmean(mass_model)),
        "mass_mean_reco_gev": float(np.nanmean(mass_reco)),
        "mass_robust_half_width_model_gev": float(model_half_width),
        "mass_robust_half_width_reco_gev": float(reco_half_width),
        "mass_robust_half_width_ratio_model_over_reco": float(
            model_half_width / reco_half_width) if reco_half_width else None,
        "n_model_events": int(len(mass_model)),
    }


# ------------------------------------------------ supplementary objective panels
def batch_pairs(n: int, batch: int, pairs: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Disjoint truth/reco batch index pairs (two independent marginal samples)."""
    rng = np.random.default_rng(int(seed))
    batch = max(2, min(int(batch), n // 2))
    out = []
    for _ in range(int(pairs)):
        perm = rng.permutation(n)
        out.append((np.sort(perm[:batch]), np.sort(perm[batch:2 * batch])))
    return out


def objective_protocol(
    model: nn.Module,
    standardizer: bc.Standardizer,
    data: dict,
    *,
    device: torch.device,
    pairs: int = 8,
    batch: int = 2048,
    n_proj: int = 128,
    seed_base: int = 20261017,
) -> dict:
    """Training-protocol (independent-batch) value of both SWD terms, with floors.

    This is the quantity training actually optimises: independent truth and reco
    batches, random unit projections.  IDENTITY and the true CARD response are
    evaluated in the same protocol so the learned model can be read against known
    answers, and the two-independent-sample floor says what "indistinguishable"
    costs at this batch size.
    """
    train_truth = data["train_truth"]
    train_reco = data["train_reco"]
    n = len(train_truth)
    projection_generator = torch.Generator().manual_seed(int(seed_base))
    projections = unit_projections(8, n_proj, projection_generator)
    pair_list = batch_pairs(n, int(batch), int(pairs), seed_base + 1)
    truth_std = standardizer.transform(train_truth)
    reco_std = standardizer.transform(train_reco)
    model.eval()

    def swd_np(a, b):
        return sliced_w1_numpy(a, b, projections)

    learned_enc, learned_dec, identity_enc, identity_dec = [], [], [], []
    card_dec, floor_truth, floor_reco = [], [], []
    rng_noise = np.random.default_rng(int(seed_base) + 2)
    for truth_index, reco_index in pair_list:
        truth_batch_raw = train_truth[truth_index]
        reco_batch_raw = train_reco[reco_index]
        truth_batch = truth_std[truth_index]
        reco_batch = reco_std[reco_index]
        with torch.no_grad():
            learned_enc.append(swd_np(model.encode(
                to_tensor(reco_batch, device)).cpu().numpy(), truth_batch))
            if model.name == "plain":
                decoded = model.decode_mean(to_tensor(truth_batch, device)).cpu().numpy()
            else:
                eps = torch.as_tensor(
                    rng_noise.standard_normal((len(truth_batch), 2)),
                    dtype=torch.float32, device=device)
                decoded = sample_decoder_std(
                    model, to_tensor(truth_batch, device), standardizer, eps).cpu().numpy()
        learned_dec.append(swd_np(decoded, reco_batch))
        identity_enc.append(swd_np(reco_batch, truth_batch))
        identity_dec.append(swd_np(truth_batch, reco_batch))
        # true card response, same protocol
        eta = np.abs(bc.muon_eta(truth_batch_raw))
        pt = bc.muon_pt(truth_batch_raw)
        sigma_card = bc.card_sigma_logpt(eta, pt)
        eps = rng_noise.standard_normal(sigma_card.shape)
        card_events = anchor_scale_events(truth_batch_raw, sigma_card, eps)
        card_dec.append(swd_np(standardizer.transform(card_events), reco_batch))
        # floors: two independent batches from the same marginal
        truth_perm = rng_noise.permutation(n)
        reco_perm = rng_noise.permutation(n)
        floor_truth.append(swd_np(truth_std[truth_perm[:len(truth_batch)]],
                                  truth_std[truth_perm[len(truth_batch):2 * len(truth_batch)]]))
        floor_reco.append(swd_np(reco_std[reco_perm[:len(reco_index)]],
                                 reco_std[reco_perm[len(reco_index):2 * len(reco_index)]]))
    def block(values):
        return {"mean": mean_or_none(values), "se": se_or_none(values), "n": len(values)}
    return {
        "protocol": {"pairs": int(pairs), "batch": int(batch), "projections": int(n_proj)},
        "learned": {"encoder_term": block(learned_enc), "decoder_term": block(learned_dec)},
        "identity": {"encoder_term": block(identity_enc),
                     "decoder_term": block(identity_dec)},
        "card_decoder": {"decoder_term": block(card_dec)},
        "floor": {"truth_vs_truth": block(floor_truth),
                  "reco_vs_reco": block(floor_reco)},
    }


def amplitude_sweep(
    data: dict, *, pairs: int = 16, batch: int = 2048, n_proj: int = 128,
    seed_base: int = 20261018,
) -> dict:
    """Known-answer sensitivity of the marginal objective to the response amplitude.

    The decoder is the declared card law with amplitude factor ``k``:
    ``log(pT_out/pT_in) = -k^2 s^2/2 + k s eps``.  ``k = 1`` is the declared
    response; ``k = 0`` is the identity.  The objective is evaluated with the same
    independent-batch protocol as training, with paired batch pairs so the
    difference to identity has a meaningful standard error.
    """
    standardizer = data["standardizer"]
    train_truth = data["train_truth"]
    train_reco = data["train_reco"]
    n = len(train_truth)
    projections = unit_projections(8, n_proj, torch.Generator().manual_seed(seed_base))
    pair_list = batch_pairs(n, int(batch), int(pairs), seed_base + 1)
    truth_std = standardizer.transform(train_truth)
    reco_std = standardizer.transform(train_reco)
    rng_noise = np.random.default_rng(seed_base + 2)
    batch_eps = [
        rng_noise.standard_normal((batch, 2)) for _ in range(len(pair_list))
    ]
    amplitude_factors = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
    curves: dict[str, list[float]] = {f"{factor:g}": [] for factor in amplitude_factors}
    identity_term: list[float] = []
    for pair_index, (truth_index, reco_index) in enumerate(pair_list):
        truth_raw = train_truth[truth_index]
        reco_batch = reco_std[reco_index]
        identity_term.append(sliced_w1_numpy(truth_std[truth_index], reco_batch,
                                             projections))
        eta = np.abs(bc.muon_eta(truth_raw))
        pt = bc.muon_pt(truth_raw)
        sigma_card = bc.card_sigma_logpt(eta, pt)
        eps = batch_eps[pair_index]
        for factor in amplitude_factors:
            scaled = anchor_scale_events(truth_raw, float(factor) * sigma_card, eps)
            value = sliced_w1_numpy(standardizer.transform(scaled), reco_batch,
                                    projections)
            curves[f"{factor:g}"].append(value)
    def block(values):
        return {"mean": mean_or_none(values), "se": se_or_none(values)}
    curve_blocks = {key: block(values) for key, values in curves.items()}
    base = np.asarray(curves["0"], dtype=np.float64)
    deltas = {}
    for key, values in curves.items():
        array = np.asarray(values, dtype=np.float64)
        delta = array - base
        deltas[key] = {"mean": float(delta.mean()),
                       "se": float(delta.std(ddof=1) / math.sqrt(len(delta)))
                       if len(delta) > 1 else None}
    best_key = min(curve_blocks, key=lambda key: curve_blocks[key]["mean"]
                   if curve_blocks[key]["mean"] is not None else math.inf)
    # eta-shape and common-mode controls (each compared to the card at k = 1)
    controls: dict[str, list[float]] = {
        "card_k1": [], "flat_sigma": [], "eta_shape_0.5_2_0.5": [],
        "eta_shape_2_0.5_2": [], "common_mode_30pct": [],
    }
    for pair_index, (truth_index, reco_index) in enumerate(pair_list):
        truth_raw = train_truth[truth_index]
        reco_batch = reco_std[reco_index]
        eta = np.abs(bc.muon_eta(truth_raw))
        pt = bc.muon_pt(truth_raw)
        sigma_card = bc.card_sigma_logpt(eta, pt)
        eps = batch_eps[pair_index]
        controls["card_k1"].append(sliced_w1_numpy(
            standardizer.transform(anchor_scale_events(truth_raw, sigma_card, eps)),
            reco_batch, projections))
        sigma_flat = float(np.sqrt(np.mean(sigma_card ** 2)))
        controls["flat_sigma"].append(sliced_w1_numpy(
            standardizer.transform(anchor_scale_events(truth_raw, sigma_flat, eps)),
            reco_batch, projections))
        eta_bin = np.clip(np.digitize(eta, [0.5, 1.5, 2.5]) - 1, 0, 2)
        for label, multipliers in (
            ("eta_shape_0.5_2_0.5", (0.5, 2.0, 0.5)),
            ("eta_shape_2_0.5_2", (2.0, 0.5, 2.0)),
        ):
            multiplier = np.take(np.asarray(multipliers), eta_bin)
            controls[label].append(sliced_w1_numpy(
                standardizer.transform(
                    anchor_scale_events(truth_raw, sigma_card * multiplier, eps)),
                reco_batch, projections))
        rho = 0.3
        common = rng_noise.standard_normal(len(truth_raw))
        independent = rng_noise.standard_normal((len(truth_raw), 2))
        eps_common = np.stack([
            math.sqrt(1 - rho) * independent[:, 0] + math.sqrt(rho) * common,
            math.sqrt(1 - rho) * independent[:, 1] + math.sqrt(rho) * common,
        ], axis=1)
        controls["common_mode_30pct"].append(sliced_w1_numpy(
            standardizer.transform(anchor_scale_events(truth_raw, sigma_card, eps_common)),
            reco_batch, projections))
    control_blocks = {key: block(values) for key, values in controls.items()}
    card_mean = control_blocks["card_k1"]["mean"]
    control_deltas = {
        key: {"delta_vs_card": (block_values["mean"] - card_mean)
              if block_values["mean"] is not None and card_mean is not None else None}
        for key, block_values in control_blocks.items()
    }
    return {
        "protocol": {"pairs": int(pairs), "batch": int(batch), "projections": int(n_proj),
                     "decoder": "declared card law with amplitude factor k; identity at k=0"},
        "identity_term": block(identity_term),
        "amplitude_curve": curve_blocks,
        "delta_vs_identity": deltas,
        "best_amplitude_factor": best_key,
        "controls": control_blocks,
        "control_deltas_vs_card": control_deltas,
    }


# ------------------------------------------------------------------ summaries
def summary_cells(panel: dict) -> list[dict]:
    return [entry for entry in panel["cells"]
            if entry.get("n_events", 0) >= CELL_MIN_EVENTS
            and entry.get("std") is not None and entry.get("ratio_std") is not None]


def panel_summary(panel: dict, real_panel: dict | None = None) -> dict:
    cells = summary_cells(panel)
    ratios = [entry["ratio_std"] for entry in cells]
    robust = [entry["ratio_robust"] for entry in cells
              if entry.get("ratio_robust") is not None]
    biases = [entry["bias"] for entry in cells if entry.get("bias") is not None]
    corrs = [entry["corr_mu"] for entry in cells if entry.get("corr_mu") is not None]
    out = {
        "n_cells_used": len(cells),
        "mean_ratio_std": mean_or_none(ratios),
        "min_ratio_std": float(np.min(ratios)) if ratios else None,
        "max_ratio_std": float(np.max(ratios)) if ratios else None,
        "frac_cells_within_10pct": float(np.mean([abs(r - 1.0) <= 0.10 for r in ratios]))
        if ratios else None,
        "frac_cells_within_20pct": float(np.mean([abs(r - 1.0) <= 0.20 for r in ratios]))
        if ratios else None,
        "mean_ratio_robust": mean_or_none(robust),
        "mean_bias": mean_or_none(biases),
        "mean_abs_corr_mu": float(np.mean(np.abs(corrs))) if corrs else None,
        "pooled": panel.get("pooled"),
        "eta_marginal": panel.get("eta_marginal"),
        "pt_marginal": panel.get("pt_marginal"),
    }
    if real_panel is not None:
        reference = {entry["cell"]: entry for entry in real_panel["cells"]}
        common = [entry for entry in cells if entry["cell"] in reference
                  and reference[entry["cell"]].get("std") is not None]
        if len(common) >= 3:
            out["pattern_corr_learned_vs_real_std"] = pearson(
                [entry["std"] for entry in common],
                [reference[entry["cell"]]["std"] for entry in common])
            out["pattern_corr_learned_vs_card_sigma"] = pearson(
                [entry["std"] for entry in common],
                [entry["card_sigma"] for entry in common])
            out["n_cells_pattern"] = len(common)
        else:
            out["pattern_corr_learned_vs_real_std"] = None
            out["pattern_corr_learned_vs_card_sigma"] = None
            out["n_cells_pattern"] = len(common)
    return out


def amplitude_summary(amplitude: dict | None) -> dict | None:
    if amplitude is None:
        return None
    cells = [entry for entry in amplitude["cells"]
             if entry.get("n_events", 0) >= CELL_MIN_EVENTS
             and entry.get("ratio_amplitude") is not None]
    ratios = [entry["ratio_amplitude"] for entry in cells]
    return {
        "n_cells_used": len(cells),
        "mean_ratio_amplitude": mean_or_none(ratios),
        "min_ratio_amplitude": float(np.min(ratios)) if ratios else None,
        "max_ratio_amplitude": float(np.max(ratios)) if ratios else None,
        "frac_cells_within_10pct": float(np.mean([abs(r - 1.0) <= 0.10 for r in ratios]))
        if ratios else None,
        "frac_cells_within_20pct": float(np.mean([abs(r - 1.0) <= 0.20 for r in ratios]))
        if ratios else None,
        "cells": amplitude["cells"],
        "sigma_summary": amplitude["sigma_summary"],
    }


def aggregate_seed_cells(seed_panels: dict[int, dict]) -> list[dict]:
    rows = []
    n_cells = (len(ETA_EDGES) - 1) * (len(PT_EDGES) - 1)
    for cell_id in range(n_cells):
        per_seed = {}
        for seed, panel in seed_panels.items():
            entry = panel["cells"][cell_id]
            per_seed[str(seed)] = {
                "n_events": entry.get("n_events", 0),
                "ratio_std": entry.get("ratio_std"),
                "bias": entry.get("bias"),
                "corr_mu": entry.get("corr_mu"),
                "std": entry.get("std"),
            }
        values = [item["ratio_std"] for item in per_seed.values()
                  if item["ratio_std"] is not None]
        rows.append({
            "cell": cell_id, "label": cell_label(cell_id),
            "n_events": max((item["n_events"] or 0) for item in per_seed.values()),
            "per_seed": per_seed,
            "mean_ratio_std": mean_or_none(values),
            "min_ratio_std": float(np.min(values)) if values else None,
            "max_ratio_std": float(np.max(values)) if values else None,
        })
    return rows


def aggregate_seed_amplitude(seed_amplitudes: dict[int, dict]) -> list[dict]:
    rows = []
    n_cells = (len(ETA_EDGES) - 1) * (len(PT_EDGES) - 1)
    for cell_id in range(n_cells):
        per_seed = {}
        for seed, amplitude in seed_amplitudes.items():
            entry = amplitude["cells"][cell_id]
            per_seed[str(seed)] = entry
        values = [item["ratio_amplitude"] for item in per_seed.values()
                  if item.get("ratio_amplitude") is not None]
        rows.append({
            "cell": cell_id, "label": cell_label(cell_id),
            "n_events": max((item.get("n_events") or 0) for item in per_seed.values()),
            "card_sigma": next((item.get("card_sigma") for item in per_seed.values()
                                if item.get("card_sigma") is not None), None),
            "per_seed": per_seed,
            "mean_ratio_amplitude": mean_or_none(values),
            "min_ratio_amplitude": float(np.min(values)) if values else None,
            "max_ratio_amplitude": float(np.max(values)) if values else None,
        })
    return rows


def merge_curve(seed_curves: list[dict]) -> dict:
    if not seed_curves:
        return {}
    common = set(seed_curves[0]["epoch"])
    for curve in seed_curves[1:]:
        common &= set(curve["epoch"])
    epochs = sorted(common)
    if not epochs:
        return {}
    lookup = [{epoch: index for index, epoch in enumerate(curve["epoch"])}
              for curve in seed_curves]
    keys = ("train_loss", "val_swd", "val_swd_encoder", "val_swd_decoder", "lr")
    merged: dict[str, list] = {"epoch": epochs}
    for key in keys:
        stacked = np.array([[curve[key][lookup[i][epoch]] for epoch in epochs]
                            for i, curve in enumerate(seed_curves)], dtype=np.float64)
        merged[f"mean_{key}"] = stacked.mean(axis=0).tolist()
        merged[f"std_{key}"] = stacked.std(axis=0, ddof=0).tolist()
    return merged


# ----------------------------------------------------------------- self-check
def run_self_check(output_dir: Path, device: torch.device) -> dict:
    started = time.perf_counter()
    print(f"[self-check] device={device} torch={torch.__version__} numpy={np.__version__}")
    config = {
        "epochs": 10, "batch": 256, "projections": 32, "val_projections": 128,
        "lr": 1e-3, "min_lr": 1e-5, "hidden": 128, "layers": 3, "latent": 8,
        "val_every": 2, "min_epochs": 10, "patience_epochs": 10_000,
        "lr_patience_checks": 10_000, "eps_cycle": 0.0, "sigma_max": 0.2,
        "sigma_init": 0.01,
    }
    assertions: list[dict] = []

    def check(name: str, passed: bool, detail=None) -> None:
        assertions.append({"name": name, "passed": bool(passed), "detail": _clean(detail)})
        print(f"[self-check] {'PASS' if passed else 'FAIL'} {name}: {detail}")
        if not passed:
            raise SystemExit(f"self-check assertion failed: {name} ({detail})")

    generator = torch.Generator().manual_seed(0)
    projections = unit_projections(8, 16, generator)
    sample_a = torch.randn(64, 8, generator=generator)
    check("swd_identical_is_zero", float(sliced_w1(sample_a, sample_a, projections)) < 1e-9,
          float(sliced_w1(sample_a, sample_a, projections)))
    try:
        sliced_w1(sample_a, sample_a[:63], projections)
        raised = False
    except ValueError:
        raised = True
    check("swd_rejects_unequal_counts", raised, raised)

    anchored = build_model("anchored", config)
    identity_input = torch.randn(32, 8, generator=generator)
    with torch.no_grad():
        check("anchored_encoder_starts_at_identity",
              float((anchored.encode(identity_input) - identity_input).abs().max()) < 1e-6,
              float((anchored.encode(identity_input) - identity_input).abs().max()))
        check("anchored_decoder_mean_starts_at_identity",
              float((anchored.decode_mean(identity_input) - identity_input).abs().max()) < 1e-6,
              float((anchored.decode_mean(identity_input) - identity_input).abs().max()))
        sigma0 = anchored.decode_sigma(identity_input)
        check("anchored_sigma_init_in_range",
              float(sigma0.min()) > 0.0 and float(sigma0.max()) <= anchored.sigma_max + 1e-7,
              [float(sigma0.min()), float(sigma0.max())])

    results = {}
    for model_type in MODEL_TYPES:
        for sample_index, sample in enumerate(bc.SAMPLES):
            data = load_training_data(sample, subsample_train=1000, subsample_val=500)
            replay = replay_context(sample)
            model, record = train_one(model_type, sample, sample_index, 0, data, config,
                                      device)
            tag = f"{model_type}:{sample}"
            check(f"{tag}_train_losses_finite", record["losses_finite"],
                  record["final_train_loss"])
            check(f"{tag}_gradients_finite", record["gradients_finite"], True)
            check(f"{tag}_best_checkpoint_recorded",
                  math.isfinite(record["final_train_loss"]) and record["best_epoch"] > 0,
                  record["best_epoch"])
            check(f"{tag}_parameters_finite",
                  all(torch.isfinite(p).all().item() for p in model.parameters()), True)
            encoder = evaluate_encoder(model, data)
            check(f"{tag}_encoder_output_finite",
                  math.isfinite(encoder["encoder_error"]), encoder["encoder_error"])
            if replay["n_truth_envelope"] < 10:
                raise SystemExit(f"{sample}: replay envelope subset too small")
            baselines = decoder_baselines(replay, n_boot=50)
            panel, amplitude = learned_decoder_panel(
                model, data["standardizer"], replay, seed=0, n_boot=50, device=device)
            card_summary = panel_summary(baselines["card_decoder"])
            check(f"{tag}_card_baseline_ratio",
                  card_summary["mean_ratio_std"] is not None
                  and abs(card_summary["mean_ratio_std"] - 1.0) < 0.25,
                  card_summary["mean_ratio_std"])
            real_summary = panel_summary(baselines["real_delphes_reco"])
            check(f"{tag}_real_baseline_ratio",
                  real_summary["mean_ratio_std"] is not None
                  and abs(real_summary["mean_ratio_std"] - 1.0) < 0.30,
                  real_summary["mean_ratio_std"])
            learned_summary = panel_summary(panel)
            check(f"{tag}_learned_ratio_finite",
                  learned_summary["mean_ratio_std"] is not None,
                  learned_summary["mean_ratio_std"])
            if amplitude is not None:
                check(f"{tag}_amplitude_ratio_finite",
                      amplitude_summary(amplitude)["mean_ratio_amplitude"] is not None,
                      amplitude_summary(amplitude)["mean_ratio_amplitude"])
            mass = marginal_fit_panel(model, data["standardizer"], data, seed=0,
                                      device=device)
            check(f"{tag}_marginal_fit_finite",
                  mass["mass_w1_model_vs_reco"] is not None
                  and mass["mass_w1_floor"] is not None, mass["mass_w1_model_vs_reco"])
            paired_baselines = paired_test_baselines(data, n_boot=20)
            paired_learned = paired_learned_panel(model, data["standardizer"], data,
                                                  seed=0, n_boot=20, device=device)
            check(f"{tag}_paired_read_finite",
                  panel_summary(paired_baselines["real_delphes_reco"])["mean_ratio_std"]
                  is not None
                  and panel_summary(paired_learned)["mean_ratio_std"] is not None,
                  panel_summary(paired_learned)["mean_ratio_std"])
            results[tag] = {
                "training": {key: record[key] for key in (
                    "epochs_run", "best_epoch", "best_val_swd", "final_train_loss",
                    "losses_finite", "gradients_finite", "wall_seconds")},
                "encoder_error": encoder["encoder_error"],
                "encoder_identity": encoder["reference_panel"]["identity"],
                "card_baseline_mean_ratio": card_summary["mean_ratio_std"],
                "real_baseline_mean_ratio": real_summary["mean_ratio_std"],
                "learned_mean_ratio": learned_summary["mean_ratio_std"],
                "mass_w1_model_vs_reco": mass["mass_w1_model_vs_reco"],
                "mass_w1_floor": mass["mass_w1_floor"],
            }
            del model
    # objective-protocol and sensitivity smoke on one sample
    data = load_training_data("jpsi", subsample_train=1000, subsample_val=500)
    model = build_model("anchored", config)
    objective = objective_protocol(model, data["standardizer"], data, device=device,
                                   pairs=2, batch=256, n_proj=16)
    check("objective_protocol_finite",
          objective["identity"]["encoder_term"]["mean"] is not None
          and objective["floor"]["truth_vs_truth"]["mean"] is not None,
          objective["identity"]["encoder_term"]["mean"])
    sweep = amplitude_sweep(data, pairs=2, batch=256, n_proj=16)
    check("amplitude_sweep_finite",
          sweep["amplitude_curve"]["1"]["mean"] is not None
          and sweep["controls"]["card_k1"]["mean"] is not None,
          sweep["best_amplitude_factor"])
    budget = information_budget("jpsi", data, {
        "budget_projections": [16, 32], "budget_samples": [256, 512],
        "budget_fixed_size": 512, "budget_projections_reference": 16,
        "budget_boot": 2})
    check("information_budget_finite",
          budget["projection_grid"][0]["identity"]["mean"] is not None
          and budget["projection_grid"][0]["card"]["mean"] is not None
          and budget["sample_grid"][0]["floor_two_independent_samples"]["mean"] is not None,
          budget["projection_grid"][0]["contrast_identity_minus_card"]["mean"])
    elapsed = time.perf_counter() - started
    payload = {
        "track": TRACK, "mode": "self-check",
        "command": ("conda run --no-capture-output -n cms python "
                    "scripts_bench/known_k_unpaired.py --mode self-check --device "
                    f"{device.type}"),
        "created_utc": stamp(), "device": str(device), "torch": torch.__version__,
        "numpy": np.__version__, "config": config, "subsample_train": 1000,
        "subsample_val": 500, "assertions": assertions, "results": results,
        "elapsed_seconds": float(elapsed), "passed": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "selfcheck.json").write_text(
        json.dumps(_clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[self-check] wrote {output_dir / 'selfcheck.json'}")
    print(f"[self-check] elapsed {elapsed:.1f} s")
    print("SELF-CHECK OK")
    return payload


# ------------------------------------------------------------------ full run
FULL_DEFAULTS = {
    "epochs": 800, "batch": 2048, "projections": 128, "val_projections": 512,
    "lr": 1e-3, "min_lr": 1e-5, "hidden": 128, "layers": 3, "latent": 8,
    "val_every": 10, "min_epochs": 400, "patience_epochs": 200,
    "lr_patience_checks": 8, "eps_cycle": 0.0, "n_boot": 400,
    "sigma_max": 0.2, "sigma_init": 0.01,
    "sens_pairs": 16, "sens_batch": 2048, "sens_projections": 128,
    # information-budget grid requested by the Lead 2026-10-17 (unpaired branch):
    # projections at the fixed train size and sample size at 512 projections,
    # for three decoders (identity, true card, cross-scrambled negative control).
    "budget_projections": [128, 512, 1024],
    "budget_samples": [1024, 2048, 4096, 6112],
    "budget_fixed_size": 6112,
    "budget_projections_reference": 512,
    "budget_boot": 16,
    # amplitude identifiability: retrain the anchored model from several amplitude
    # initialisations.  If the marginal objective identifies the amplitude, all
    # inits converge to the same final s; if it is flat, final s tracks the init.
    "run_init_sweep": 1,
    "init_sweep_values": [0.005, 0.01, 0.02, 0.04],
    "init_sweep_epochs": 250,
    "init_sweep_min_epochs": 100,
    "init_sweep_patience_epochs": 100,
    # anchored model early stop: it starts at the near-optimal baseline, so a long
    # forced schedule is pointless; plain keeps the pre-declared 300-800 budget.
    "anchored_min_epochs": 150,
    "anchored_patience_epochs": 150,
}


def information_budget(sample: str, data: dict, config: dict) -> dict:
    """How identifiable is the true response from marginals at (N, projections)?

    Pre-declared extension requested by the Lead (2026-10-17).  Train split only,
    nested subsets of one fixed permutation (never val/test).  Each repetition
    draws two **disjoint** samples (one from the truth marginal, one from the reco
    marginal) so the objective is the same two-independent-sample regime the
    training objective uses; shared rows would couple the pair and bias the
    comparison low.

    Three decoders are compared on the SWD objective: ``identity``, ``card`` (the
    declared response law) and ``cross_scrambled`` (negative control whose mu+
    four-vector comes from a different event, destroying the mu-/mu+ correlation
    that sets the pair mass while preserving every per-coordinate marginal).
    The two-independent-sample floor is measured by splitting the same reco pool
    into two disjoint halves at the same sample size.

    Limitation, stated rather than hidden: the train split has 6112 pairs, so two
    disjoint objective samples support at most 3056 events each.  Requested sizes
    above that are evaluated at the maximum supportable size and flagged with
    ``n_events_requested != n_events``.
    """
    train_truth = data["train_truth"]
    train_reco = data["train_reco"]
    standardizer: bc.Standardizer = data["standardizer"]
    truth_std = standardizer.transform(train_truth)
    reco_std = standardizer.transform(train_reco)
    n_pool = len(train_truth)
    max_size = n_pool // 2
    rng = np.random.default_rng(20261019)
    order = rng.permutation(n_pool)
    boot = int(config["budget_boot"])
    proj_grid = [int(v) for v in config["budget_projections"]]
    sample_grid = [int(v) for v in config["budget_samples"]]

    def evaluate_cell(requested_n: int, n_proj: int, projection_seed: int) -> dict:
        n_events = min(int(requested_n), max_size)
        subset = order[:2 * n_events]
        truth_pool = train_truth[subset]
        truth_pool_std = truth_std[subset]
        reco_pool_std = reco_std[subset]
        eta = np.abs(bc.muon_eta(truth_pool))
        pt = bc.muon_pt(truth_pool)
        sigma_card = bc.card_sigma_logpt(eta, pt)
        projections = unit_projections(8, n_proj,
                                       torch.Generator().manual_seed(projection_seed))
        identity_terms, card_terms, scrambled_terms, floor_terms = [], [], [], []
        for _ in range(boot):
            perm = rng.permutation(2 * n_events)
            truth_index = perm[:n_events]
            reco_index = perm[n_events:2 * n_events]
            reco_batch = reco_pool_std[reco_index]
            identity_terms.append(sliced_w1_numpy(truth_pool_std[truth_index],
                                                  reco_batch, projections))
            eps = rng.standard_normal((n_events, 2))
            card_events = anchor_scale_events(truth_pool[truth_index],
                                              sigma_card[truth_index], eps)
            card_terms.append(sliced_w1_numpy(standardizer.transform(card_events),
                                              reco_batch, projections))
            scrambled_std = np.array(truth_pool_std[truth_index], copy=True)
            shuffle = rng.permutation(n_events)
            scrambled_std[:, 4:8] = scrambled_std[shuffle, 4:8]
            scrambled_terms.append(sliced_w1_numpy(scrambled_std, reco_batch,
                                                   projections))
            # two-independent-sample floor: two disjoint halves of the reco pool
            floor_split = rng.permutation(2 * n_events)
            floor_terms.append(sliced_w1_numpy(
                reco_pool_std[floor_split[:n_events]],
                reco_pool_std[floor_split[n_events:2 * n_events]], projections))
        def block(values):
            return {"mean": mean_or_none(values), "se": se_or_none(values)}
        identity = block(identity_terms)
        card = block(card_terms)
        scrambled = block(scrambled_terms)
        floor = block(floor_terms)
        identity_array = np.asarray(identity_terms, dtype=np.float64)
        card_array = np.asarray(card_terms, dtype=np.float64)
        contrast = identity_array - card_array
        scrambled_contrast = identity_array - np.asarray(scrambled_terms,
                                                         dtype=np.float64)
        floor_mean = floor["mean"]
        return {
            "n_events_requested": int(requested_n),
            "n_events": int(n_events),
            "n_projections": int(n_proj),
            "identity": identity,
            "card": card,
            "cross_scrambled": scrambled,
            "floor_two_independent_samples": floor,
            "contrast_identity_minus_card": {
                "mean": float(contrast.mean()),
                "se": float(contrast.std(ddof=1) / math.sqrt(len(contrast)))
                if len(contrast) > 1 else None,
                "low_95": float(np.quantile(contrast, 0.025)),
                "high_95": float(np.quantile(contrast, 0.975)),
                "over_floor": float(contrast.mean() / floor_mean)
                if floor_mean else None,
            },
            "contrast_identity_minus_cross_scrambled": {
                "mean": float(scrambled_contrast.mean()),
                "se": float(scrambled_contrast.std(ddof=1) /
                            math.sqrt(len(scrambled_contrast)))
                if len(scrambled_contrast) > 1 else None,
            },
        }

    projection_rows = [evaluate_cell(int(config["budget_fixed_size"]), n_proj,
                                     7000 + index)
                       for index, n_proj in enumerate(proj_grid)]
    sample_rows = [evaluate_cell(n_events, int(config["budget_projections_reference"]),
                                 8000 + index)
                   for index, n_events in enumerate(sample_grid)]
    return {
        "sample": sample,
        "protocol": {
            "train_only": True,
            "nested_train_subsets": True,
            "disjoint_objective_samples": True,
            "max_supportable_objective_sample": int(max_size),
            "bootstrap_resamples": int(boot),
            "decoders": ["identity", "card", "cross_scrambled"],
            "floor": ("SWD between two disjoint halves of the reco sample at the "
                      "same size, in the same protocol"),
        },
        "projection_grid": projection_rows,
        "sample_grid": sample_rows,
    }


def amplitude_init_sweep(
    sample: str, sample_index: int, data: dict, config: dict,
    device: torch.device, seed: int = 0,
) -> list[dict]:
    """Amplitude identifiability: does the trained amplitude depend on its init?

    Retrains the anchored model from several ``sigma_init`` values.  If the
    marginal objective identifies the amplitude, every init converges to the same
    final ``s(z)``; if the objective is flat, the final amplitude tracks the init.
    Reported on the test truth (same basis as read 2).
    """
    test_truth = data["blocks"]["test"]["truth"]
    eta = np.abs(bc.muon_eta(test_truth))
    pt = bc.muon_pt(test_truth)
    cell, _, _ = cell_index(eta, pt)
    ref_sigma = bc.card_sigma_logpt(eta, pt)
    valid = cell >= 0
    card_pooled = float(np.sqrt(np.mean(ref_sigma[valid] ** 2)))
    n_pt = len(PT_EDGES) - 1
    eta_bin = cell // n_pt
    rows = []
    for sigma_init in [float(v) for v in config["init_sweep_values"]]:
        cfg = dict(config)
        cfg.update(sigma_init=sigma_init,
                   epochs=int(config["init_sweep_epochs"]),
                   min_epochs=int(config["init_sweep_min_epochs"]),
                   patience_epochs=int(config["init_sweep_patience_epochs"]),
                   val_every=10)
        model, record = train_one("anchored", sample, sample_index, seed, data, cfg,
                                  device)
        device_model = next(model.parameters()).device
        with torch.no_grad():
            sigma = model.decode_sigma(
                to_tensor(data["standardizer"].transform(test_truth),
                          device_model)).cpu().numpy()
        per_eta = {}
        for eta_i in range(len(ETA_EDGES) - 1):
            member = (eta_bin == eta_i) & valid
            if not member.any():
                continue
            learned = float(sigma[member].mean())
            card = float(ref_sigma[member].mean())
            per_eta[str(eta_i)] = {
                "eta_bin": eta_i,
                "learned_sigma_mean": learned,
                "card_sigma": card,
                "ratio": learned / card if card else None,
            }
        ratios = [entry["ratio"] for entry in per_eta.values()
                  if entry["ratio"] is not None]
        rows.append({
            "sigma_init": sigma_init,
            "learned_sigma_mean": float(sigma.mean()),
            "learned_sigma_p16": float(np.quantile(sigma, 0.16)),
            "learned_sigma_p84": float(np.quantile(sigma, 0.84)),
            "final_over_init": float(sigma.mean() / sigma_init),
            "card_pooled_sigma": card_pooled,
            "ratio_to_card_pooled": float(sigma.mean() / card_pooled),
            "per_eta_bin": per_eta,
            "mean_eta_ratio": mean_or_none(ratios),
            "best_epoch": record["best_epoch"],
            "epochs_run": record["epochs_run"],
            "wall_seconds": record["wall_seconds"],
        })
        log(f"[init-sweep] {sample} sigma_init {sigma_init:g} -> mean s "
            f"{rows[-1]['learned_sigma_mean']:.5f} (final/init "
            f"{rows[-1]['final_over_init']:.2f}, best_epoch {record['best_epoch']})")
        del model
    return rows



def run_model_block(
    model_type: str, samples: list[str], seeds: list[int], config: dict,
    device: torch.device, data_cache: dict, replay_cache: dict,
) -> dict:
    block: dict = {"config": dict(config, model=model_type), "encoder": {},
                   "decoder_response": {}, "marginal_fit": {},
                   "paired_test_decoder_read": {}, "training_curves": {}}
    baseline_cache: dict[str, dict] = {}
    paired_baseline_cache: dict[str, dict] = {}
    for sample_index, sample in enumerate(samples):
        data = data_cache[sample]
        replay = replay_cache[sample]
        if sample not in baseline_cache:
            baseline_cache[sample] = decoder_baselines(replay, n_boot=int(config["n_boot"]))
            paired_baseline_cache[sample] = paired_test_baselines(
                data, n_boot=max(int(config["n_boot"]) // 2, 50))
        baselines = baseline_cache[sample]
        paired_baselines = paired_baseline_cache[sample]
        seed_panels: dict[int, dict] = {}
        seed_amplitudes: dict[int, dict] = {}
        seed_encoder: dict[str, dict] = {}
        seed_curves: list[dict] = []
        seed_paired: dict[str, dict] = {}
        seed_mass: dict[str, dict] = {}
        seed_training: dict[str, dict] = {}
        seed_objective: dict[str, dict] = {}
        for seed in seeds:
            log(f"[train] {model_type} {sample} seed {seed} device {device} "
                f"epochs<={config['epochs']} batch {config['batch']}")
            model, record = train_one(model_type, sample, sample_index, seed, data,
                                      config, device)
            encoder = evaluate_encoder(model, data)
            panel, amplitude = learned_decoder_panel(
                model, data["standardizer"], replay, seed=seed,
                n_boot=int(config["n_boot"]), device=device)
            paired_learned = paired_learned_panel(
                model, data["standardizer"], data, seed=seed,
                n_boot=max(int(config["n_boot"]) // 2, 50), device=device)
            mass = marginal_fit_panel(model, data["standardizer"], data, seed=seed,
                                      device=device)
            objective = objective_protocol(
                model, data["standardizer"], data, device=device, pairs=8,
                batch=int(config["batch"]), n_proj=int(config["projections"]))
            seed_panels[int(seed)] = panel
            if amplitude is not None:
                seed_amplitudes[int(seed)] = amplitude
            seed_encoder[str(seed)] = encoder
            seed_curves.append(record["curve"])
            seed_paired[str(seed)] = paired_learned
            seed_mass[str(seed)] = mass
            seed_objective[str(seed)] = objective
            seed_training[str(seed)] = {key: record[key] for key in (
                "seed", "model", "device", "steps_per_epoch", "epochs_run",
                "best_epoch", "best_val_swd", "final_train_loss", "losses_finite",
                "gradients_finite", "wall_seconds", "val_swd_final_epoch",
                "val_swd_floor", "sigma_summary") if key in record}
            log(f"[done] {model_type} {sample} seed {seed}: best_epoch "
                f"{record['best_epoch']}, best_val_swd {record['best_val_swd']:.5f}, "
                f"E err {encoder['encoder_error']:.4f} vs identity "
                f"{encoder['reference_panel']['identity']:.4f}, "
                f"decoder mean ratio {panel_summary(panel)['mean_ratio_std']}, "
                f"{record['wall_seconds']:.1f}s")
            del model
        reference = seed_encoder[str(seeds[0])]["reference_panel"]
        block["encoder"][sample] = {
            "seeds": seed_encoder, "training": seed_training,
            "reference_panel": reference,
            "summary": {
                "identity": reference["identity"],
                "global_shift": reference["global_shift"],
                "global_shift_test_fit": reference["global_shift_test_fit"],
                "mean_predictor": reference["mean_predictor"],
                "n_test": reference["n_test"],
                "encoder_error_per_seed": [seed_encoder[str(s)]["encoder_error"]
                                           for s in seeds],
                "mean_encoder_error": mean_or_none(
                    [seed_encoder[str(s)]["encoder_error"] for s in seeds]),
                "min_encoder_error": min(seed_encoder[str(s)]["encoder_error"]
                                         for s in seeds),
                "max_encoder_error": max(seed_encoder[str(s)]["encoder_error"]
                                         for s in seeds),
                "seeds_beating_identity": [s for s in seeds
                                           if seed_encoder[str(s)]["beats_identity"]],
                "seeds_beating_global_shift": [s for s in seeds
                                               if seed_encoder[str(s)][
                                                   "beats_global_shift"]],
                "seeds_beating_mean_predictor": [s for s in seeds
                                                 if seed_encoder[str(s)][
                                                     "beats_mean_predictor"]],
                "mean_latent_spread_ratio": mean_or_none(
                    [seed_encoder[str(s)]["latent_spread_ratio"] for s in seeds]),
                "owndec_error_per_seed": [
                    seed_encoder[str(s)]["supplementary_owndec"]["encoder_error"]
                    for s in seeds],
            },
        }
        real_panel = baselines["real_delphes_reco"]
        block["decoder_response"][sample] = {
            "replay": {key: replay[key] for key in (
                "n_truth_total", "n_truth_envelope", "n_envelope_fraction",
                "n_draws", "n_matched_draw_events")},
            "seeds": seed_panels,
            "baselines": baselines,
            "cells_across_seeds": aggregate_seed_cells(seed_panels),
            "amplitude_across_seeds": aggregate_seed_amplitude(seed_amplitudes)
            if seed_amplitudes else None,
            "baseline_summaries": {
                name: panel_summary(baselines[name]) for name in (
                    "identity_decoder", "card_decoder", "real_delphes_reco",
                    "flat_card_decoder")},
            "seed_summaries": {
                str(seed): panel_summary(seed_panels[seed], real_panel=real_panel)
                for seed in seeds},
            "seed_amplitude_summaries": {
                str(seed): amplitude_summary(seed_amplitudes.get(seed))
                for seed in seeds} if seed_amplitudes else None,
            "objective_protocol": seed_objective,
        }
        block["marginal_fit"][sample] = {
            "seeds": seed_mass,
            "summary": {
                "mean_model_w1": mean_or_none(
                    [seed_mass[str(s)]["mass_w1_model_vs_reco"] for s in seeds]),
                "mean_identity_w1": mean_or_none(
                    [seed_mass[str(s)]["mass_w1_identity_truth_vs_reco"] for s in seeds]),
                "mean_floor_w1": mean_or_none(
                    [seed_mass[str(s)]["mass_w1_floor"] for s in seeds]),
                "mean_gauge_w1": mean_or_none(
                    [seed_mass[str(s)]["mass_w1_gauge"] for s in seeds]),
                "mean_ratio_model_over_reco_width": mean_or_none(
                    [seed_mass[str(s)]["mass_robust_half_width_ratio_model_over_reco"]
                     for s in seeds
                     if seed_mass[str(s)]["mass_robust_half_width_ratio_model_over_reco"]
                     is not None]),
            },
        }
        block["paired_test_decoder_read"][sample] = {
            "seeds": seed_paired,
            "baselines": paired_baselines,
            "n_test": int(data["n_test"]),
            "baseline_summaries": {
                name: panel_summary(paired_baselines[name]) for name in (
                    "identity_decoder", "card_decoder", "real_delphes_reco")},
            "seed_summaries": {
                str(seed): panel_summary(seed_paired[str(seed)],
                                         real_panel=paired_baselines["real_delphes_reco"])
                for seed in seeds},
        }
        block["training_curves"][sample] = {
            "seed_curves": {str(seed): seed_curves[i] for i, seed in enumerate(seeds)},
            "seed_averaged": merge_curve(seed_curves),
            "best_epochs": {str(seed): seed_training[str(seed)]["best_epoch"]
                            for seed in seeds},
            "epochs_run": {str(seed): seed_training[str(seed)]["epochs_run"]
                           for seed in seeds},
        }
    return block


def build_verdict(payload: dict, samples: list[str], seeds: list[int],
                  models: list[str]) -> dict:
    verdict: dict = {"models": {}}
    for model_type in models:
        block = payload["models"][model_type]
        cells_total = 0
        cells_beating = 0
        encoder_rows = []
        decoder_rows = []
        for sample in samples:
            panel = block["encoder"][sample]
            identity = panel["summary"]["identity"]
            for seed in seeds:
                item = panel["seeds"][str(seed)]
                cells_total += 1
                cells_beating += int(item["beats_identity"])
                encoder_rows.append({
                    "sample": sample, "seed": seed,
                    "encoder_error": item["encoder_error"], "identity": identity,
                    "global_shift": panel["summary"]["global_shift"],
                    "mean_predictor": panel["summary"]["mean_predictor"],
                    "ratio_to_identity": item["encoder_error_vs_identity"],
                    "beats_identity": item["beats_identity"]})
                summary = block["decoder_response"][sample]["seed_summaries"][str(seed)]
                amplitude = None
                if block["decoder_response"][sample]["seed_amplitude_summaries"]:
                    amplitude = block["decoder_response"][sample][
                        "seed_amplitude_summaries"][str(seed)]
                decoder_rows.append({
                    "sample": sample, "seed": seed,
                    "decoder_mean_ratio_std": summary["mean_ratio_std"],
                    "decoder_frac_cells_within_10pct": summary["frac_cells_within_10pct"],
                    "decoder_mean_abs_corr_mu": summary["mean_abs_corr_mu"],
                    "decoder_pooled_ratio": (summary["pooled"] or {}).get("ratio_std"),
                    "decoder_pooled_std_z": (summary["pooled"] or {}).get("std_z_pooled"),
                    "decoder_n_cells": summary["n_cells_used"],
                    "amplitude_mean_ratio": amplitude["mean_ratio_amplitude"]
                    if amplitude else None,
                    "amplitude_frac_cells_within_10pct":
                        amplitude["frac_cells_within_10pct"] if amplitude else None,
                    "mass_w1_gauge": block["marginal_fit"][sample]["seeds"][str(seed)][
                        "mass_w1_gauge"],
                    "objective_learned_dec": block["decoder_response"][sample][
                        "objective_protocol"][str(seed)]["learned"]["decoder_term"]["mean"],
                    "objective_identity_dec": block["decoder_response"][sample][
                        "objective_protocol"][str(seed)]["identity"]["decoder_term"]["mean"],
                    "objective_floor_dec": block["decoder_response"][sample][
                        "objective_protocol"][str(seed)]["floor"]["reco_vs_reco"]["mean"],
                })
        verdict["models"][model_type] = {
            "encoder": {
                "cells_total": cells_total,
                "cells_beating_identity": cells_beating,
                "fraction_cells_beating_identity": (
                    float(cells_beating / cells_total) if cells_total else None),
                "rows": encoder_rows},
            "decoder": {"rows": decoder_rows},
        }
    return verdict


# ------------------------------------------------------------------ markdown
def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def _ratio_text(mean, low, high, digits=3):
    if mean is None:
        return "n/a"
    if low is None or high is None:
        return fmt(mean, digits)
    return f"{fmt(mean, digits)} [{fmt(low, digits)}, {fmt(high, digits)}]"


def build_markdown(payload: dict, samples: list[str], seeds: list[int],
                   models: list[str]) -> str:
    config = payload["config"]
    lines: list[str] = [
        "# Q1 - unpaired (0 % pairing) identifiability of the known response",
        "",
        f"*created {payload['created_utc']}. Bench: "
        "`pilot_delphes/paired/delphes_pilot_pairs.h5` (Delphes 3.5.1, fixed card). "
        f"Contract: `{CONTRACT}`; shared data/metric code: "
        "`scripts_bench/bench_common.py`.*",
        "",
        "**Benches are Delphes, not CMS. No number here is a CMS measurement, and a "
        "model agreeing with this bench is evidence about the simulator only.** Every "
        "number below is `artifact-measured` on this bench unless explicitly labelled "
        "`hypothesis` / `proposal`.",
        "",
        "## What was run, and how",
        "",
        "Sliced-Wasserstein autoencoder on the 8 muon coordinates, trained **only on the "
        "train-split marginals** of truth and reco (no pair correspondence): each step "
        "draws one truth train batch and one independent reco train batch and minimises "
        "`SWD(E(reco), truth) + SWD(D(truth), reco)` with the exact sliced-Wasserstein-1 "
        "(mean over random unit projections of the exact equal-count 1-D W1). Validation "
        "on val-split marginals; split 2 only for the final reads.",
        "",
        "Two models are reported, in this order:",
        "",
        "* **`anchored`** (primary, fixed after the probe): `E(x) = x + g(x)`, "
        "`D(z) = z + f(z)` started exactly at identity (zero-initialised last layers), "
        "plus a learned bounded per-muon log-pT amplitude `s(z) = 0.2 * sigmoid(head(z))` "
        "applied as a full 4-momentum scale `exp(-s^2/2 + s*eps)` per muon. This is the "
        "project's own response family (identity mean map + learned diagonal amplitude, "
        "memory 1.48-1.50) and it starts at the near-optimal baseline.",
        "* **`plain`** (pre-declared control): plain deterministic MLPs `E: 8->8`, "
        "`D: 8->8`. With the honest disjoint-batch protocol it reaches the "
        "identity-level value of the marginal objective (e.g. jpsi decoder term "
        "0.0469/0.0440/0.0487 against identity 0.0476 and floor 0.0479), yet its "
        "decoded response is 4-36x wrong in injected width and its decoded mass "
        "marginal is 100x+ the floor. The plain-MLP failure is **non-identifiability**, "
        "not a failed optimisation; an earlier probe reading of a local minimum below "
        "identity was a bias of an overlapping-batch protocol and is corrected here.",
        "",
        "The optional epsilon-cycle term is **off** for every result. Standardisation: "
        "one shared `bench_common.Standardizer` fitted with `fit_pooled` on the train "
        "truth and reco marginals; all reported metrics are in raw space.",
        "",
        "**Card-comparison convention (eta-mixing trap).** The declared per-muon "
        "resolution `s` varies strongly with |eta| and the |eta| distribution fills the "
        "high bins, so a pooled ratio against a single card `s` is eta-mixed. This report "
        "NEVER pools `s`: card comparisons are per (|eta|, pT) cell, and the audit's "
        "per-muon `z = (log(pT_reco/pT_truth) + s^2/2)/s` is reported as pooled `std(z)`.",
        "",
        "Config: " + ", ".join(f"`{key}={value}`" for key, value in config.items()
                               if key not in ("samples", "seeds")) + ".",
        "",
        "Commands:",
        "",
        "```powershell",
        "# self-check",
        "conda run --no-capture-output -n cms python scripts_bench/known_k_unpaired.py "
        "--mode self-check --device cpu",
        "",
        "# full run",
        "conda run --no-capture-output -n cms python scripts_bench/known_k_unpaired.py "
        "--mode full --device cpu",
        "```",
        "",
        f"Device for the full run: `{payload['device']}`. The GPU was shared with the "
        "`seedarm` CMS training, so these tiny models were trained on CPU; wall times are "
        "in the training tables.",
        "",
        "## Known-answer sensitivity of the marginal objective (supplementary)",
        "",
        "The model-independent question behind Q1: **can the training objective see the "
        "declared response at all?** The decoder below is the declared card law with "
        "amplitude factor `k` (`log(pT_out/pT_in) = -k^2 s^2/2 + k s eps`; `k=0` is the "
        "identity, `k=1` the declared response), evaluated with the same independent-batch "
        "protocol training uses (same batch size, projections and sample size), against "
        "the two-independent-sample floor. A flat curve means the amplitude is not "
        "identifiable from marginals; a minimum at `k=1` would mean it is.",
        "",
    ]
    sensitivity = payload.get("sensitivity", {})
    for sample in samples:
        item = sensitivity.get(sample)
        if not item:
            continue
        floor = item["controls"]["card_k1"]["mean"]
        rows = []
        for factor in ("0", "0.25", "0.5", "0.75", "1", "1.25", "1.5", "2", "3"):
            curve = item["amplitude_curve"].get(factor)
            delta = item["delta_vs_identity"].get(factor)
            if curve is None:
                continue
            rows.append([factor, fmt(curve["mean"], 4), fmt(curve["se"], 4),
                         fmt(delta["mean"], 4), fmt(delta["se"], 4)])
        lines += [f"**`{sample}` - amplitude sweep** (identity `k=0` term "
                  f"{fmt(item['identity_term']['mean'], 4)} +- "
                  f"{fmt(item['identity_term']['se'], 4)}; objective minimum at "
                  f"`k = {item['best_amplitude_factor']}`):", ""]
        lines.append(md_table(["k", "decoder term", "se", "delta vs identity", "se"], rows))
        lines.append("")
        rows = []
        for key in ("card_k1", "flat_sigma", "eta_shape_0.5_2_0.5", "eta_shape_2_0.5_2",
                    "common_mode_30pct"):
            block = item["controls"][key]
            delta = item["control_deltas_vs_card"][key]["delta_vs_card"]
            rows.append([key, fmt(block["mean"], 4), fmt(block["se"], 4), fmt(delta, 4)])
        lines += [f"**`{sample}` - wrong-response controls** (compared with the true card "
                  "response; differences below the batch noise mean the objective cannot "
                  "see the error):", ""]
        lines.append(md_table(["control", "decoder term", "se", "delta vs card"], rows))
        lines.append("")

    # ------------------------------------------------- information-budget grid
    lines += ["## Information budget of the unpaired objective (pre-declared extension)", "",
              "Requested by the Lead (2026-10-17): at what (sample size, projection "
              "resolution) could the marginal objective first see the true response? "
              "Train split only, nested subsets, **disjoint** truth/reco objective "
              "samples (the same two-independent-sample regime the trainer uses; shared "
              "rows would couple the pair and bias the comparison low), bootstrap "
              "resamples for uncertainty. `identity` and `card` are the objective values "
              "of the two decoders; `floor` is the two-independent-sample value at the "
              "same size; the **contrast** `(identity - card)` is how much of the "
              "response the objective can see, and `contrast/floor` is that contrast in "
              "units of the irreducible two-sample noise. `cross_scrambled` is the "
              "negative control (mu+ taken from a different event; destroys the mu-/mu+ "
              "correlation while keeping every per-coordinate marginal). Limitation "
              "stated rather than hidden: two disjoint samples from the 6112-pair train "
              "split support at most 3056 events each, so requested sizes above that are "
              "evaluated at the maximum supportable size (`N req` vs `N` columns).", ""]
    budget = payload.get("information_budget", {})
    for sample in samples:
        item = budget.get(sample)
        if not item:
            continue
        for title, rows_key in (
            ("projection grid at fixed train size", "projection_grid"),
            ("sample-size grid at 512 projections", "sample_grid"),
        ):
            rows = []
            for cell in item[rows_key]:
                contrast = cell["contrast_identity_minus_card"]
                rows.append([
                    cell.get("n_events_requested", cell["n_events"]), cell["n_events"],
                    cell["n_projections"],
                    fmt(cell["identity"]["mean"], 4),
                    fmt(cell["card"]["mean"], 4),
                    fmt(cell["cross_scrambled"]["mean"], 4),
                    fmt(cell["floor_two_independent_samples"]["mean"], 4),
                    f"{fmt(contrast['mean'], 4)} +- {fmt(contrast['se'], 4)}",
                    fmt(contrast["over_floor"], 2),
                    fmt(cell["contrast_identity_minus_cross_scrambled"]["mean"], 3),
                ])
            lines += [f"**`{sample}` - {title}** "
                      f"(max supportable disjoint sample "
                      f"{item['protocol']['max_supportable_objective_sample']})", ""]
            lines.append(md_table(
                ["N req", "N", "projections", "identity", "card", "cross-scrambled",
                 "floor", "contrast (ID - card) +- se", "contrast/floor",
                 "ID - scrambled"], rows))
            lines.append("")

    # --------------------------------------- amplitude identifiability (init sweep)
    lines += ["## Amplitude identifiability - does the marginal objective pin the width?", "",
              "The anchored model is retrained from several amplitude initialisations "
              "`sigma_init`. If the marginal objective identifies the response width, "
              "every init converges to the same final `s(z)`; if the objective is flat, "
              "the final amplitude just tracks the init. `ratio to card` compares the "
              "final mean `s` with the card's pooled per-muon sigma "
              "`sqrt(mean s^2)` (pooled only for this scalar summary; the per-|eta| "
              "ratios below are the non-pooled comparison).", ""]
    init_sweep = payload.get("amplitude_init_sweep", {})
    for sample in samples:
        rows_data = init_sweep.get(sample)
        if not rows_data:
            continue
        rows = []
        for row in rows_data:
            eta_ratios = "/".join(
                fmt(row["per_eta_bin"][str(i)]["ratio"], 2)
                if str(i) in row["per_eta_bin"] else "n/a"
                for i in range(len(ETA_EDGES) - 1))
            rows.append([fmt(row["sigma_init"], 4),
                         fmt(row["learned_sigma_mean"], 5),
                         fmt(row["learned_sigma_p16"], 5),
                         fmt(row["learned_sigma_p84"], 5),
                         fmt(row["final_over_init"], 2),
                         fmt(row["ratio_to_card_pooled"], 2),
                         eta_ratios, row["best_epoch"], row["epochs_run"]])
        lines += [f"**`{sample}` - amplitude init sweep** (seed 0; per-|eta| ratios are "
                  f"|eta| bins {ETA_EDGES[0]:g}-{ETA_EDGES[1]:g} / "
                  f"{ETA_EDGES[1]:g}-{ETA_EDGES[2]:g} / "
                  f"{ETA_EDGES[2]:g}-{ETA_EDGES[3]:g}):", ""]
        lines.append(md_table(
            ["sigma_init", "final mean s", "p16", "p84", "final/init",
             "ratio to card (pooled)", "ratio by |eta| bin", "best epoch", "epochs run"],
            rows))
        lines.append("")

    # ---------------------------------------------------------- training table
    lines += ["## Training summary (marginal objective only)", "",
              "Validation SWD is the sum of the two marginal terms on the val split, "
              "computed on **disjoint halves** of the val marginals (truth from one half, "
              "reco from the other): the val truth/reco rows are paired, and comparing the "
              "two full arrays would reward any near-identity map with an artificially "
              "small SWD. The floor is the two-independent-sample SWD between disjoint "
              "halves of the same val marginal at the same sample size. Because the val "
              "halves are fixed and reused every 10 epochs, a model can fit their "
              "finite-sample structure and land BELOW the floor (`val/floor < 1`); that is "
              "not evidence of a better marginal fit, it is finite-sample overfitting of "
              "an objective with no population-level signal at this sample size.", ""]
    for model_type in models:
        block = payload["models"][model_type]
        rows = []
        for sample in samples:
            for seed in seeds:
                train = block["encoder"][sample]["training"][str(seed)]
                floor = ((train["val_swd_floor"]["encoder_same_distribution_halves"]
                          or 0.0) +
                         (train["val_swd_floor"]["decoder_same_distribution_halves"]
                          or 0.0))
                rows.append([sample, seed, train["best_epoch"], train["epochs_run"],
                             fmt(train["best_val_swd"], 4),
                             fmt(train["val_swd_final_epoch"]["encoder"], 4),
                             fmt(train["val_swd_final_epoch"]["decoder"], 4),
                             fmt(floor, 4),
                             fmt(train["best_val_swd"] / floor, 2) if floor else "n/a",
                             fmt(train["wall_seconds"], 1)])
        lines += [f"**model `{model_type}`**", ""]
        lines.append(md_table(
            ["sample", "seed", "best epoch", "epochs run", "best val SWD",
             "val enc term", "val dec term", "val floor", "val/floor", "wall [s]"], rows))
        lines.append("")

    # ---------------------------------------------------------------- read 1
    lines += ["## Read 1 - encoder on held-out paired test events", "",
              "`normalised_error` of `E(reco)` against the test truth (`scale` = test "
              "truth per-coordinate std; 1.0 = no better than predicting the truth mean). "
              "References: IDENTITY (`pred = reco`), GLOBAL SHIFT (train-fitted), MEAN "
              "PREDICTOR. The prediction in the plan was `hypothesis`: the unpaired "
              "encoder will NOT beat identity. NOTE (Lead, measured independently): the "
              "minimum-MSE per-event predictor on this bench is within -0.34%..+0.08% of "
              "identity, so identity is the CEILING, not a low bar.", ""]
    for model_type in models:
        block = payload["models"][model_type]
        rows = []
        for sample in samples:
            panel = block["encoder"][sample]
            summary = panel["summary"]
            row = [sample, summary["n_test"], fmt(summary["identity"]),
                   fmt(summary["global_shift"]), fmt(summary["mean_predictor"])]
            for seed in seeds:
                row.append(fmt(panel["seeds"][str(seed)]["encoder_error"]))
            row.append(fmt(summary["mean_encoder_error"], 4))
            row.append(fmt(summary["mean_encoder_error"] / summary["identity"], 2)
                       if summary["mean_encoder_error"] else "n/a")
            row.append(f"{len(summary['seeds_beating_identity'])}/{len(seeds)}")
            rows.append(row)
        lines += [f"**model `{model_type}`**", ""]
        lines.append(md_table(
            ["sample", "n_test", "IDENTITY", "GLOBAL SHIFT", "MEAN PRED"]
            + [f"E seed {seed}" for seed in seeds]
            + ["E mean", "E/IDENTITY", "seeds beating ID"], rows))
        lines.append("")
        lines += [f"Supplementary OWNDEC regime for `{model_type}`: `E(D(truth))` vs truth "
                  "(same convention as the CMS encoder_inversion read).", ""]
        rows = []
        for sample in samples:
            summary = block["encoder"][sample]["summary"]
            rows.append([sample, fmt(summary["mean_latent_spread_ratio"])]
                        + [fmt(value) for value in summary["owndec_error_per_seed"]])
        lines.append(md_table(["sample", "latent spread ratio"]
                              + [f"OWNDEC seed {seed}" for seed in seeds], rows))
        lines.append("")

    # ------------------------------------------------------------- read 2/3
    for model_type in models:
        block = payload["models"][model_type]
        for sample in samples:
            decoder = block["decoder_response"][sample]
            replay = decoder["replay"]
            lines += [f"## Read 2/3 - decoder response recovery, model `{model_type}`, "
                      f"sample `{sample}`", "",
                      f"Replay split 2: {replay['n_truth_total']} truth events, "
                      f"{replay['n_truth_envelope']} inside the declared envelope "
                      f"(|eta| <= 2.4, pT >= 2 GeV); {replay['n_matched_draw_events']} "
                      f"matched draw-events. Per-muon `log(pT_out/pT_truth)` in the "
                      "card's |eta| bins x the project's pT bins. `card sigma` is "
                      "`bench_common.card_sigma_logpt` at the cell. The identity decoder "
                      "injects zero width (`ratio = 0` by construction) and the card "
                      "decoder is a draw from the declared law (`ratio = 1` up to "
                      "finite-sample error); `real Delphes reco` is the bench's own "
                      "realisation - the level every learned decoder is read against. "
                      "For the anchored model the learned panel uses 64 decoder draws per "
                      "replay truth event, so the `n_ev` column counts DETECTOR-DRAW-EVENT "
                      "rows in the cell (as for the card/real panels); for the "
                      "deterministic plain model it counts truth events. The sampling-free "
                      "`learned s/card` column is the learned amplitude `s(z)` over the "
                      "card sigma in the cell.", ""]
            cells = decoder["cells_across_seeds"]
            baselines = decoder["baselines"]
            real_cells = {entry["cell"]: entry
                          for entry in baselines["real_delphes_reco"]["cells"]}
            card_cells = {entry["cell"]: entry
                          for entry in baselines["card_decoder"]["cells"]}
            amplitude_rows = decoder.get("amplitude_across_seeds")
            amplitude_by_cell = ({row["cell"]: row for row in amplitude_rows}
                                 if amplitude_rows else {})
            rows = []
            for row in cells:
                cell_id = row["cell"]
                real = real_cells[cell_id]
                card = card_cells[cell_id]
                out = [row["label"], row["n_events"],
                       fmt(real.get("card_sigma"), 4),
                       fmt(card.get("ratio_std"), 3),
                       fmt(real.get("ratio_std"), 3)]
                for seed in seeds:
                    out.append(fmt(row["per_seed"][str(seed)]["ratio_std"], 3))
                amplitudes = amplitude_by_cell.get(cell_id, {}).get("per_seed", {})
                amplitude_values = [item.get("ratio_amplitude") for item in
                                    amplitudes.values()
                                    if item.get("ratio_amplitude") is not None]
                out.append(fmt(mean_or_none(amplitude_values), 3)
                           if amplitude_values else "n/a")
                out.append(_ratio_text(row["mean_ratio_std"], row["min_ratio_std"],
                                       row["max_ratio_std"]))
                biases = [item["bias"] for item in row["per_seed"].values()
                          if item.get("bias") is not None]
                corrs = [item["corr_mu"] for item in row["per_seed"].values()
                         if item.get("corr_mu") is not None]
                out.append(fmt(mean_or_none(biases), 4))
                out.append(fmt(mean_or_none(corrs), 3))
                rows.append(out)
            lines.append(md_table(
                ["cell", "n_ev", "card sigma", "card ratio", "real ratio"]
                + [f"draws seed {seed}" for seed in seeds]
                + ["learned s/card", "ratio mean [min, max]", "bias", "corr(mu-,mu+)"],
                rows))
            lines.append("")
            rows = []
            for seed in seeds:
                summary = decoder["seed_summaries"][str(seed)]
                amplitude = (decoder.get("seed_amplitude_summaries") or {}).get(str(seed))
                rows.append([
                    seed, fmt(summary["mean_ratio_std"], 3),
                    fmt(amplitude["mean_ratio_amplitude"], 3) if amplitude else "n/a",
                    fmt(amplitude["frac_cells_within_10pct"], 2) if amplitude else "n/a",
                    fmt(summary["frac_cells_within_10pct"], 2),
                    fmt((summary["pooled"] or {}).get("ratio_std"), 3),
                    fmt((summary["pooled"] or {}).get("std_z_pooled"), 3),
                    fmt(summary["mean_bias"], 4),
                    fmt(summary["mean_abs_corr_mu"], 3),
                    summary["n_cells_used"]])
            lines += [f"**`{sample}`, `{model_type}` - seed summary** (cells with "
                      f"n_events >= {CELL_MIN_EVENTS}; `learned s/card` is the "
                      "sampling-free amplitude ratio from `s(z)`; `draws ratio` is from "
                      "64 decoder draws; `std(z)` is the audit's per-muon z statistic).", ""]
            lines.append(md_table(
                ["seed", "draws ratio", "learned s/card", "frac amp within 10%",
                 "frac draws within 10%", "pooled draws ratio", "pooled std(z)",
                 "mean bias", "mean |corr|", "cells"], rows))
            lines.append("")
            rows = []
            for name in ("identity_decoder", "card_decoder", "real_delphes_reco",
                         "flat_card_decoder"):
                summary = decoder["baseline_summaries"][name]
                rows.append([name, fmt(summary["mean_ratio_std"], 3),
                             fmt(summary["frac_cells_within_10pct"], 2),
                             fmt(summary["mean_bias"], 4),
                             fmt((summary["pooled"] or {}).get("ratio_std"), 3),
                             fmt((summary["pooled"] or {}).get("std_z_pooled"), 3),
                             summary["n_cells_used"]])
            lines += [f"**`{sample}`, `{model_type}` - known-answer baselines**", ""]
            lines.append(md_table(
                ["baseline", "mean ratio", "frac within 10%", "mean bias",
                 "pooled ratio", "pooled std(z)", "cells"], rows))
            lines.append("")
            # objective protocol per seed
            rows = []
            for seed in seeds:
                objective = decoder["objective_protocol"][str(seed)]
                rows.append([
                    seed,
                    fmt(objective["learned"]["encoder_term"]["mean"], 4),
                    fmt(objective["identity"]["encoder_term"]["mean"], 4),
                    fmt(objective["learned"]["decoder_term"]["mean"], 4),
                    fmt(objective["identity"]["decoder_term"]["mean"], 4),
                    fmt(objective["card_decoder"]["decoder_term"]["mean"], 4),
                    fmt(objective["floor"]["truth_vs_truth"]["mean"], 4),
                    fmt(objective["floor"]["reco_vs_reco"]["mean"], 4)])
            lines += [f"**`{sample}`, `{model_type}` - training-protocol objective "
                      "values** (independent batches, same batch size/projections as "
                      "training; IDENTITY and the TRUE CARD response in the same "
                      "protocol; floors are two independent samples of the same "
                      "marginal):", ""]
            lines.append(md_table(
                ["seed", "learned enc", "identity enc", "learned dec", "identity dec",
                 "card dec", "floor truth", "floor reco"], rows))
            lines.append("")

    # ---------------------------------------------------------- marginal fit
    lines += ["## Supplementary - does the decoder reproduce the reco mass marginal?", "",
              "W1/KS between the mass distribution of the decoded test truth and the reco "
              "test mass, with the identity reference (`mass(truth)` vs `mass(reco)`), "
              "the finite-sample floor (two disjoint halves of the reco sample) and "
              "`bench_common.gauge = (model - floor)/(identity - floor)` required by "
              "`CLAUDE.md` section 4. A gauge at/below 0 means the model is at the "
              "finite-sample floor; a large positive gauge means a genuinely broken "
              "marginal.", ""]
    rows = []
    for model_type in models:
        block = payload["models"][model_type]
        for sample in samples:
            for seed in seeds:
                item = block["marginal_fit"][sample]["seeds"][str(seed)]
                rows.append([model_type, sample, seed,
                             fmt(item["mass_w1_model_vs_reco"], 5),
                             fmt(item["mass_w1_identity_truth_vs_reco"], 5),
                             fmt(item["mass_w1_floor"], 5),
                             fmt(item["mass_w1_gauge"], 2),
                             fmt(item["mass_ks_model_vs_reco"], 4),
                             fmt(item["mass_ks_identity_truth_vs_reco"], 4),
                             fmt(item["mass_ks_floor"], 4),
                             fmt(item["mass_ks_gauge"], 2),
                             fmt(item["mass_robust_half_width_ratio_model_over_reco"], 3)])
    lines.append(md_table(
        ["model", "sample", "seed", "W1 model", "W1 identity", "W1 floor", "W1 gauge",
         "KS model", "KS identity", "KS floor", "KS gauge", "width model/reco"], rows))
    lines.append("")
    # paired-test cross-check
    lines += ["## Supplementary - large-sample cross-check on the paired test split", "",
              "The learned decoder (deterministic mean draw) applied once per paired test "
              "event, on the same held-out split (not the pre-declared replay read; the "
              "paired split is 8-9x larger than the replay envelope subset).", ""]
    for model_type in models:
        block = payload["models"][model_type]
        rows = []
        for sample in samples:
            for seed in seeds:
                summary = block["paired_test_decoder_read"][sample]["seed_summaries"][
                    str(seed)]
                real = block["paired_test_decoder_read"][sample]["baseline_summaries"][
                    "real_delphes_reco"]
                rows.append([model_type, sample, seed,
                             fmt(summary["mean_ratio_std"], 3),
                             fmt(summary["frac_cells_within_10pct"], 2),
                             fmt((summary["pooled"] or {}).get("ratio_std"), 3),
                             fmt((summary["pooled"] or {}).get("std_z_pooled"), 3),
                             fmt((real["pooled"] or {}).get("ratio_std"), 3)])
        if rows:
            lines.append(md_table(
                ["model", "sample", "seed", "draws ratio", "frac within 10%",
                 "pooled ratio", "pooled std(z)", "real pooled ratio"], rows))
            lines.append("")
    lines += [
        "## Interpretation",
        "",
        "<!-- INTERPRETATION-PLACEHOLDER -->",
        "",
        "## Failures and unfinished business",
        "",
        "<!-- FAILURES-PLACEHOLDER -->",
        "",
    ]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("self-check", "full"), default="full")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--samples", nargs="+", default=list(bc.SAMPLES),
                        choices=list(bc.SAMPLES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--models", nargs="+", default=list(MODEL_TYPES),
                        choices=list(MODEL_TYPES))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    for key, value in FULL_DEFAULTS.items():
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, (list, tuple)):
            item_type = type(value[0]) if value else int
            parser.add_argument(flag, nargs="+", type=item_type, default=list(value))
        else:
            parser.add_argument(flag, type=type(value), default=value)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    return device


def run_full(samples: list[str], seeds: list[int], models: list[str], config: dict,
             device: torch.device, output_dir: Path) -> dict:
    started_all = time.perf_counter()
    payload: dict = {
        "track": TRACK, "contract": CONTRACT, "created_utc": stamp(),
        "device": str(device), "torch": torch.__version__, "numpy": np.__version__,
        "platform": sys.platform, "provenance": bc.describe(),
        "config": dict(config, samples=samples, seeds=seeds, models=models),
        "notes": {
            "labels": ("every number is artifact-measured on the known-K Delphes "
                       "bench; not a CMS measurement"),
            "bench_is_delphes_not_cms": True,
            "standardizer": ("bench_common.Standardizer.fit_pooled on the train-split "
                             "truth and reco marginals (one shared normalised frame); "
                             "all reported metrics are in raw space"),
            "models": {
                "anchored": ("primary; identity-anchored residual mean maps + learned "
                             "bounded per-muon log-pT amplitude exp(-s^2/2 + s*eps); "
                             "starts exactly at identity"),
                "plain": ("pre-declared control; plain deterministic MLPs; measured to "
                          "land in a local minimum worse than identity in its own "
                          "objective, reported as a failure"),
            },
            "decoder_noise": ("plain decoder is deterministic (no noise channel); "
                              "anchored decoder has a learned bounded per-muon log-pT "
                              "amplitude, sampled with fixed eps seeds and reported"),
            "epsilon_cycle": "off (0.0) for every result",
            "truth_selection": ("matched (match_status == 0) rows only; the truth marginal "
                                "is therefore the ACCEPTED prior, not the full prior"),
            "splits": "train 0 marginals, val 1 marginals (early stop), test 2 only for reads",
            "cell_rule": (f"cells with n_events >= {CELL_MIN_EVENTS} enter pooled cell "
                          "summaries; all cells are still reported"),
            "card_convention": ("card sigma is NEVER pooled across |eta| bins; per "
                                "(|eta|, pT) cell only, plus the audit's per-muon "
                                "z = (residual + s^2/2)/s reported as pooled std(z)"),
            "known_k_read": ("the card law is the known answer; 'card decoder' draws from "
                             "it and its ratio is the estimator calibration (1 by "
                             "construction); 'identity decoder' gives zero injected "
                             "width by construction; 'real Delphes reco' is the bench's "
                             "own realisation"),
        },
        "models": {},
        "sensitivity": {},
        "information_budget": {},
        "amplitude_init_sweep": {},
        "verdict": {},
        "runtime_seconds": None,
    }
    data_cache: dict[str, dict] = {}
    replay_cache: dict[str, dict] = {}
    for sample in samples:
        log("=" * 78)
        log(f"[data] {sample}")
        data_cache[sample] = load_training_data(sample)
        replay_cache[sample] = replay_context(sample)
        data = data_cache[sample]
        replay = replay_cache[sample]
        log(f"[data] {sample}: train {data['n_train']}, val {data['n_val']}, "
            f"test {data['n_test']}, replay test truth {replay['n_truth_total']} -> "
            f"envelope {replay['n_truth_envelope']}, matched draw-events "
            f"{replay['n_matched_draw_events']}")
    for sample in samples:
        log(f"[sensitivity] {sample}: amplitude sweep + wrong-response controls")
        payload["sensitivity"][sample] = amplitude_sweep(
            data_cache[sample], pairs=int(config["sens_pairs"]),
            batch=int(config["sens_batch"]),
            n_proj=int(config["sens_projections"]))
        log(f"[information-budget] {sample}: (N, projections) grid")
        payload["information_budget"][sample] = information_budget(
            sample, data_cache[sample], config)
    for model_type in models:
        log("#" * 78)
        log(f"[model] {model_type}")
        payload["models"][model_type] = run_model_block(
            model_type, samples, seeds, config, device, data_cache, replay_cache)
    if int(config.get("run_init_sweep", 1)):
        for sample_index, sample in enumerate(samples):
            log(f"[init-sweep] {sample}: amplitude initialisation sensitivity")
            payload["amplitude_init_sweep"][sample] = amplitude_init_sweep(
                sample, sample_index, data_cache[sample], config, device)
    payload["runtime_seconds"] = float(time.perf_counter() - started_all)
    payload["verdict"] = build_verdict(payload, samples, seeds, models)
    markdown = build_markdown(payload, samples, seeds, models)
    selfcheck_path = output_dir / "selfcheck.json"
    if selfcheck_path.exists():
        payload["self_check"] = json.loads(selfcheck_path.read_text(encoding="utf-8"))
    bc.save_results(output_dir, _clean(payload), markdown)
    log(f"[write] {output_dir / 'results.json'}")
    log(f"[write] {output_dir / 'RESULTS.md'}")
    log(f"[runtime] {payload['runtime_seconds']:.1f} s")
    return payload


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    output_dir = args.output_dir.expanduser().resolve()
    if args.mode == "self-check":
        run_self_check(output_dir, device)
        return 0
    config = {key: getattr(args, key) for key in FULL_DEFAULTS}
    if len(args.seeds) < 1:
        raise SystemExit("need at least one seed")
    run_full(list(args.samples), [int(seed) for seed in args.seeds],
             list(args.models), config, device, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
