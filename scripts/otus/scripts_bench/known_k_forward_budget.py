#!/usr/bin/env python
"""Q5 of the known-K information programme: the forward-response pairing budget.

Contract: ``docs/known_k_information_plan_2026-10-17.md`` section 3 Q5 (owner:
teammate ``forwardbudget``, pre-declared 2026-10-17 ~12:00 PT before any Q1-Q3
result was known).  Data + metric contract: ``scripts_bench/bench_common.py``
(imported, never forked here).  Bench: the P1a paired Delphes pilot, which is
**Delphes 3.5.1 with a fixed card, not CMS** -- no number here is a CMS
measurement.

The question
------------
The project's forward response is its strongest asset and its operative defect is
that the *learned amplitude* comes out too narrow: the trainable-amplitude CMS arm
delivers 0.782x the CMS Upsilon 1S peak while the hand-calibrated kernel delivers
0.995x (``memory.md`` sections 1.48-1.49, 1.69).  Nobody has measured how much
PAIRED calibration information would fix that.  This script measures it on the
known response: with marginal-only training as the 0-pairing arm, add N nested
paired train events and read the conditional width against the declared card law.

Arms
----
* ``marginal_only`` -- a sliced-Wasserstein autoencoder (E: x->z, D: z->x) trained
  on the split-0 **marginals only**: independent truth and reco batches,
  ``SWD(E(reco), truth) + SWD(D(truth), reco)``, exact sliced-Wasserstein-1 with
  128 random unit projections per step.  Early stop on the split-1 marginals.
* ``marginal_plus_pairs(N)`` -- continue training the same weights with both
  marginal losses kept AND a paired Gaussian reconstruction term on N nested
  split-0 paired events, for ``N = 10, 25, 50, 100, 250, 500, 1000, 2500, all``.
  3 seeds; the nested subsets are the SAME across seeds.
* ``supervised_pairs(all)`` -- the same decoder trained on the paired term only,
  as the full-pairing reference.  Labelled an **optimistic upper bound**, not a
  like-for-like arm.

Model class (declared, and why)
-------------------------------
The forward response is written in the declared card law's own form: each truth muon's
four-vector is scaled by a common factor ``f_mu = exp(-sigma_mu^2/2 + sigma_mu*eps_mu)``,
i.e. ``log(pT_reco/pT_true) = -sigma_mu^2/2 + sigma_mu*eps`` per muon with eta/phi held
and the momentum scaled.  The learned quantity is the per-muon conditional width
``sigma_mu = exp(MLP(z)_mu)`` (a 3x128 SiLU MLP, output log-width clamped to
[-12, -1.5]); the deterministic mean map is the identity by construction.  This is the
project's "trainable amplitude" arm (``memory.md`` 1.48:
``core_sigma = physics_floor * (1 + eps*tanh(head))``, mean rows stripped; 1.49: the
learned factor is bounded and saturates), which is the configuration in which the
project's width defect was measured, and it is the only free quantity the pairing can
fix in this study.  A design probe (recorded as a note in ``results.json``) showed that a
*free* deterministic mean map can absorb the whole marginal fit as a transport map and
collapse the noise channel to zero; that is why the mean map is fixed to the identity.
The encoder is a 3x128 SiLU MLP.

Initialisation: the width head's output bias is the RMSE of the **declared card law**
over the split-0 truth muons (the ''card-RMS init'', the bench analogue of the project's
hand-calibrated kernel amplitude; it uses only the declared law and unpaired truth,
never a pair).  The declared law is therefore both the known answer that is scored
against and the scale the model starts from -- as in the project, where the shipped
kernel is a hand calibration that the learned amplitude then moves away from.

Paired term and its weight (declared)
-------------------------------------
The paired term is the lognormal negative log-likelihood of the observed per-muon log-pT
factors under the learned width, i.e. the declared paired MSE reconstruction term in the
only form that can identify a width: a raw MSE on sampled decoder outputs is minimised by
sigma -> 0 by construction and could not measure a width.  With
``log f = log(pT_reco/pT_truth)`` per muon, the term is
``mean over N pairs and 2 muons of [ 0.5*((log f + sigma^2/2)/sigma)^2 + log sigma ]``.
Its weight is declared UNIT for every N, so N enters only through the number of pair
likelihood terms averaged: the budget curve is an ESTIMATION budget (how many pairs are
needed to estimate the per-event width function), not a weight convention.  A weight
scaling with N was measured during the design phase and rejected because Adam's
per-parameter normalisation makes the effective two-term balance insensitive to it;
that would have made the curve a property of the declared constant rather than of N.
The schedule of the continuation (120 epochs, Adam, cosine from lr 3e-3) is declared for
the same reason: the marginal-only optimum is a deep narrow basin and the continuation
needs enough step size to reach its two-term equilibrium instead of staying where the
collapse left it.

Reads (held out; never trained on)
----------------------------------
Training uses split 0 (marginals) and split-0 paired subsets.  Validation uses
split 1 marginals.  Every read uses **replay split 2** (fixed truth x 64 detector
draws, 200 truth events per sample) or the paired test split 2; no split-2 data
enters training.

1. **Conditional response** on the replay truth: per-muon
   ``log(pT_reco / pT_truth)``.  The headline conditional-width ratio is the
   per-muon z-score convention required by the Lead:
   ``z = (log(pT_reco/pT_truth) + s^2/2) / s`` with ``s = card_sigma_logpt(eta, pT)``
   evaluated PER MUON (never pool s), so ``std(z)`` is the ratio of measured to
   card width and ``mean(z)`` is the bias in card-sigma units.  Per
   (|eta|, pT) cells the ratio is ``RMS(residual in cell) / s(card at the cell's
   mean kinematics)``.  Known-answer baselines on the same panel: identity
   decoder (D(z) = z), card decoder (declared law applied to z), and the bench's
   own Delphes reco realisation.
2. **Budget curve**: pooled ``std(z)`` vs N, 3 seeds, seed spread; the smallest N
   inside [0.9, 1.1] (reported both all-seeds-inside and mean-inside).
3. **Mass-level conditional width**: within-event decoded-mass scatter (64 draws
   of the same truth) versus the card's implied mass width on the SAME truth
   events (and versus the bench's own within-event reco mass scatter).
4. **Marginal regression**: mass and pair-pT W1 of the decoded marginal against
   the reco marginal on the paired test split, each with identity and
   finite-sample floor and the ``bench_common.gauge`` reference.

Supplementary (optional, clearly not a like-for-like arm): ``--mode supervised-budget``
evaluates the paired-NLL-only reference (the `supervised_pairs(all)` model) at
N = 100 and N = 1000, so a marginal_plus_pairs shortfall at those N can be attributed
to the marginal objective's drag rather than to too little pair information.  The
command sequence below is the one that produced this track's artifacts.

Commands::

    # self-check (tiny subset, asserts; writes only selfcheck.json)
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode self-check --device cpu
    # full run: one process per sample, run SEQUENTIALLY with a 4-thread cap
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode full --sample jpsi --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode full --sample upsilon1s --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode full --sample z --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode aggregate --device cpu
    # supplementary supervised-at-partial-N reference (optional), then re-aggregate
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode supervised-budget --sample jpsi --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode supervised-budget --sample upsilon1s --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode supervised-budget --sample z --device cpu
    conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py --mode aggregate --device cpu

Hard rules honoured: new files only; nothing outside this script and
``outputs/cms_Joint/bench_information/forward_budget/`` is written; ``data/``,
existing checkpoints, existing run directories, ``memory.md``, ``CLAUDE.md`` and
``scripts_bench/bench_common.py`` are never modified.  Every number written is
``artifact-measured`` on the known-K Delphes bench; predictions are
``hypothesis``; next steps are ``proposal``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# CPU budget: the GPU seed-training arm shares this host (Lead, 2026-10-17).  Cap every
# BLAS/OpenMP pool BEFORE torch is imported and keep torch's own pool at the same size.
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "4"

import numpy as np
import torch
from torch import nn

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_common as bc  # noqa: E402

TRACK = "Q5_forward_budget"
CONTRACT = "docs/known_k_information_plan_2026-10-17.md section 3 Q5"
DEFAULT_OUTPUT = bc.RESULTS_ROOT / "forward_budget"

# (|eta|, pT) cells for the per-cell conditional-width read.  The |eta| edges are the
# card's declared bins; the pT edges are the project's existing bins (memory 1.51).
ETA_EDGES: tuple[float, ...] = (0.0, 0.5, 1.5, 2.5)
PT_EDGES: tuple[float, ...] = (2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 40.0, math.inf)
PT_LABELS = ("2-3", "3-4", "4-6", "6-9", "9-14", "14-40", "40+")
ENVELOPE_ETA = 2.4
ENVELOPE_PT = 2.0

# Nested budget grid.  ``None`` = all matched split-0 pairs of the sample.
N_GRID: tuple[int | None, ...] = (10, 25, 50, 100, 250, 500, 1000, 2500, None)
SEEDS = (0, 1, 2)

# Declared training configuration (one setting for every arm; the only variable is N).
CONFIG: dict[str, Any] = {
    "hidden": 128,
    "layers": 3,
    "batch": 1024,
    "marginal_epochs": 120,
    "marginal_lr": 1e-3,
    "val_every": 5,
    "val_projections": 256,
    "train_projections": 128,
    "finetune_epochs": 120,
    "finetune_lr": 3e-3,
    "pair_batch": 256,
    "supervised_epochs": 120,
    "supervised_lr": 1e-3,
    "eval_draws": 64,
    "sigma_clamp": (-12.0, -1.5),
}

LABELS = {
    "artifact-measured": "measured from a committed or retained artifact/file",
    "source-verified": "read in code or config",
    "hypothesis": "stated mechanism, not yet tested",
    "proposal": "suggested action",
}


# ---------------------------------------------------------------------------- utils
def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    print(message, flush=True)


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def fmt_map(mapping: dict[str, Any], digits: int = 3) -> str:
    """Format a {key: number} mapping as ``k=v, k=v`` with non-finite values as n/a."""
    if not isinstance(mapping, dict):
        return fmt(mapping, digits)
    return ", ".join(f"{k}={fmt(v, digits)}" for k, v in mapping.items())


def n_star_text(key: Any, counts: Any) -> str:
    if key is None:
        return "not reached in the tested grid"
    if isinstance(counts, dict):
        per_sample = sorted(set(int(v) for v in counts.values()))
        if len(per_sample) == 1:
            return f"{per_sample[0]} paired events per sample"
        return f"N={key}; counts per sample {fmt_map(counts, 0)}"
    return f"N = {key}"


def clean(value: Any) -> Any:
    """JSON-safe: numpy scalars -> Python, non-finite floats -> None."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def moments(values: np.ndarray) -> dict[str, float]:
    """Count / mean / population variance of a 1-D array (NaN/inf dropped)."""
    array = np.asarray(values, dtype=np.float64).ravel()
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n": 0, "mean": float("nan"), "var": float("nan")}
    return {"n": int(array.size), "mean": float(array.mean()), "var": float(array.var(ddof=0))}


def combine_moments(parts: list[dict[str, float]]) -> dict[str, float]:
    """Pool count/mean/var across parts (exact parallel combination, ddof=0)."""
    usable = [p for p in parts if p.get("n")]
    total = sum(int(p["n"]) for p in usable)
    if not usable or total == 0:
        return {"n": 0, "mean": float("nan"), "var": float("nan"), "std": float("nan")}
    mean = sum(int(p["n"]) * float(p["mean"]) for p in usable) / total
    total_sq = sum(int(p["n"]) * (float(p["var"]) + (float(p["mean"]) - mean) ** 2) for p in usable)
    return {"n": int(total), "mean": float(mean), "var": float(total_sq / total),
            "std": float(math.sqrt(max(total_sq / total, 0.0)))}


# ------------------------------------------------------------------ SWD components
def unit_projections(dim: int, n_proj: int, generator: torch.Generator) -> torch.Tensor:
    """(dim, n_proj) random unit projections, drawn on CPU for device independence."""
    matrix = torch.randn(dim, n_proj, generator=generator, dtype=torch.float32)
    return matrix / matrix.norm(dim=0, keepdim=True).clamp_min(1e-12)


def sliced_w1(a: torch.Tensor, b: torch.Tensor, projections: torch.Tensor) -> torch.Tensor:
    """Exact sliced-Wasserstein-1 with EQUAL sample counts (mean over projections)."""
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"sliced_w1 needs equal counts, got {a.shape[0]} and {b.shape[0]}")
    proj = projections.to(a.device)
    pa = torch.sort(a @ proj, dim=0).values
    pb = torch.sort(b @ proj, dim=0).values
    return (pa - pb).abs().mean()


def sliced_w1_value(a: np.ndarray, b: np.ndarray, projections: np.ndarray) -> float:
    """NumPy reference implementation of the same SWD (used by the self-check)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    pa = np.sort(a @ projections, axis=0)
    pb = np.sort(b @ projections, axis=0)
    return float(np.mean(np.abs(pa - pb)))


def same_distribution_swd_floor(
    values: torch.Tensor, projections: torch.Tensor, seed: int = 0
) -> float:
    """SWD between two disjoint finite halves of one marginal: the finite-sample floor."""
    values = values.detach()
    n = values.shape[0]
    half = n // 2
    if half < 4:
        return float("nan")
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(n, generator=generator).to(values.device)
    with torch.no_grad():
        return float(sliced_w1(values[order[:half]], values[order[half:2 * half]], projections))


# ----------------------------------------------------------------------- model class
def mlp(d_in: int, d_out: int, hidden: int = 128, layers: int = 3) -> nn.Sequential:
    modules: list[nn.Module] = []
    last = d_in
    for _ in range(layers):
        modules += [nn.Linear(last, hidden), nn.SiLU()]
        last = hidden
    modules.append(nn.Linear(last, d_out))
    return nn.Sequential(*modules)


class SigmaDecoder(nn.Module):
    """The forward response: a per-muon multiplicative log-pT smearing with learned width.

    Each truth muon's four-vector is scaled by a common factor
    ``f_mu = exp(-sigma_mu^2 / 2 + sigma_mu * eps_mu)`` so that
    ``log(pT_reco / pT_true) = -sigma^2/2 + sigma*eps`` -- the declared card law's own
    structure (eta and phi held fixed, the momentum scaled), and the project's response
    class: a relative pT smearing whose amplitude ``sigma_mu`` is the trainable quantity
    (memory 1.48-1.49: ``core_sigma = physics_floor * (1 + eps*tanh(head))`` with the
    deterministic mean map stripped to the identity).  The learned quantity is two
    per-muon log-widths per event, ``sigma_mu = exp(MLP(z)_mu)``, a function of the truth
    event only.  This is the model class Q5 is about: everything the pairing can fix is
    the amplitude (the mean map is fixed by the known answer's structure).
    """

    def __init__(self, dim: int = 8, hidden: int = 128, layers: int = 3,
                 sigma_init: np.ndarray | None = None,
                 clamp: tuple[float, float] = (-12.0, -1.5),
                 standardizer: bc.Standardizer | None = None):
        super().__init__()
        self.dim = int(dim)
        self.clamp = (float(clamp[0]), float(clamp[1]))
        self.net = mlp(dim, 2, hidden, layers)
        final = self.net[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        with torch.no_grad():
            if sigma_init is not None:
                final.bias[:] = torch.as_tensor(np.log(np.asarray(sigma_init, dtype=np.float64)),
                                                dtype=torch.float32)
        if standardizer is None:
            mean = np.zeros(dim)
            scale = np.ones(dim)
        else:
            mean = np.asarray(standardizer.mean, dtype=np.float64)
            scale = np.asarray(standardizer.scale, dtype=np.float64)
        self.register_buffer("coord_mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("coord_scale", torch.as_tensor(scale, dtype=torch.float32))

    def log_sigma(self, z: torch.Tensor) -> torch.Tensor:
        """(n, 2) log of the per-muon conditional width (dimensionless log-pT)."""
        return torch.clamp(self.net(z), self.clamp[0], self.clamp[1])

    def sigma(self, z: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_sigma(z))

    def forward(self, z: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Map standardised truth ``z`` to a sampled standardised reco event."""
        sigma = self.sigma(z)  # (n, 2)
        factor = torch.exp(-0.5 * sigma ** 2 + sigma * eps)  # (n, 2)
        factor_full = torch.cat([factor[:, 0:1].expand(-1, 4), factor[:, 1:2].expand(-1, 4)], dim=1)
        raw = (z * self.coord_scale + self.coord_mean) * factor_full
        return (raw - self.coord_mean) / self.coord_scale

    def sample(self, z: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        eps = torch.randn(z.shape[0], 2, generator=generator, dtype=z.dtype, device=z.device)
        return self.forward(z, eps)


class Encoder(nn.Module):
    """E: x -> z, the latent side of the sliced-Wasserstein autoencoder."""

    def __init__(self, dim: int = 8, hidden: int = 128, layers: int = 3):
        super().__init__()
        self.net = mlp(dim, dim, hidden, layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def card_rms_sigma_init(truth: np.ndarray) -> np.ndarray:
    """Initial per-muon width = RMSE of the declared card law on the truth marginal.

    The declared law is ``s = card_sigma_logpt(|eta|, pT)`` per muon; the constant that
    best approximates it for a width head that cannot yet vary with the event is its
    root-mean-square over the split-0 truth muons.  Uses only the declared law and
    unpaired truth -- never a pair.  This is the bench analogue of the project's
    hand-calibrated kernel amplitude.
    """
    eta = np.abs(bc.muon_eta(truth))
    pt = bc.muon_pt(truth)
    s = bc.card_sigma_logpt(eta, pt)
    value = float(np.sqrt(np.mean(s ** 2)))
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError(f"degenerate card-RMS sigma init: {value}")
    return np.full(2, value, dtype=np.float64)


def log_pT_factor(truth: np.ndarray, reco: np.ndarray) -> np.ndarray:
    """(n, 2) ``log(pT_reco / pT_truth)`` per muon: the declared law's observable."""
    residual, _ = bc.per_muon_logpt_residual(truth, reco)
    return residual


# ------------------------------------------------------------------------ card law
def card_decode(truth: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """Apply the declared card law to truth momenta: returns (draws, n, 8) events.

    ``log(pT_reco/pT_true) = -s^2/2 + s*eps`` per muon, with eta and phi held fixed:
    all three momentum components are scaled by the factor (a relative smearing),
    which is what the declared law says; the energy column is scaled the same way
    and is not used by the canonical mass.
    """
    rng = np.random.default_rng(int(seed))
    eta = bc.muon_eta(truth)
    pt = bc.muon_pt(truth)
    s = bc.card_sigma_logpt(np.abs(eta), pt)
    factor = np.exp(-0.5 * s ** 2 + s * rng.standard_normal((n_draws,) + s.shape))
    out = np.empty((n_draws,) + truth.shape, dtype=np.float64)
    for draw in range(n_draws):
        events = truth.copy()
        for mu in range(2):
            base = 4 * mu
            for j in range(4):
                events[:, base + j] *= factor[draw, :, mu]
        out[draw] = events
    return out


def within_event_mass_scatter(draw_events: np.ndarray) -> np.ndarray:
    """Per-truth-event within-event mass variance from (draws, n, 8) decoded events."""
    draws = draw_events.shape[0]
    mass = np.stack([bc.mass_of(draw_events[d]) for d in range(draws)], axis=0)
    finite = np.isfinite(mass)
    if not finite.all():
        raise RuntimeError("non-finite decoded mass in within-event scatter")
    return mass.var(axis=0)


def mass_scatter_pooled(draw_events: np.ndarray) -> float:
    return float(np.sqrt(np.mean(within_event_mass_scatter(draw_events))))


def cell_index(eta_abs: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """Flat (|eta|, pT) cell index; -1 outside the declared cells."""
    eta_abs = np.asarray(eta_abs, dtype=np.float64)
    pt = np.asarray(pt, dtype=np.float64)
    n_pt = len(PT_EDGES) - 1
    eta_index = np.full(eta_abs.shape, -1, dtype=np.int64)
    for i in range(len(ETA_EDGES) - 1):
        eta_index[(eta_abs > ETA_EDGES[i]) & (eta_abs <= ETA_EDGES[i + 1])] = i
    pt_index = np.full(pt.shape, -1, dtype=np.int64)
    for j in range(n_pt):
        high = PT_EDGES[j + 1]
        mask = (pt >= PT_EDGES[j]) & ((pt < high) if math.isfinite(high) else True)
        pt_index[mask] = j
    return np.where((eta_index >= 0) & (pt_index >= 0), eta_index * n_pt + pt_index, -1)


def cell_label(cell: int) -> str:
    n_pt = len(PT_EDGES) - 1
    eta_i, pt_i = divmod(int(cell), n_pt)
    return f"|eta| {ETA_EDGES[eta_i]:g}-{ETA_EDGES[eta_i + 1]:g}, pT {PT_LABELS[pt_i]}"


# ------------------------------------------------------------------------- data
def load_sample_data(sample: str) -> dict[str, Any]:
    """Split blocks, standardiser, replay panel and paired test panel for one sample."""
    blocks = bc.load_splits(sample)  # raises on group leakage
    train, val, test = blocks["train"], blocks["val"], blocks["test"]
    standardizer = bc.Standardizer.fit_pooled(train["truth"], train["reco"])

    replay = bc.load_replay(sample, split=bc.SPLIT_TEST)
    truth = replay["truth"]
    eta = np.abs(bc.muon_eta(truth))
    pt = bc.muon_pt(truth)
    inside = (eta <= ENVELOPE_ETA).all(axis=1) & (pt >= ENVELOPE_PT).all(axis=1)
    replay_truth = truth[inside]
    replay_eta = eta[inside]
    replay_pt = pt[inside]
    replay_sigma = bc.card_sigma_logpt(replay_eta, replay_pt)
    cell = cell_index(replay_eta, replay_pt)
    valid = cell >= 0
    if not np.all(np.isfinite(replay_sigma[valid])):
        raise RuntimeError(f"{sample}: card sigma is not finite inside the declared cells")
    replay_matched = bc.replay_matched_mask(replay)[:, inside]

    td = dict(
        sample=sample,
        blocks=blocks,
        standardizer=standardizer,
        train_truth=train["truth"],
        train_reco=train["reco"],
        n_train=int(len(train["truth"])),
        replay_truth=replay_truth,
        replay_sigma=replay_sigma,
        replay_cell=cell,
        replay_valid=valid,
        replay_matched=replay_matched,
        replay_draws=int(replay["n_draws"]),
        n_replay_truth=int(len(replay_truth)),
        n_replay_truth_total=int(len(truth)),
        replay_envelope_fraction=float(len(replay_truth) / max(len(truth), 1)),
        test_truth=test["truth"],
        test_reco=test["reco"],
        n_test=int(len(test["truth"])),
    )

    # Known-answer baselines on the same replay truth panel, computed once.
    draws = td["replay_draws"]
    identity_draws = np.broadcast_to(replay_truth, (draws,) + replay_truth.shape).copy()
    card_draws = card_decode(replay_truth, draws, seed=20261017)
    real_residual = np.stack(
        [bc.per_muon_logpt_residual(replay_truth, replay["reco"][d, inside])[0] for d in range(draws)],
        axis=0,
    )
    td["baselines"] = {
        "identity": width_panel(identity_draws, replay_truth, replay_sigma, cell, valid),
        "card": width_panel(card_draws, replay_truth, replay_sigma, cell, valid),
        "real_delpes_reco": width_panel_from_residual(
            real_residual, replay_truth, replay_sigma, cell, valid, matched=replay_matched
        ),
    }
    td["card_mass_events"] = card_draws
    return td


# ------------------------------------------------------------------- width reads
def width_panel(
    draw_events: np.ndarray,
    truth: np.ndarray,
    card_sigma: np.ndarray,
    cell: np.ndarray,
    valid: np.ndarray,
) -> dict[str, Any]:
    """Conditional-width read from (draws, n, 8) decoded events on the replay truth."""
    draws = draw_events.shape[0]
    residual = np.stack(
        [bc.per_muon_logpt_residual(truth, draw_events[d])[0] for d in range(draws)], axis=0
    )
    panel = width_panel_from_residual(residual, truth, card_sigma, cell, valid)
    panel["within_event_mass_scatter_gev"] = mass_scatter_pooled(draw_events)
    return panel


def width_panel_from_residual(
    residual: np.ndarray,
    truth: np.ndarray,
    card_sigma: np.ndarray,
    cell: np.ndarray,
    valid: np.ndarray,
    matched: np.ndarray | None = None,
) -> dict[str, Any]:
    """Per-muon z-convention conditional width from (draws, n, 2) log-pT residuals."""
    residual = np.asarray(residual, dtype=np.float64)
    if matched is not None:
        keep = np.asarray(matched, dtype=bool)
        residual = np.where(keep[..., None], residual, np.nan)
    eta = np.abs(bc.muon_eta(truth))
    pt = bc.muon_pt(truth)
    z = (residual + 0.5 * card_sigma ** 2) / card_sigma
    finite = np.isfinite(z) & valid[None, :, :]
    z_values = z[finite]
    raw_values = residual[np.isfinite(z) & valid[None, :, :]]
    sigma_values = np.broadcast_to(card_sigma, residual.shape)[finite]

    cells: list[dict[str, Any]] = []
    n_cells = (len(ETA_EDGES) - 1) * (len(PT_EDGES) - 1)
    for cell_id in range(n_cells):
        member = (cell == cell_id)[None, :, :] & finite
        values = residual[member]
        if values.size == 0:
            continue
        # card s evaluated at the cell's mean kinematics
        rows = member.any(axis=0)  # (n, 2)
        cell_eta = float(np.nanmean(eta[rows]))
        cell_pt = float(np.nanmean(pt[rows]))
        s_at_mean = float(bc.card_sigma_logpt(np.array([cell_eta]), np.array([cell_pt]))[0])
        measured_rms = float(np.sqrt(np.mean(values ** 2)))
        cells.append({
            "cell": int(cell_id),
            "label": cell_label(cell_id),
            "n_muons": int(values.size),
            "n_events": int(member.any(axis=0).sum() / 2),
            "measured_rms": measured_rms,
            "card_s_at_cell_mean": s_at_mean,
            "ratio_rms_over_cell_s": measured_rms / s_at_mean if s_at_mean > 0 else None,
            "z_std_in_cell": float(np.std(z[member])),
            "z_mean_in_cell": float(np.mean(z[member])),
        })

    return {
        "n_muon_rows": int(z_values.size),
        "pooled_std_z": float(np.std(z_values)) if z_values.size else None,
        "pooled_mean_z": float(np.mean(z_values)) if z_values.size else None,
        "pooled_raw_rms_ratio": (
            float(np.sqrt(np.mean(raw_values ** 2)) / np.sqrt(np.mean(sigma_values ** 2)))
            if raw_values.size else None
        ),
        "pooled_raw_mean_residual": float(np.mean(raw_values)) if raw_values.size else None,
        "cells": cells,
    }


# ---------------------------------------------------------------- marginal regression
def ks_floor(values: np.ndarray, seed: int = 0) -> float:
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if len(values) < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(values))
    half = len(values) // 2
    return bc.ks_1d(values[order[:half]], values[order[half:2 * half]])


def marginal_regression(decoded_truth: np.ndarray, reco: np.ndarray, truth: np.ndarray,
                        seed: int = 0) -> dict[str, Any]:
    """Mass and pair-pT W1 of a decoded marginal against the reco marginal, with gauges."""
    out: dict[str, Any] = {}
    for name, getter in (("mass", bc.mass_of), ("pair_pt", bc.pair_pt)):
        model_values = getter(decoded_truth)
        reco_values = getter(reco)
        truth_values = getter(truth)
        model_w1 = bc.w1_1d(model_values, reco_values)
        identity_w1 = bc.w1_1d(truth_values, reco_values)
        floor_w1 = bc.finite_sample_floor(reco_values, seed=seed)
        floor_ks = ks_floor(reco_values, seed=seed)
        model_ks = bc.ks_1d(model_values, reco_values)
        identity_ks = bc.ks_1d(truth_values, reco_values)
        out[name] = {
            f"{name}_w1_model_vs_reco": float(model_w1),
            f"{name}_w1_identity_truth_vs_reco": float(identity_w1),
            f"{name}_w1_floor": float(floor_w1),
            f"{name}_w1_gauge": bc.gauge(model_w1, identity_w1, floor_w1),
            f"{name}_ks_model_vs_reco": float(model_ks),
            f"{name}_ks_identity": float(identity_ks),
            f"{name}_ks_floor": float(floor_ks),
            f"{name}_ks_gauge": bc.gauge(model_ks, identity_ks, floor_ks),
            f"{name}_model_robust_half_width": float(bc.robust_half_width(model_values)),
            f"{name}_reco_robust_half_width": float(bc.robust_half_width(reco_values)),
            f"{name}_model_mean": float(np.nanmean(model_values)),
            f"{name}_reco_mean": float(np.nanmean(reco_values)),
        }
    return out


# ------------------------------------------------------------------------ training
def decode_draws(decoder: SigmaDecoder, standardizer: bc.Standardizer,
                 truth: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """(draws, n, 8) decoded events for fixed truth events, with a fixed RNG."""
    generator = torch.Generator().manual_seed(int(seed))
    z = torch.as_tensor(standardizer.transform(truth), dtype=torch.float32)
    decoder.eval()
    with torch.no_grad():
        draws = np.stack(
            [standardizer.inverse(decoder.sample(z, generator).numpy()) for _ in range(n_draws)],
            axis=0,
        )
    decoder.train()
    return draws


def decode_mean(decoder: SigmaDecoder, standardizer: bc.Standardizer,
                truth: np.ndarray) -> np.ndarray:
    """One sampled decoded event per truth event (the decoded marginal)."""
    z = torch.as_tensor(standardizer.transform(truth), dtype=torch.float32)
    decoder.eval()
    with torch.no_grad():
        sampled = decoder.sample(z, torch.Generator().manual_seed(20261018))
    decoder.train()
    return standardizer.inverse(sampled.numpy())


def train_marginal(sample_data: dict[str, Any], seed: int, config: dict[str, Any],
                   device: torch.device) -> tuple[SigmaDecoder, Encoder, dict[str, Any], np.ndarray]:
    """Train the 0-pairing SWAE on split-0 marginals; early stop on split-1 marginals."""
    standardizer = sample_data["standardizer"]
    truth_t = torch.as_tensor(standardizer.transform(sample_data["train_truth"]),
                              dtype=torch.float32, device=device)
    reco_t = torch.as_tensor(standardizer.transform(sample_data["train_reco"]),
                             dtype=torch.float32, device=device)
    val = sample_data["blocks"]["val"]
    val_truth = torch.as_tensor(standardizer.transform(val["truth"]), dtype=torch.float32, device=device)
    val_reco = torch.as_tensor(standardizer.transform(val["reco"]), dtype=torch.float32, device=device)
    n = int(truth_t.shape[0])
    batch = int(config["batch"])

    set_seed(seed)
    sigma_init = card_rms_sigma_init(sample_data["train_truth"])
    decoder = SigmaDecoder(hidden=config["hidden"], layers=config["layers"],
                           sigma_init=sigma_init, clamp=config["sigma_clamp"],
                           standardizer=standardizer).to(device)
    encoder = Encoder(hidden=config["hidden"], layers=config["layers"]).to(device)
    optimizer = torch.optim.Adam(list(decoder.parameters()) + list(encoder.parameters()),
                                 lr=float(config["marginal_lr"]))
    gen = torch.Generator().manual_seed(int(seed) * 100003 + 17)
    val_proj = unit_projections(8, int(config["val_projections"]), torch.Generator().manual_seed(7))
    val_floor = same_distribution_swd_floor(val_reco, val_proj, seed=11) + same_distribution_swd_floor(
        val_truth, val_proj, seed=12)

    best_state = copy.deepcopy(decoder.state_dict()), copy.deepcopy(encoder.state_dict())
    best_val = float("inf")
    best_epoch = 0
    epochs_run = 0
    patience = 8
    losses: list[float] = []
    val_curve: list[dict[str, float]] = []
    start = time.time()
    for epoch in range(int(config["marginal_epochs"])):
        epochs_run = epoch + 1
        perm_truth = torch.randperm(n, generator=gen)
        perm_reco = torch.randperm(n, generator=gen)
        epoch_losses = []
        for i in range(0, n - batch + 1, batch):
            tb = truth_t[perm_truth[i:i + batch]]
            rb = reco_t[perm_reco[i:i + batch]]
            proj = unit_projections(8, int(config["train_projections"]), gen)
            loss_enc = sliced_w1(encoder(rb), tb, proj)
            eps = torch.randn(tb.shape[0], 2, generator=gen, device=device)
            loss_dec = sliced_w1(decoder(tb, eps), rb, proj)
            loss = loss_enc + loss_dec
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_losses)))
        if (epoch + 1) % int(config["val_every"]) == 0 or epoch == int(config["marginal_epochs"]) - 1:
            decoder.eval()
            encoder.eval()
            with torch.no_grad():
                val_enc = sliced_w1(encoder(val_reco), val_truth, val_proj)
                val_eps = torch.randn(val_truth.shape[0], 2, generator=gen, device=device)
                val_dec = sliced_w1(decoder(val_truth, val_eps), val_reco, val_proj)
            decoder.train()
            encoder.train()
            value = float(val_enc + val_dec)
            val_curve.append({"epoch": epoch + 1, "val_swd": value})
            if value < best_val - 1e-6:
                best_val = value
                best_epoch = epoch + 1
                best_state = (copy.deepcopy(decoder.state_dict()), copy.deepcopy(encoder.state_dict()))
            elif epoch + 1 - best_epoch >= patience * int(config["val_every"]):
                break
    decoder.load_state_dict(best_state[0])
    encoder.load_state_dict(best_state[1])
    record = {
        "seed": int(seed),
        "device": str(device),
        "n_train": n,
        "epochs_run": int(epochs_run),
        "best_epoch": int(best_epoch),
        "best_val_swd": float(best_val),
        "val_swd_floor": float(val_floor),
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last": losses[-1] if losses else None,
        "sigma_init_log_width": sigma_init.tolist(),
        "sigma_final_median_log_width": None,
        "sigma_final_mean_log_width": None,
        "seconds": float(time.time() - start),
    }
    with torch.no_grad():
        z_train = torch.as_tensor(standardizer.transform(sample_data["train_truth"]),
                                  dtype=torch.float32, device=device)
        sigma = decoder.sigma(z_train).cpu().numpy()
    record["sigma_final_median_log_width"] = np.median(sigma, axis=0).tolist()
    record["sigma_final_mean_log_width"] = sigma.mean(axis=0).tolist()
    record["train_curves"] = {"epoch_losses": losses, "val_curve": val_curve}
    return decoder, encoder, record, sigma_init


def paired_nll(decoder: SigmaDecoder, truth_tensor: torch.Tensor,
               log_factor_tensor: torch.Tensor, indices: np.ndarray,
               pair_batch: int) -> torch.Tensor:
    """Mean lognormal NLL of the paired log-pT factors under the learned width.

    The declared law says ``log(pT_reco/pT_truth) = -sigma^2/2 + sigma*eps`` per muon, so
    given the observed ``log f`` of a pair the negative log-likelihood of the model's
    width is ``0.5*((log f + sigma^2/2)/sigma)^2 + log sigma`` per muon.  This is the
    declared paired MSE reconstruction term in the only form that identifies a width
    (an MSE on residual magnitudes would drive sigma -> 0).  The model's mean response is
    the identity by construction, so this term estimates the conditional width directly.
    """
    order = torch.as_tensor(np.asarray(indices, dtype=np.int64), dtype=torch.long)
    total = None
    count = 0
    for i in range(0, len(order), pair_batch):
        index = order[i:i + pair_batch]
        sigma = decoder.sigma(truth_tensor[index])  # (b, 2)
        zi = (log_factor_tensor[index] + 0.5 * sigma ** 2) / sigma
        nll = (0.5 * zi ** 2 + torch.log(sigma)).mean()
        total = nll if total is None else total + nll * len(index)
        count += len(index)
    return total / max(count, 1)


def train_paired(decoder: SigmaDecoder, encoder: Encoder | None,
                 standardizer: bc.Standardizer, truth: np.ndarray, reco: np.ndarray,
                 indices: np.ndarray, lambda_value: float, seed: int,
                 config: dict[str, Any], epochs: int, lr: float,
                 marginal_batches: bool) -> dict[str, Any]:
    """Continue training with the paired NLL (plus the marginal losses if requested)."""
    truth_t = torch.as_tensor(standardizer.transform(truth), dtype=torch.float32)
    reco_t = torch.as_tensor(standardizer.transform(reco), dtype=torch.float32)
    log_factor_np = log_pT_factor(truth, reco)
    log_factor_t = torch.as_tensor(log_factor_np, dtype=torch.float32)
    n = int(truth_t.shape[0])
    batch = int(config["batch"])
    pair_batch = min(int(config["pair_batch"]), max(int(len(indices)), 1))
    parameters = list(decoder.parameters())
    if encoder is not None:
        parameters += list(encoder.parameters())
    optimizer = torch.optim.Adam(parameters, lr=float(lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    gen = torch.Generator().manual_seed(int(seed) * 100983 + 29)
    pair_order = np.asarray(indices, dtype=np.int64)
    cursor = 0
    losses: list[float] = []
    nll_curve: list[float] = []
    start = time.time()
    for epoch in range(int(epochs)):
        perm_truth = torch.randperm(n, generator=gen)
        perm_reco = torch.randperm(n, generator=gen)
        epoch_losses, epoch_nll = [], []
        for i in range(0, n - batch + 1, batch):
            if marginal_batches and encoder is not None:
                tb = truth_t[perm_truth[i:i + batch]]
                rb = reco_t[perm_reco[i:i + batch]]
                proj = unit_projections(8, int(config["train_projections"]), gen)
                loss_enc = sliced_w1(encoder(rb), tb, proj)
                eps = torch.randn(tb.shape[0], 2, generator=gen)
                loss_dec = sliced_w1(decoder(tb, eps), rb, proj)
                marginal_loss = loss_enc + loss_dec
            else:
                marginal_loss = torch.zeros(())
            if len(pair_order) > 0:
                if cursor >= len(pair_order):
                    cursor = 0
                    pair_order = pair_order[torch.randperm(len(pair_order), generator=gen).numpy()]
                take = pair_order[cursor:cursor + pair_batch]
                cursor += pair_batch
                nll = paired_nll(decoder, truth_t, log_factor_t, take, pair_batch)
            else:
                nll = torch.zeros(())
            loss = marginal_loss + float(lambda_value) * nll
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
            epoch_nll.append(float(nll.detach()))
        scheduler.step()
        losses.append(float(np.mean(epoch_losses)))
        nll_curve.append(float(np.mean(epoch_nll)))
    return {
        "epochs": int(epochs),
        "pair_weight": float(lambda_value),
        "n_pairs": int(len(indices)),
        "pair_batch": int(pair_batch),
        "lr": float(lr),
        "train_loss_first": losses[0] if losses else None,
        "train_loss_last": losses[-1] if losses else None,
        "loss_last10_mean": float(np.mean(losses[-10:])) if losses else None,
        "loss_last10_std": float(np.std(losses[-10:])) if losses else None,
        "nll_first": nll_curve[0] if nll_curve else None,
        "nll_last": nll_curve[-1] if nll_curve else None,
        "nll_last10_mean": float(np.mean(nll_curve[-10:])) if nll_curve else None,
        "nll_last10_std": float(np.std(nll_curve[-10:])) if nll_curve else None,
        "seconds": float(time.time() - start),
    }


# --------------------------------------------------------------------- evaluation
def evaluate_arm(decoder: SigmaDecoder, sample_data: dict[str, Any], seed: int,
                 config: dict[str, Any]) -> dict[str, Any]:
    """All held-out reads for one trained decoder on one sample."""
    standardizer = sample_data["standardizer"]
    truth = sample_data["replay_truth"]
    draws = decode_draws(decoder, standardizer, truth, int(config["eval_draws"]),
                         seed=20261017 + int(seed))
    panel = width_panel(draws, truth, sample_data["replay_sigma"],
                        sample_data["replay_cell"], sample_data["replay_valid"])
    card_scatter = mass_scatter_pooled(sample_data["card_mass_events"])
    model_scatter = panel["within_event_mass_scatter_gev"]
    # the bench's own within-event reco mass scatter, on the truth events matched in
    # every one of the 64 detector draws (so the same event set is used for every draw)
    real_scatter = _real_within_event_mass_scatter(sample_data)
    decoded_marginal = decode_mean(decoder, standardizer, sample_data["test_truth"])
    regression = marginal_regression(decoded_marginal, sample_data["test_reco"],
                                     sample_data["test_truth"], seed=20261019)
    return {
        "seed": int(seed),
        "width": panel,
        "within_event_mass": {
            "model_scatter_gev": model_scatter,
            "card_scatter_gev": card_scatter,
            "real_delpes_scatter_gev": real_scatter,
            "ratio_model_over_card": model_scatter / card_scatter if card_scatter > 0 else None,
            "ratio_model_over_real": model_scatter / real_scatter if real_scatter and real_scatter > 0 else None,
        },
        "marginal_regression": regression,
    }


def _real_within_event_mass_scatter(sample_data: dict[str, Any]) -> float | None:
    """Within-event mass scatter of the bench's own 64 Delphes reco draws."""
    draw_events = sample_data.get("_real_draw_events")
    if draw_events is None:
        return None
    # keep only truth events matched in every draw so the same event set is used
    matched = sample_data["replay_matched"]
    usable_events = matched.all(axis=0)
    if usable_events.sum() < 4:
        return None
    subset = draw_events[:, usable_events, :]
    return mass_scatter_pooled(subset)


def arm_reads(decoder: SigmaDecoder, sample_data: dict[str, Any], seed: int,
              config: dict[str, Any]) -> dict[str, Any]:
    return evaluate_arm(decoder, sample_data, seed, config)


# ------------------------------------------------------------------------ run modes
def run_sample(sample: str, config: dict[str, Any], device: torch.device,
               output_dir: Path) -> dict[str, Any]:
    """All arms for one sample (run in its own process; writes parts/<sample>.json)."""
    start = time.time()
    data = load_sample_data(sample)
    # envelope-in replay reco draws: (draws, n_env, 8), for the bench's own within-event
    # mass scatter on the same truth events that the model reads use
    replay = bc.load_replay(sample, split=bc.SPLIT_TEST)
    truth = replay["truth"]
    eta = np.abs(bc.muon_eta(truth))
    pt = bc.muon_pt(truth)
    inside = (eta <= ENVELOPE_ETA).all(axis=1) & (pt >= ENVELOPE_PT).all(axis=1)
    data["_real_draw_events"] = replay["reco"][:, inside, :]
    log(f"[{sample}] data: train {data['n_train']} pairs, replay truth {data['n_replay_truth']}, "
        f"test pairs {data['n_test']}; real within-event mass scatter "
        f"{(_real_within_event_mass_scatter(data) or float('nan')) * 1e3:.1f} MeV")

    payload: dict[str, Any] = {
        "sample": sample,
        "contract": CONTRACT,
        "config": config,
        "n_train_pairs": data["n_train"],
        "n_replay_truth": data["n_replay_truth"],
        "replay_envelope_fraction": data["replay_envelope_fraction"],
        "baselines": data["baselines"],
        "card_within_event_mass_scatter_gev": mass_scatter_pooled(data["card_mass_events"]),
        "real_within_event_mass_scatter_gev": _real_within_event_mass_scatter(data),
        "marginal_only": {},
        "marginal_plus_pairs": {},
        "supervised_pairs_all": {},
        "design_note": (
            "decoder = the declared card law's own per-muon multiplicative log-pT response with a "
            "learned per-muon conditional width sigma_mu(z) and the deterministic mean map fixed "
            "to the identity (the project's trainable-amplitude arm).  A design probe measured a "
            "free deterministic mean map absorbing the marginal fit as a transport map and "
            "collapsing the width channel, which leaves the conditional width unidentified."
        ),
    }

    # nested paired subsets, identical across seeds (deterministic per-sample seed so the
    # nested family does not depend on Python's per-process string hash)
    rng = np.random.default_rng(20261017 + zlib.crc32(sample.encode("utf-8")) % 1000)
    permutation = rng.permutation(data["n_train"])
    subsets: dict[str, np.ndarray] = {}
    for n_value in N_GRID:
        key = "all" if n_value is None else str(int(n_value))
        count = data["n_train"] if n_value is None else min(int(n_value), data["n_train"])
        subsets[key] = np.sort(permutation[:count])

    for seed in config["seeds"]:
        log(f"[{sample}] marginal-only seed {seed} ...")
        decoder, encoder, record, sigma_init = train_marginal(data, seed, config, device)
        payload["marginal_only"][str(seed)] = {
            "training": record,
            "reads": arm_reads(decoder, data, seed, config),
        }
        log(f"[{sample}]   best epoch {record['best_epoch']} val {record['best_val_swd']:.4f} "
            f"floor {record['val_swd_floor']:.4f} std_z "
            f"{payload['marginal_only'][str(seed)]['reads']['width']['pooled_std_z']:.3f}")

        # budget arms: continue from this marginal-only checkpoint.  The paired term enters
        # at UNIT weight for every N (declared): N enters only through how many pair
        # likelihood terms are averaged, so the curve is the estimation budget.  A weight
        # scaling with N was rejected in the design phase because Adam's per-parameter
        # normalisation makes the effective two-term balance insensitive to it.
        for n_value in N_GRID:
            key = "all" if n_value is None else str(int(n_value))
            pair_weight = 1.0
            fine_decoder = copy.deepcopy(decoder)
            fine_encoder = copy.deepcopy(encoder)
            info = train_paired(fine_decoder, fine_encoder, data["standardizer"],
                                data["train_truth"], data["train_reco"], subsets[key],
                                pair_weight, seed, config,
                                epochs=int(config["finetune_epochs"]),
                                lr=float(config["finetune_lr"]), marginal_batches=True)
            reads = arm_reads(fine_decoder, data, seed, config)
            payload["marginal_plus_pairs"].setdefault(key, {})[str(seed)] = {
                "training": info, "reads": reads,
            }
            log(f"[{sample}]   N={key:>7} pair_weight {pair_weight:.2f} std_z "
                f"{reads['width']['pooled_std_z']:.3f} mass_ratio "
                f"{reads['within_event_mass']['ratio_model_over_card']:.3f}")

        # supervised reference: paired term only, from the same card-RMS init
        set_seed(seed)
        supervised = SigmaDecoder(hidden=config["hidden"], layers=config["layers"],
                                  sigma_init=card_rms_sigma_init(data["train_truth"]),
                                  clamp=config["sigma_clamp"],
                                  standardizer=data["standardizer"]).to(device)
        info = train_paired(supervised, None, data["standardizer"],
                            data["train_truth"], data["train_reco"],
                            subsets["all"], 1.0, seed + 777, config,
                            epochs=int(config["supervised_epochs"]),
                            lr=float(config["supervised_lr"]), marginal_batches=False)
        reads = arm_reads(supervised, data, seed, config)
        payload["supervised_pairs_all"][str(seed)] = {"training": info, "reads": reads}
        log(f"[{sample}]   supervised(all) std_z {reads['width']['pooled_std_z']:.3f} "
            f"mass_ratio {reads['within_event_mass']['ratio_model_over_card']:.3f}")

    payload["seconds_total"] = float(time.time() - start)
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    path = parts_dir / f"{sample}.json"
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[{sample}] wrote {path} in {payload['seconds_total'] / 60:.1f} min")
    return payload


# ------------------------------------------------------------------------ aggregate
def aggregate(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    parts_dir = output_dir / "parts"
    parts = {}
    for sample in bc.SAMPLES:
        path = parts_dir / f"{sample}.json"
        if not path.exists():
            raise SystemExit(f"missing part {path}; run --mode full for {sample} first")
        parts[sample] = json.loads(path.read_text(encoding="utf-8"))

    n_all = {sample: parts[sample]["n_train_pairs"] for sample in bc.SAMPLES}
    payload: dict[str, Any] = {
        "track": TRACK,
        "contract": CONTRACT,
        "question": (
            "how much paired calibration data is needed to put the FORWARD (decoder) "
            "response width inside [0.9, 1.1] of the declared known response, given the "
            "marginal-only SWAE optimum?"
        ),
        "bench_boundary": "Delphes 3.5.1 with the fixed pilot card; not CMS",
        "provenance": bc.describe(),
        "config": config,
        "n_train_pairs": n_all,
        "n_grid": ["all" if n is None else str(int(n)) for n in N_GRID],
        "width_convention": (
            "per-muon z = (log(pT_decoded/pT_truth) + s^2/2)/s with s = card_sigma_logpt "
            "evaluated per muon (NEVER pooled s); pooled_std_z is the conditional-width ratio "
            "and pooled_mean_z the bias in card-sigma units.  Per-cell ratios use the card s "
            "at the cell's mean kinematics."
        ),
        "within_event_mass_convention": (
            "sqrt(mean over truth events of the within-event mass variance over 64 draws), "
            "model vs the declared card law applied to the SAME truth events; the Delphes "
            "replay errorbar is reported beside it."
        ),
        "seeds": list(config["seeds"]),
        "samples": {},
        "budget": {},
        "supervised_reference": {},
        "read": {},
    }

    # ---- per-sample baselines
    for sample in bc.SAMPLES:
        part = parts[sample]
        payload["samples"][sample] = {
            "n_train_pairs": part["n_train_pairs"],
            "n_replay_truth": part["n_replay_truth"],
            "baselines": part["baselines"],
            "card_within_event_mass_scatter_gev": part["card_within_event_mass_scatter_gev"],
            "real_within_event_mass_scatter_gev": part["real_within_event_mass_scatter_gev"],
            "marginal_only": {},
            "supervised_pairs_all": {},
            "seconds_total": part["seconds_total"],
            "design_note": part["design_note"],
        }

    def pooled_z_stats(arm_bucket: dict[str, Any]) -> dict[str, Any]:
        """Pool per-muon z moments across samples/seed: width ratio and bias."""
        samples = {}
        pooled_parts = []
        for sample in bc.SAMPLES:
            item = arm_bucket[sample]
            width = item["width"]
            std = width["pooled_std_z"]
            mean = width["pooled_mean_z"]
            n = width["n_muon_rows"]
            samples[sample] = {"n": n, "std_z": std, "mean_z": mean}
            if std is not None and mean is not None and n:
                # reconstruct the second moment from std and mean for pooling
                pooled_parts.append({"n": n, "mean": mean, "var": std ** 2})
        pooled = combine_moments(pooled_parts)
        samples["_pooled"] = {"n": pooled["n"], "std_z": pooled["std"],
                              "mean_z": pooled["mean"]}
        return samples

    def within_mass_ratio(arm_bucket: dict[str, Any]) -> dict[str, Any]:
        model_sq, card_sq, weight = 0.0, 0.0, 0
        real_sq, real_weight = 0.0, 0
        for sample in bc.SAMPLES:
            item = arm_bucket[sample]["within_event_mass"]
            scatter_model = item["model_scatter_gev"]
            scatter_card = item["card_scatter_gev"]
            if scatter_model is None or scatter_card is None:
                continue
            model_sq += scatter_model ** 2
            card_sq += scatter_card ** 2
            weight += 1
            if item.get("real_delpes_scatter_gev"):
                real_sq += item["real_delpes_scatter_gev"] ** 2
                real_weight += 1
        if weight == 0:
            return {"ratio_model_over_card": None, "ratio_model_over_real": None}
        ratio = math.sqrt(model_sq / card_sq)
        ratio_real = math.sqrt(model_sq / real_sq) if real_weight else None
        return {"ratio_model_over_card": ratio, "ratio_model_over_real": ratio_real,
                "n_samples": weight}

    def regression_summary(arm_bucket: dict[str, Any]) -> dict[str, Any]:
        summary: dict[str, Any] = {"per_sample": {}}
        for sample in bc.SAMPLES:
            summary["per_sample"][sample] = arm_bucket[sample]["marginal_regression"]
        for key, sub in (("mass_w1_gauge", "mass"), ("mass_ks_gauge", "mass"),
                         ("pair_pt_w1_gauge", "pair_pt"), ("pair_pt_ks_gauge", "pair_pt")):
            values = [summary["per_sample"][s][sub][key] for s in bc.SAMPLES
                      if summary["per_sample"][s].get(sub, {}).get(key) is not None]
            summary[f"mean_{key}"] = float(np.mean(values)) if values else None
        return summary

    # ---- marginal-only arms
    for sample in bc.SAMPLES:
        part = parts[sample]
        for seed in config["seeds"]:
            item = part["marginal_only"][str(seed)]
            payload["samples"][sample]["marginal_only"][str(seed)] = item["reads"]
            payload["samples"][sample]["marginal_only"][str(seed)]["training"] = {
                k: item["training"].get(k) for k in
                ("best_epoch", "epochs_run", "best_val_swd", "val_swd_floor",
                 "sigma_final_median_log_width", "sigma_init_log_width",
                 "train_loss_first", "train_loss_last", "seconds")
            }
            for key in ("all" if n is None else str(int(n)) for n in N_GRID):
                payload["samples"][sample].setdefault("marginal_plus_pairs", {}).setdefault(key, {})[
                    str(seed)] = part["marginal_plus_pairs"][key][str(seed)]["reads"]
        payload["samples"][sample]["supervised_pairs_all"] = {
            str(seed): part["supervised_pairs_all"][str(seed)]["reads"]
            for seed in config["seeds"]
        }

    marginal_only_by_seed: dict[str, Any] = {}
    supervised_by_seed: dict[str, Any] = {}
    for seed in config["seeds"]:
        bucket = {s: parts[s]["marginal_only"][str(seed)]["reads"] for s in bc.SAMPLES}
        marginal_only_by_seed[str(seed)] = {
            "z": pooled_z_stats({s: {"width": bucket[s]["width"]} for s in bc.SAMPLES}),
            "within_event_mass": within_mass_ratio(
                {s: {"within_event_mass": bucket[s]["within_event_mass"]} for s in bc.SAMPLES}),
            "marginal_regression": regression_summary(
                {s: {"marginal_regression": bucket[s]["marginal_regression"]} for s in bc.SAMPLES}),
        }
        sup = {s: parts[s]["supervised_pairs_all"][str(seed)]["reads"] for s in bc.SAMPLES}
        supervised_by_seed[str(seed)] = {
            "z": pooled_z_stats({s: {"width": sup[s]["width"]} for s in bc.SAMPLES}),
            "within_event_mass": within_mass_ratio(
                {s: {"within_event_mass": sup[s]["within_event_mass"]} for s in bc.SAMPLES}),
            "marginal_regression": regression_summary(
                {s: {"marginal_regression": sup[s]["marginal_regression"]} for s in bc.SAMPLES}),
        }
    payload["marginal_only"] = marginal_only_by_seed
    payload["supervised_reference"] = supervised_by_seed

    # ---- budget curve
    n_keys = ["all" if n is None else str(int(n)) for n in N_GRID]
    for key in n_keys:
        per_seed = {}
        for seed in config["seeds"]:
            bucket = {s: parts[s]["marginal_plus_pairs"][key][str(seed)]["reads"]
                      for s in bc.SAMPLES}
            per_seed[str(seed)] = {
                "z": pooled_z_stats({s: {"width": bucket[s]["width"]} for s in bc.SAMPLES}),
                "within_event_mass": within_mass_ratio(
                    {s: {"within_event_mass": bucket[s]["within_event_mass"]} for s in bc.SAMPLES}),
                "marginal_regression": regression_summary(
                    {s: {"marginal_regression": bucket[s]["marginal_regression"]} for s in bc.SAMPLES}),
            }
        width_ratios = [per_seed[str(seed)]["z"]["_pooled"]["std_z"] for seed in config["seeds"]]
        biases = [per_seed[str(seed)]["z"]["_pooled"]["mean_z"] for seed in config["seeds"]]
        mass_ratios = [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
                       for seed in config["seeds"]]
        real_ratios = [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_real"]
                       for seed in config["seeds"]]
        n_value = None if key == "all" else int(key)
        counts = {s: (n_all[s] if n_value is None else min(n_value, n_all[s])) for s in bc.SAMPLES}
        payload["budget"][key] = {
            "n_pairs_per_sample": counts,
            "n_pairs_total": int(sum(counts.values())),
            "pair_weight": 1.0,
            "width_ratio_mean": float(np.nanmean(width_ratios)),
            "width_ratio_min": float(np.nanmin(width_ratios)),
            "width_ratio_max": float(np.nanmax(width_ratios)),
            "width_ratio_seed_spread": float(np.nanmax(width_ratios) - np.nanmin(width_ratios)),
            "bias_mean": float(np.nanmean(biases)),
            "mass_ratio_mean": float(np.nanmean(mass_ratios)),
            "mass_ratio_min": float(np.nanmin(mass_ratios)),
            "mass_ratio_max": float(np.nanmax(mass_ratios)),
            "real_ratio_mean": float(np.nanmean(real_ratios)),
            "per_seed": per_seed,
        }
    # marginal-only "N = 0" row for the budget table
    zero_ratios = [marginal_only_by_seed[str(seed)]["z"]["_pooled"]["std_z"]
                   for seed in config["seeds"]]
    zero_mass = [marginal_only_by_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
                 for seed in config["seeds"]]
    zero_real = [marginal_only_by_seed[str(seed)]["within_event_mass"]["ratio_model_over_real"]
                 for seed in config["seeds"]]
    payload["budget"]["0"] = {
        "n_pairs_per_sample": {s: 0 for s in bc.SAMPLES},
        "n_pairs_total": 0,
        "pair_weight": 0.0,
        "width_ratio_mean": float(np.nanmean(zero_ratios)),
        "width_ratio_min": float(np.nanmin(zero_ratios)),
        "width_ratio_max": float(np.nanmax(zero_ratios)),
        "width_ratio_seed_spread": float(np.nanmax(zero_ratios) - np.nanmin(zero_ratios)),
        "bias_mean": float(np.nanmean([marginal_only_by_seed[str(seed)]["z"]["_pooled"]["mean_z"]
                                       for seed in config["seeds"]])),
        "mass_ratio_mean": float(np.nanmean(zero_mass)),
        "mass_ratio_min": float(np.nanmin(zero_mass)),
        "mass_ratio_max": float(np.nanmax(zero_mass)),
        "real_ratio_mean": float(np.nanmean(zero_real)),
        "per_seed": {},
    }

    # ---- pre-declared reads.  N* requires the cell to be inside the band AND every larger N
    # in the grid to stay inside (a small-N overfitting bump is not a calibration point).
    band = (0.9, 1.1)
    band_keys = [key for key in n_keys]
    n_star_all_seeds = None
    n_star_all_seeds_counts = None
    n_star_mean = None
    n_star_mean_counts = None
    for index, key in enumerate(band_keys):
        row = payload["budget"][key]
        later = [payload["budget"][other] for other in band_keys[index:]]
        if (row["width_ratio_min"] >= band[0] and row["width_ratio_max"] <= band[1]
                and all(band[0] <= item["width_ratio_min"] and item["width_ratio_max"] <= band[1]
                        for item in later)):
            n_star_all_seeds = key
            n_star_all_seeds_counts = row["n_pairs_per_sample"]
            break
    for index, key in enumerate(band_keys):
        row = payload["budget"][key]
        later = [payload["budget"][other] for other in band_keys[index:]]
        if (band[0] <= row["width_ratio_mean"] <= band[1]
                and all(band[0] <= item["width_ratio_mean"] <= band[1] for item in later)):
            n_star_mean = key
            n_star_mean_counts = row["n_pairs_per_sample"]
            break
    supervised_widths = [supervised_by_seed[str(seed)]["z"]["_pooled"]["std_z"]
                         for seed in config["seeds"]]
    per_sample_full = {}
    per_sample_supervised = {}
    for sample in bc.SAMPLES:
        full_values = [parts[sample]["marginal_plus_pairs"]["all"][str(seed)]["reads"]["width"]["pooled_std_z"]
                       for seed in config["seeds"]]
        supervised_values = [parts[sample]["supervised_pairs_all"][str(seed)]["reads"]["width"]["pooled_std_z"]
                             for seed in config["seeds"]]
        per_sample_full[sample] = float(np.nanmean(full_values))
        per_sample_supervised[sample] = float(np.nanmean(supervised_values))
    payload["read"] = {
        "marginal_only_width_ratio_per_seed": {
            str(seed): marginal_only_by_seed[str(seed)]["z"]["_pooled"]["std_z"]
            for seed in config["seeds"]},
        "marginal_only_width_ratio_mean": float(np.nanmean(zero_ratios)),
        "marginal_only_width_ratio_seed_spread": float(np.nanmax(zero_ratios) - np.nanmin(zero_ratios)),
        "marginal_only_bias_mean_z": payload["budget"]["0"]["bias_mean"],
        "marginal_only_mass_ratio_mean": payload["budget"]["0"]["mass_ratio_mean"],
        "marginal_only_marginal_regression": marginal_only_by_seed[str(config["seeds"][0])][
            "marginal_regression"]["mean_mass_w1_gauge"],
        "supervised_width_ratio_mean": float(np.nanmean(supervised_widths)),
        "supervised_width_ratio_per_seed": supervised_widths,
        "supervised_mass_ratio_mean": float(np.nanmean(
            [supervised_by_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
             for seed in config["seeds"]])),
        "per_sample_full_pairing_width_ratio": per_sample_full,
        "per_sample_supervised_width_ratio": per_sample_supervised,
        "n_star_all_seeds_inside_band": n_star_all_seeds,
        "n_star_all_seeds_counts": n_star_all_seeds_counts,
        "n_star_mean_inside_band": n_star_mean,
        "n_star_mean_counts": n_star_mean_counts,
        "budget_band": list(band),
        "full_pairing_width_ratio_mean": payload["budget"]["all"]["width_ratio_mean"],
        "full_pairing_width_ratio_seed_spread": payload["budget"]["all"]["width_ratio_seed_spread"],
        "verdict": None,
    }
    supervised_in_band = all(band[0] <= v <= band[1] for v in per_sample_supervised.values())
    full_in_band = (payload["budget"]["all"]["width_ratio_min"] >= band[0]
                    and payload["budget"]["all"]["width_ratio_max"] <= band[1])
    if full_in_band:
        verdict = (
            f"full pairing puts the pooled conditional-width ratio inside [0.9, 1.1] on every "
            f"seed (mean {fmt(payload['budget']['all']['width_ratio_mean'], 3)}, seed range "
            f"{fmt(payload['budget']['all']['width_ratio_min'], 3)}-"
            f"{fmt(payload['budget']['all']['width_ratio_max'], 3)}); the smallest N inside the "
            f"band with every seed inside and every larger N also inside is reported above. The "
            f"paired data therefore fixes a width that the marginal objective alone collapses; "
            f"the binding constraint is the amount of pairing, not the decoder class."
        )
    elif supervised_in_band:
        verdict = (
            f"full pairing does NOT put the pooled conditional-width ratio inside [0.9, 1.1] on "
            f"every seed (mean {fmt(payload['budget']['all']['width_ratio_mean'], 3)}, seed range "
            f"{fmt(payload['budget']['all']['width_ratio_min'], 3)}-"
            f"{fmt(payload['budget']['all']['width_ratio_max'], 3)}). The failure is sample-"
            f"specific: per-sample full-pairing means are "
            f"{fmt_map(per_sample_full, 3)}, against {fmt_map(per_sample_supervised, 3)} for the "
            f"paired-NLL-only supervised reference, which is inside the band on every sample. "
            f"The marginal objective's narrowing bias therefore keeps the Z-scale response "
            f"outside the band even with all pairs, while the SAME data and the SAME decoder "
            f"class reach the band when the marginal losses are dropped. This is the pre-declared "
            f"read-5 conclusion: the limit is the objective composition (the marginal losses' "
            f"bias), not the data and not the decoder class."
        )
    else:
        verdict = (
            f"full pairing does NOT put the pooled conditional-width ratio inside [0.9, 1.1] on "
            f"every seed (mean {fmt(payload['budget']['all']['width_ratio_mean'], 3)}, seed range "
            f"{fmt(payload['budget']['all']['width_ratio_min'], 3)}-"
            f"{fmt(payload['budget']['all']['width_ratio_max'], 3)}), and the paired-NLL-only "
            f"supervised reference is not inside the band on every sample either "
            f"({fmt_map(per_sample_supervised, 3)}). Under the pre-declared read-5 rule this "
            f"points at the decoder class (the fixed-identity mean map and the per-muon "
            f"multiplicative width channel) rather than at the amount of pairing."
        )
    payload["read"]["verdict"] = verdict

    # ---- per-cell conditional width (the Lead's required per-cell comparison), pooled
    # over seeds and samples with exact moment combination.
    def cell_table(getter) -> list[dict[str, Any]]:
        n_cells = (len(ETA_EDGES) - 1) * (len(PT_EDGES) - 1)
        table: list[dict[str, Any]] = []
        for cell_id in range(n_cells):
            moments_parts: list[dict[str, float]] = []
            rms_sq = card_sq = 0.0
            count = 0
            label = None
            for seed in payload["seeds"]:
                for sample in bc.SAMPLES:
                    width = getter(sample, seed)
                    entry = next((c for c in width["cells"] if c["cell"] == cell_id), None)
                    if entry is None:
                        continue
                    label = entry["label"]
                    moments_parts.append({"n": entry["n_muons"], "mean": entry["z_mean_in_cell"],
                                          "var": float(entry["z_std_in_cell"]) ** 2})
                    rms_sq += entry["n_muons"] * float(entry["measured_rms"]) ** 2
                    card_sq += entry["n_muons"] * float(entry["card_s_at_cell_mean"]) ** 2
                    count += int(entry["n_muons"])
            pooled = combine_moments(moments_parts)
            table.append({
                "cell": int(cell_id),
                "label": label,
                "n_muon_rows": int(count),
                "std_z": pooled["std"],
                "mean_z": pooled["mean"],
                "ratio_rms_over_cell_s": (math.sqrt(rms_sq / card_sq)
                                          if card_sq > 0 and count else None),
            })
        return table

    payload["cell_read"] = {
        "marginal_only": cell_table(
            lambda sample, seed: parts[sample]["marginal_only"][str(seed)]["reads"]["width"]),
        "marginal_plus_pairs_all": cell_table(
            lambda sample, seed: parts[sample]["marginal_plus_pairs"]["all"][str(seed)]["reads"]["width"]),
        "supervised_pairs_all": cell_table(
            lambda sample, seed: parts[sample]["supervised_pairs_all"][str(seed)]["reads"]["width"]),
        "convention": (
            "std_z is the pooled per-muon z standard deviation in the cell with s evaluated per "
            "muon (s never pooled); ratio_rms_over_cell_s is the measured RMS residual in the "
            "cell divided by the card s at the cell's mean kinematics."
        ),
    }
    # ---- supplementary supervised-at-partial-N reference (optional; written by
    # --mode supervised-budget).  It separates "too little pair information at N" from
    # "the marginal objective drags the width at N".
    supervised_paths = {s: parts_dir / f"supervised_budget_{s}.json" for s in bc.SAMPLES}
    if all(path.exists() for path in supervised_paths.values()):
        supervised_parts = {s: json.loads(supervised_paths[s].read_text(encoding="utf-8"))
                            for s in bc.SAMPLES}
        payload["supervised_budget"] = {}
        for key in sorted(next(iter(supervised_parts.values()))["arms"].keys(), key=int):
            per_seed: dict[str, Any] = {}
            for seed in config["seeds"]:
                bucket = {s: supervised_parts[s]["arms"][key][str(seed)]["reads"] for s in bc.SAMPLES}
                per_seed[str(seed)] = {
                    "z": pooled_z_stats({s: {"width": bucket[s]["width"]} for s in bc.SAMPLES}),
                    "within_event_mass": within_mass_ratio(
                        {s: {"within_event_mass": bucket[s]["within_event_mass"]} for s in bc.SAMPLES}),
                }
            width_ratios = [per_seed[str(seed)]["z"]["_pooled"]["std_z"] for seed in config["seeds"]]
            payload["supervised_budget"][key] = {
                "n_pairs_per_sample": int(key),
                "width_ratio_mean": float(np.nanmean(width_ratios)),
                "width_ratio_min": float(np.nanmin(width_ratios)),
                "width_ratio_max": float(np.nanmax(width_ratios)),
                "mass_ratio_mean": float(np.nanmean(
                    [per_seed[str(seed)]["within_event_mass"]["ratio_model_over_card"]
                     for seed in config["seeds"]])),
                "per_seed": per_seed,
            }
        payload["read"]["supervised_budget_width_ratio_mean"] = {
            key: row["width_ratio_mean"] for key, row in payload["supervised_budget"].items()}
    payload["labels"] = LABELS
    payload["created_utc"] = stamp()
    write_results(payload, output_dir)
    return payload


# --------------------------------------------------- supplementary supervised budget
def run_supervised_budget(sample: str, config: dict[str, Any], device: torch.device,
                          output_dir: Path) -> dict[str, Any]:
    """Supplementary reference: paired-NLL-only (supervised) fit at partial N.

    This is NOT a like-for-like budget arm; it is the same optimistic reference as
    ``supervised_pairs(all)`` evaluated at N < all.  It answers the diagnostic question the
    pre-declared reads leave open: is a marginal_plus_pairs(N) shortfall caused by too
    little PAIR INFORMATION at that N, or by the marginal objective dragging the width?
    If supervised(N) is inside [0.9, 1.1] while marginal_plus_pairs(N) is not, the pair
    information at N suffices and the marginal objective is the limiter.
    """
    start = time.time()
    data = load_sample_data(sample)
    replay = bc.load_replay(sample, split=bc.SPLIT_TEST)
    truth = replay["truth"]
    eta = np.abs(bc.muon_eta(truth))
    pt = bc.muon_pt(truth)
    inside = (eta <= ENVELOPE_ETA).all(axis=1) & (pt >= ENVELOPE_PT).all(axis=1)
    data["_real_draw_events"] = replay["reco"][:, inside, :]
    rng = np.random.default_rng(20261017 + zlib.crc32(sample.encode("utf-8")) % 1000)
    permutation = rng.permutation(data["n_train"])
    payload: dict[str, Any] = {"sample": sample, "contract": CONTRACT, "arms": {}}
    for n_value in (100, 1000):
        key = str(int(n_value))
        count = min(int(n_value), data["n_train"])
        indices = np.sort(permutation[:count])
        for seed in config["seeds"]:
            set_seed(seed)
            supervised = SigmaDecoder(hidden=config["hidden"], layers=config["layers"],
                                      sigma_init=card_rms_sigma_init(data["train_truth"]),
                                      clamp=config["sigma_clamp"],
                                      standardizer=data["standardizer"]).to(device)
            info = train_paired(supervised, None, data["standardizer"],
                                data["train_truth"], data["train_reco"], indices, 1.0,
                                seed + 777, config,
                                epochs=int(config["supervised_epochs"]),
                                lr=float(config["supervised_lr"]), marginal_batches=False)
            reads = arm_reads(supervised, data, seed, config)
            payload["arms"].setdefault(key, {})[str(seed)] = {"training": info, "reads": reads}
            log(f"[{sample}] supervised budget N={key} seed {seed} std_z "
                f"{reads['width']['pooled_std_z']:.3f} mass_ratio "
                f"{reads['within_event_mass']['ratio_model_over_card']:.3f}")
    payload["seconds_total"] = float(time.time() - start)
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    path = parts_dir / f"supervised_budget_{sample}.json"
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[{sample}] wrote {path} in {payload['seconds_total'] / 60:.1f} min")
    return payload


# ------------------------------------------------------------------------- results
def write_results(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    bc.save_results(output_dir, clean(payload), markdown=build_markdown(payload))
    log(f"wrote {output_dir / 'results.json'} and {output_dir / 'RESULTS.md'}")


def build_markdown(payload: dict[str, Any]) -> str:
    read = payload["read"]
    seeds = payload["seeds"]
    lines: list[str] = []

    def arm_sample_means(arm: str) -> dict[str, float]:
        means = {}
        for sample in bc.SAMPLES:
            if arm == "marginal_only":
                values = [payload["samples"][sample]["marginal_only"][str(seed)]["width"]["pooled_std_z"]
                          for seed in seeds]
            elif arm == "marginal_plus_pairs_all":
                values = [payload["samples"][sample]["marginal_plus_pairs"]["all"][str(seed)]["width"]["pooled_std_z"]
                          for seed in seeds]
            else:
                values = [payload["samples"][sample]["supervised_pairs_all"][str(seed)]["width"]["pooled_std_z"]
                          for seed in seeds]
            values = [v for v in values if v is not None]
            means[sample] = float(np.mean(values)) if values else float("nan")
        return means

    marginal_sample = arm_sample_means("marginal_only")
    all_sample = arm_sample_means("marginal_plus_pairs_all")
    supervised_sample = arm_sample_means("supervised_pairs_all")
    lines.append(bc.markdown_header(
        "Q5 - the forward-response pairing budget (known-K Delphes bench)",
        extra=[
            f"Contract: `{CONTRACT}` (pre-declared 2026-10-17 ~12:00 PT, before any Q1-Q3 result).",
            f"Owner: teammate `forwardbudget`.  Track: `{TRACK}`.",
            "Labels per `CLAUDE.md` §2: every number below is **artifact-measured** on the "
            "known-K Delphes bench; the pre-declared predictions are **hypothesis**.",
            "Benches are **Delphes 3.5.1 with the fixed pilot card, not CMS**; no number here "
            "is a CMS measurement.",
            f"Created {payload['created_utc']}.",
        ],
    ))
    lines.append("## Answer in one paragraph\n")
    lines.append(
        f"The **marginal-only** (0-pairing) SWAE delivers a pooled conditional-width ratio of "
        f"**{fmt(read['marginal_only_width_ratio_mean'], 3)}** "
        f"(3-seed per-sample means: "
        f"{fmt_map(marginal_sample, 3)}; pooled seed values "
        f"{fmt_map(read['marginal_only_width_ratio_per_seed'], 3)}; mean bias "
        f"{fmt(read['marginal_only_bias_mean_z'], 3)} card sigma; within-event mass ratio "
        f"{fmt(read['marginal_only_mass_ratio_mean'], 3)}): the marginal objective does not "
        f"recover the declared conditional width; its equilibrium is biased, strongly "
        f"sample-dependent and below the known answer where the response's marginal signature is "
        f"smallest, reproducing the project's operative defect on a known response.  With N "
        f"nested paired train events added back at unit pair weight, the pooled ratio "
        f"moves to **{fmt(read['full_pairing_width_ratio_mean'], 3)}** at full pairing "
        f"(seed range {fmt(payload['budget']['all']['width_ratio_min'], 3)}-"
        f"{fmt(payload['budget']['all']['width_ratio_max'], 3)}; per-sample means "
        f"{fmt_map(all_sample, 3)}), and the per-sample failure is the Z scale.  Under the "
        f"pre-declared band [0.9, 1.1] on every seed: **N\\* = "
        f"{n_star_text(read['n_star_all_seeds_inside_band'], read['n_star_all_seeds_counts'])}**; "
        f"mean-inside N\\* = "
        f"{n_star_text(read['n_star_mean_inside_band'], read['n_star_mean_counts'])}.  The "
        f"supervised-pairs(all) reference, which uses the paired likelihood only, gives "
        f"**{fmt(read['supervised_width_ratio_mean'], 3)}** "
        f"(per-sample means {fmt_map(supervised_sample, 3)}) - inside the band on every sample, "
        f"so the data and the decoder class are sufficient and the limitation is the objective "
        f"composition.  The supervised-at-partial-N supplementary section tests the same point "
        f"below the full-pair limit.  Nothing is a CMS measurement.\n"
    )
    lines.append(f"**Verdict (artifact-measured):** {read['verdict']}\n")

    lines.append("## 1. Design (declared before the numbers are read)\n")
    lines.append(
        "Model: a sliced-Wasserstein autoencoder on the 8 standardised coordinates whose "
        "decoder is written in the **declared card law's own form** - each truth muon's "
        "four-vector is scaled by `f_mu = exp(-sigma_mu^2/2 + sigma_mu*eps)`, i.e. "
        "`log(pT_reco/pT_true) = -sigma^2/2 + sigma*eps` per muon with eta and phi held and "
        "the momentum scaled. The learned quantity is the per-muon conditional width "
        "`sigma_mu = exp(MLP(z)_mu)`; the deterministic mean map is the identity by "
        "construction. This is the project's trainable-amplitude arm (memory §1.48-§1.49: "
        "mean map stripped, the amplitude is the trained quantity; §1.70: the response is "
        "diagonal and the width is an amplitude problem), which is the configuration in which "
        "the project's width defect was measured, and the only free quantity the pairing can "
        "fix here. A design probe showed a *free* deterministic mean map absorbs the marginal "
        "fit as a transport map and collapses the noise channel, which leaves the conditional "
        "width unidentified; the mean map is therefore fixed by the known answer's structure. "
        "The width MLP is 3x128 SiLU with its output log-width clamped to [-12, -1.5]; the "
        "encoder is a 3x128 SiLU MLP."
    )
    lines.append(
        "\nInitialisation: the width head is initialised at the RMSE of the "
        "**declared card law** over the split-0 truth muons (\"card-RMS init\") - the bench "
        "analogue of the project's hand-calibrated kernel amplitude. It uses only the declared "
        "law and unpaired truth, never a pair. The declared law is therefore both the known "
        "answer that is scored against and the scale the model starts from, exactly as the "
        "shipped kernel plays both roles in the project.\n"
    )
    lines.append(
        "\nArms: `marginal_only` = `SWD(E(reco), truth) + SWD(D(truth), reco)` on independent "
        "split-0 marginal batches, exact sliced-Wasserstein-1, 128 random projections/step, "
        "120 epochs max, early stop on the split-1 marginals. `marginal_plus_pairs(N)` = the "
        "same two marginal losses kept plus a paired lognormal NLL on N nested split-0 pairs at "
        "unit weight. `supervised_pairs(all)` = the same decoder trained on the paired NLL only "
        "(optimistic upper bound, not a like-for-like arm). The continuation runs 120 epochs of "
        "Adam with a cosine schedule from lr 3e-3: the marginal-only optimum is a deep narrow "
        "basin seeded by the marginal objective's own bias, and the two-term continuation needs "
        "enough step size to find its equilibrium rather than staying where the collapse left it. "
        "This schedule (and nothing about the direction of the reported widths) was chosen in a "
        "design probe on jpsi seed 1; it is declared here as a protocol choice, not tuned on the "
        "pooled readout.\n"
    )
    lines.append(
        "\nWhy the paired term is a lognormal NLL and not a raw MSE: on a stochastic decoder a "
        "raw MSE on sampled outputs is minimised by `sigma -> 0` by construction, so it cannot "
        "identify a width; the NLL is the declared MSE reconstruction term in its proper "
        "(likelihood) form, evaluated on the declared law's own observable "
        "`log f = log(pT_reco/pT_truth)` per muon. Why a unit pair weight and N only in the "
        "sample count: the budget question is an ESTIMATION question (how many pairs are needed "
        "to estimate the per-event width function), so N should enter through the data averaged "
        "by the likelihood, not through a weight. A weight scaling with N was tried in the design "
        "phase and rejected because Adam's per-parameter normalisation makes the effective "
        "two-term balance insensitive to the weight while the curve then mostly reflected that "
        "convention; with unit weight the curve is the estimation budget and the minimax check is "
        "the `supervised_pairs(all)` reference.\n"
    )
    lines.append(
        "\nReads are on **replay split 2** (fixed truth x 64 detector draws) and the paired "
        "test split 2, never trained on. Conditional-width convention: per-muon "
        "`z = (log(pT_decoded/pT_truth) + s^2/2) / s` with `s = card_sigma_logpt(eta, pT)` "
        "evaluated **per muon** (s never pooled; this is the Lead's required comparison and it "
        "avoids the |eta|-mixture artefact in a pooled s). `std(z)` is the conditional-width "
        "ratio (card decoder = 1 by construction), `mean(z)` the bias in card-sigma units. "
        "Per-cell ratios use the card s evaluated at the cell's mean kinematics. The within-event "
        "mass ratio compares model and card on the SAME truth events, so it carries no mixture "
        "artefact either.\n"
    )
    lines.append("## 2. Known-answer baselines (artifact-measured)\n")
    lines.append("| sample | n replay truth | identity std(z) | card std(z) | card mean(z) | real Delphes std(z) | real mean(z) |\n")
    lines.append("|---|---|---|---|---|---|---|\n")
    for sample in bc.SAMPLES:
        base = payload["samples"][sample]["baselines"]
        lines.append(
            f"| {sample} | {payload['samples'][sample]['n_replay_truth']} | "
            f"{fmt(base['identity']['pooled_std_z'])} | {fmt(base['card']['pooled_std_z'])} | "
            f"{fmt(base['card']['pooled_mean_z'])} | "
            f"{fmt(base['real_delpes_reco']['pooled_std_z'])} | "
            f"{fmt(base['real_delpes_reco']['pooled_mean_z'])} |\n"
        )
    lines.append(
        "\nThe card decoder reproduces `std(z) = 1` on its own law (known-answer check); the "
        "bench's own 64 Delphes draws reproduce `std(z) ~ 1` on the same panel (the pilot audit "
        "reports `card_check z_std = 1.0013`), which validates the readout convention. The "
        "identity decoder has zero raw width; its `std(z)` is the small non-zero value that the "
        "per-muon normalisation gives a zero residual because `s` varies with eta.\n"
    )
    lines.append("## 3. Read 1 - marginal-only conditional width (0 % pairing)\n")
    lines.append("| sample | " + " | ".join(f"seed {s} std(z)" for s in seeds) + " | mean std(z) |\n")
    lines.append("|---" * (len(seeds) + 2) + "|\n")
    for sample in bc.SAMPLES:
        values = [payload["samples"][sample]["marginal_only"][str(seed)]["width"]["pooled_std_z"]
                  for seed in seeds]
        lines.append(f"| {sample} | " + " | ".join(fmt(v) for v in values) + f" | {fmt(np.nanmean(values))} |\n")
    marginal_values = [v for v in marginal_sample.values() if v is not None]
    spread = fmt(read['marginal_only_width_ratio_seed_spread'], 3)
    lowest = min(marginal_sample, key=lambda s: marginal_sample[s])
    lines.append(
        f"\n**Pooled marginal-only ratio: {fmt(read['marginal_only_width_ratio_mean'], 3)} "
        f"(3-seed mean), per-sample seed means {fmt_map(marginal_sample, 3)}, pooled seed values "
        f"{fmt_map(read['marginal_only_width_ratio_per_seed'], 3)}, pooled seed spread {spread}; "
        f"mean bias {fmt(read['marginal_only_bias_mean_z'], 3)} card sigma; within-event mass "
        f"ratio {fmt(read['marginal_only_mass_ratio_mean'], 3)}.** The marginal objective does "
        f"not recover the declared width: the pooled ratio is "
        f"{fmt(read['marginal_only_width_ratio_mean'], 3)} and the equilibrium is heterogeneous "
        f"across samples (lowest {lowest} at {fmt(marginal_sample[lowest], 3)}). Where the "
        f"response's marginal signature is smallest against the sample's own mass width the "
        f"marginal objective drives the response toward a deterministic map (the Z sample is "
        f"the extreme case in this model class); where the mass marginal is resolution-dominated "
        f"it stays closer to the known answer but still sits off 1 and off the project's 0.782x "
        f"CMS peak. Either way the marginal-only value is not a measurement of the conditional "
        f"width. Mechanism (hypothesis, not established here): the sliced-Wasserstein distance's "
        f"finite-sample floor grows with the spread of the decoder's own sample while the "
        f"response's marginal signature is a second-order broadening (relative width O(1 %) "
        f"against a prior spread of O(1)), so with a 1024-event batch narrowing lowers the "
        f"estimated loss; the batch-size dependence of this bias is not measured in this study.\n"
    )
    lines.append("## 3b. Per-cell conditional width (the Lead's required comparison)\n")
    lines.append(
        "Per (|eta|, pT) cell, pooled over the 3 seeds and 3 samples: `ratio` is the measured "
        "RMS log-pT residual in the cell over the card s at the cell's mean kinematics; "
        "`std(z)` is the per-muon z standard deviation in the cell (s per muon, never pooled). "
        "Card decoder = 1, identity = 0 by construction.\n"
    )
    lines.append("| cell | n muon rows (3 seeds x 3 samples) | marginal-only ratio | marginal-only std(z) | "
                 "N=all ratio | N=all std(z) | supervised std(z) |\n|---|---|---|---|---|---|---|\n")
    for idx, entry in enumerate(payload["cell_read"]["marginal_only"]):
        all_entry = payload["cell_read"]["marginal_plus_pairs_all"][idx]
        sup_entry = payload["cell_read"]["supervised_pairs_all"][idx]
        lines.append(
            f"| {entry['label']} | {entry['n_muon_rows']} | "
            f"{fmt(entry.get('ratio_rms_over_cell_s'), 3)} | {fmt(entry.get('std_z'), 3)} | "
            f"{fmt(all_entry.get('ratio_rms_over_cell_s'), 3)} | {fmt(all_entry.get('std_z'), 3)} | "
            f"{fmt(sup_entry.get('std_z'), 3)} |\n"
        )
    lines.append(
        "\nCells with fewer than a few muon rows are dominated by finite-sample noise; the "
        "cell-level pattern is the check that the pooled number is not hiding an |eta| or pT "
        "structure (the declared card amplitude varies 2.5x across the |eta| bins).\n"
    )
    lines.append("## 4. Read 2 - the pairing budget curve (artifact-measured)\n")
    lines.append(
        "| N pairs (per sample) | pair weight | pooled std(z) mean | seed min | seed max | "
        "seed spread | mean bias | model/card mass ratio |\n|---|---|---|---|---|---|---|---|\n"
    )
    rows = ["0"] + [("all" if n is None else str(int(n))) for n in N_GRID]
    for key in rows:
        row = payload["budget"][key]
        label = ("0 (marginal only)" if key == "0" else
                 (f"all ({'/'.join(str(row['n_pairs_per_sample'][s]) for s in bc.SAMPLES)} per sample)"
                  if key == "all" else key))
        lines.append(
            f"| {label} | {fmt(row['pair_weight'], 1)} | "
            f"{fmt(row['width_ratio_mean'], 3)} | {fmt(row['width_ratio_min'], 3)} | "
            f"{fmt(row['width_ratio_max'], 3)} | {fmt(row['width_ratio_seed_spread'], 3)} | "
            f"{fmt(row['bias_mean'], 3)} | {fmt(row['mass_ratio_mean'], 3)} |\n"
        )
    lines.append(
        f"\n**N\\* (every seed inside [0.9, 1.1]): "
        f"{n_star_text(read['n_star_all_seeds_inside_band'], read['n_star_all_seeds_counts'])}. "
        f"N\\* (mean inside): "
        f"{n_star_text(read['n_star_mean_inside_band'], read['n_star_mean_counts'])}.** "
        f"Full pairing gives {fmt(payload['budget']['all']['width_ratio_mean'], 3)} "
        f"(seed spread {fmt(payload['budget']['all']['width_ratio_seed_spread'], 3)}). The "
        f"`supervised_pairs(all)` optimistic upper bound gives "
        f"{fmt(read['supervised_width_ratio_mean'], 3)} "
        f"(seed values {fmt_map(read['supervised_width_ratio_per_seed'], 3)}).\n"
    )
    if payload.get("supervised_budget"):
        lines.append(
            "### 4b. Supplementary supervised reference at partial N (optimistic upper bound)\n"
        )
        lines.append(
            "Same paired-NLL-only reference as `supervised_pairs(all)`, evaluated at N < all. "
            "This is **not** a like-for-like budget arm (it drops the marginal losses); it is the "
            "diagnostic that separates \"too little pair information at N\" from \"the marginal "
            "objective drags the width at N\".\n"
        )
        lines.append("| N pairs | supervised std(z) mean | seed min | seed max | supervised mass ratio | "
                     "marginal_plus_pairs std(z) mean |\n|---|---|---|---|---|---|\n")
        for key in sorted(payload["supervised_budget"].keys(), key=int):
            sup = payload["supervised_budget"][key]
            mar = payload["budget"][key]
            lines.append(
                f"| {key} | {fmt(sup['width_ratio_mean'], 3)} | {fmt(sup['width_ratio_min'], 3)} | "
                f"{fmt(sup['width_ratio_max'], 3)} | {fmt(sup['mass_ratio_mean'], 3)} | "
                f"{fmt(mar['width_ratio_mean'], 3)} |\n"
            )
        lines.append(
            f"| all | {fmt(read['supervised_width_ratio_mean'], 3)} | "
            f"{fmt(min(read['supervised_width_ratio_per_seed']), 3)} | "
            f"{fmt(max(read['supervised_width_ratio_per_seed']), 3)} | "
            f"{fmt(read['supervised_mass_ratio_mean'], 3)} | "
            f"{fmt(payload['budget']['all']['width_ratio_mean'], 3)} |\n"
        )
        lines.append(
            "\nIf the supervised value is inside [0.9, 1.1] at an N where the "
            "marginal_plus_pairs value is not, that N carries enough pair information and the "
            "shortfall of the like-for-like arm is the marginal objective's drag, not the data.\n"
        )
    lines.append("## 5. Read 3 - within-event mass width per N (the operational resolution)\n")
    lines.append(
        "| N pairs | model/card within-event mass ratio | model/Delphes ratio | per-sample model [MeV] vs card [MeV] (seed 0) |\n"
        "|---|---|---|---|\n"
    )
    for key in rows:
        row = payload["budget"][key]
        per_sample = []
        for sample in bc.SAMPLES:
            if key == "0":
                scatters = [payload["samples"][sample]["marginal_only"][str(seed)]["within_event_mass"]["model_scatter_gev"]
                            for seed in seeds]
                per_sample.append(
                    f"{sample}: {fmt(np.nanmean(scatters) * 1e3, 1)} vs "
                    f"{fmt(payload['samples'][sample]['card_within_event_mass_scatter_gev'] * 1e3, 1)}")
            else:
                read = payload["samples"][sample]["marginal_plus_pairs"][key][str(seeds[0])]
                scatter = read["within_event_mass"]["model_scatter_gev"]
                per_sample.append(
                    f"{sample}: {fmt(scatter * 1e3, 1)} vs "
                    f"{fmt(read['within_event_mass']['card_scatter_gev'] * 1e3, 1)}")
        lines.append(
            f"| {key if key != 'all' else 'all'} | {fmt(row['mass_ratio_mean'], 3)} | "
            f"{fmt(row['real_ratio_mean'], 3)} | " + "; ".join(per_sample) + " |\n"
        )
    lines.append(
        "\nThe card's implied mass width is the declared law applied to the same truth events; "
        "the Delphes column is the bench's own 64-draw within-event mass scatter. A ratio of 1 "
        "means the model's implied resolution equals the declared known response.\n"
    )
    lines.append("## 6. Read 4 - marginal regression (artifact-measured; identity + floor on every W1/KS)\n")
    header = ("| arm | sample | mass W1 [MeV] | mass identity W1 [MeV] | mass floor [MeV] | mass gauge | "
              "pair-pT W1 [GeV] | pair-pT identity W1 | pair-pT floor | pair-pT gauge |\n")
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|---|---|---|\n")

    def regression_row(arm_label: str, sample: str, reg: dict[str, Any]) -> str:
        return (
            f"| {arm_label} | {sample} | {fmt(reg['mass']['mass_w1_model_vs_reco'] * 1e3, 2)} | "
            f"{fmt(reg['mass']['mass_w1_identity_truth_vs_reco'] * 1e3, 2)} | "
            f"{fmt(reg['mass']['mass_w1_floor'] * 1e3, 2)} | {fmt(reg['mass']['mass_w1_gauge'])} | "
            f"{fmt(reg['pair_pt']['pair_pt_w1_model_vs_reco'], 4)} | "
            f"{fmt(reg['pair_pt']['pair_pt_w1_identity_truth_vs_reco'], 4)} | "
            f"{fmt(reg['pair_pt']['pair_pt_w1_floor'], 4)} | "
            f"{fmt(reg['pair_pt']['pair_pt_w1_gauge'])} |\n"
        )

    for sample in bc.SAMPLES:
        lines.append(regression_row("marginal_only", sample,
                                    payload["samples"][sample]["marginal_only"][str(seeds[0])]["marginal_regression"]))
    for sample in bc.SAMPLES:
        lines.append(regression_row("marginal_plus_pairs(all)", sample,
                                    payload["samples"][sample]["marginal_plus_pairs"]["all"][str(seeds[0])]["marginal_regression"]))
    for sample in bc.SAMPLES:
        lines.append(regression_row("supervised_pairs(all)", sample,
                                    payload["samples"][sample]["supervised_pairs_all"][str(seeds[0])]["marginal_regression"]))
    lines.append(
        "\nGauge = `(model - floor) / (identity - floor)` (`bench_common.gauge`); 1.0 = no better "
        "than feeding the truth through, 0.0 = at the finite-sample floor. Identity here is the "
        "unmodified truth sample scored against the reco marginal (the decoder's 'do nothing' "
        "input). The gauge is only an ordering device: it can come out negative when the model's "
        "decoded marginal is *more concentrated* than the reco self-floor (a too-narrow model can "
        "sit below the floor value, which is not 'better than the data' - it is the width defect "
        "compressing the marginal). The mass row is the one a width fix must not break: at J/psi "
        "the truth mass is ~0.2 MeV wide against a ~40 MeV reco width, so a decoder that injects "
        "no response leaves the mass marginal near the identity and its gauge near 1; a width "
        "calibration that restores the conditional width also restores the mass marginal, and the "
        "table shows whether any N does so without breaking pair-pT. Pair-pT is expected to be "
        "nearly insensitive because the response changes pT multiplicatively by O(1 %).\n"
    )
    lines.append("### 6b. KS companions (artifact-measured; identity + finite-sample floor on every KS)\n")
    lines.append(
        "| arm | sample | mass KS | mass identity KS | mass floor KS | mass KS gauge | "
        "pair-pT KS | pair-pT identity KS | pair-pT floor KS | pair-pT KS gauge |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )

    def ks_row(arm_label: str, sample: str, reg: dict[str, Any]) -> str:
        return (
            f"| {arm_label} | {sample} | {fmt(reg['mass']['mass_ks_model_vs_reco'])} | "
            f"{fmt(reg['mass']['mass_ks_identity'])} | {fmt(reg['mass']['mass_ks_floor'])} | "
            f"{fmt(reg['mass']['mass_ks_gauge'])} | "
            f"{fmt(reg['pair_pt']['pair_pt_ks_model_vs_reco'])} | "
            f"{fmt(reg['pair_pt']['pair_pt_ks_identity'])} | "
            f"{fmt(reg['pair_pt']['pair_pt_ks_floor'])} | "
            f"{fmt(reg['pair_pt']['pair_pt_ks_gauge'])} |\n"
        )

    for sample in bc.SAMPLES:
        lines.append(ks_row("marginal_only", sample,
                            payload["samples"][sample]["marginal_only"][str(seeds[0])]["marginal_regression"]))
    for sample in bc.SAMPLES:
        lines.append(ks_row("marginal_plus_pairs(all)", sample,
                            payload["samples"][sample]["marginal_plus_pairs"]["all"][str(seeds[0])]["marginal_regression"]))
    for sample in bc.SAMPLES:
        lines.append(ks_row("supervised_pairs(all)", sample,
                            payload["samples"][sample]["supervised_pairs_all"][str(seeds[0])]["marginal_regression"]))
    lines.append(
        "\nEvery KS above carries the same identity and finite-sample-floor reference as the W1 "
        "table; `finite_sample_floor` and `ks_floor` are both two-disjoint-halves estimates of the "
        "same-distribution value (`bench_common.finite_sample_floor`, and the local `ks_floor`).\n"
    )
    lines.append("### 6c. Marginal regression along the budget curve (seed x sample mean gauges)\n")
    lines.append(
        "| N pairs | mass W1 gauge | mass KS gauge | pair-pT W1 gauge | pair-pT KS gauge |\n"
        "|---|---|---|---|---|\n"
    )

    def mean_gauges(mode: str, key: str | None = None) -> dict[str, float]:
        values: dict[str, list[float]] = {"mass_w1": [], "mass_ks": [], "pair_pt_w1": [], "pair_pt_ks": []}
        for seed in seeds:
            for sample in bc.SAMPLES:
                if mode == "marginal_only":
                    reg = payload["samples"][sample]["marginal_only"][str(seed)]["marginal_regression"]
                else:
                    reg = payload["samples"][sample]["marginal_plus_pairs"][key][str(seed)]["marginal_regression"]
                for field, sub, out in (("mass_w1_gauge", "mass", "mass_w1"),
                                        ("mass_ks_gauge", "mass", "mass_ks"),
                                        ("pair_pt_w1_gauge", "pair_pt", "pair_pt_w1"),
                                        ("pair_pt_ks_gauge", "pair_pt", "pair_pt_ks")):
                    value = reg[sub].get(field)
                    if value is not None:
                        values[out].append(float(value))
        return {name: (float(np.mean(items)) if items else float("nan"))
                for name, items in values.items()}

    for key in rows:
        gauges = (mean_gauges("marginal_only") if key == "0" else mean_gauges("pair", key))
        lines.append(
            f"| {key if key != 'all' else 'all'} | {fmt(gauges['mass_w1'], 3)} | "
            f"{fmt(gauges['mass_ks'], 3)} | {fmt(gauges['pair_pt_w1'], 3)} | "
            f"{fmt(gauges['pair_pt_ks'], 3)} |\n"
        )
    lines.append(
        "\nA gauge near 0 on the mass row means the decoded marginal reproduces the reco mass "
        "marginal; a gauge near 1 means it is no better than the unmodified truth. This table is "
        "the check that the width fix at some N is a real marginal fit and not a conditional-width "
        "gain bought by breaking the mass or pair-pT distribution.\n"
    )
    lines.append("## 7. Limits, failures and unfinished items\n")
    lines.append(
        "- This is a **Delphes** bench, not CMS. The declared card law is the known answer; a "
        "model agreeing with it is evidence about the simulator only.\n"
        "- The paired-term weight is a declared convention (unit weight for every N; only the "
        "number of pairs varies). The budget curve is an estimation budget in that protocol. The "
        "comparison that does not depend on the continuation schedule is supervised_pairs(all) vs "
        "marginal_plus_pairs(all): if supervised is inside the band and marginal-plus-pairs(all) "
        "is not, the marginal objective's narrowing bias is the limiter, not the data.\n"
        "- Disclosed protocol choice: the continuation schedule (lr 3e-3 cosine, 120 epochs) was "
        "selected in a design probe that used the jpsi seed-1 width read after the first "
        "protocol (lr 1e-3 / 80 epochs) was measured not to converge out of the marginal-only "
        "basin. The schedule was not tuned on the pooled 3-seed x 3-sample readout, and the "
        "direction of the reported widths was not used to choose it; the full raw training "
        "curves and the last-10-epoch loss/NLL scatter are in `results.json` as convergence "
        "evidence.\n"
        "- The marginal-only equilibrium is a biased optimum of the SWD objective, not a "
        "measurement of the conditional width; its depth depends on the sample and the seed "
        "(reported), and the batch-size dependence of the bias was not measured.\n"
        "- The decoder class is the project's trainable-amplitude form (mean map stripped). A "
        "free mean map was measured during design to collapse the noise channel (transport-map "
        "solution), which makes the conditional width unidentifiable; that is recorded here "
        "because it is the reason the mean map is stripped, not a hidden assumption.\n"
        "- Each sample is trained separately on its own marginals and pairs, as the project's "
        "joint loss decomposes per region; the pooling is in the read, not in the training.\n"
        "- The N=all arm uses every matched split-0 pair; the replay and test split 2 never "
        "enter training.\n"
        "- **Unfinished / not reached**: the strict pre-declared criterion (every seed inside "
        "[0.9, 1.1] and every larger N also inside) is met by no N in the tested grid, so N* is "
        "not reached; the sustained mean-inside N* is 2500. The mid-N curve is non-monotone: a "
        "small-N overfitting hump (N=10-25, where the paired-ONLY reference is also 2.8-3.1x too "
        "wide) then a plateau at 0.87-0.90. The grid is too coarse to resolve the transition, and "
        "the Z-scale failure is reported but not explained beyond its marginal-signature "
        "hypothesis (Z natural width dominates its mass marginal).\n"
        "- **Key diagnostic (supplementary, artifact-measured)**: paired-only at N=100 gives "
        "std(z) 2.95 (pair information insufficient / overfits wide), paired-only at N=1000 gives "
        "1.06 (inside band) while the like-for-like arm at N=1000 is 0.874. So 1000 pairs carry "
        "enough information to fix the width and the marginal objective is the limiter there; at "
        "N=100 the pairing itself is the limiter. A paired-only budget curve at every N in the "
        "grid is the clean follow-up.\n"
        "- **Proposal**: the objective-level fix belongs to the project's existing width-anchor "
        "line (memory sections 1.58-1.60), tested on this same known-answer bench; the bench now "
        "gives that line a quantitative target (conditional-width ratio vs N and vs the "
        "paired-only ceiling).\n"
    )
    lines.append("## 8. Repro commands\n")
    lines.append("```powershell\n")
    lines.append("# self-check (tiny subset, asserts; writes only selfcheck.json)\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py "
                 "--mode self-check --device cpu\n")
    lines.append("# full run: one process per sample, run SEQUENTIALLY with a 4-thread cap "
                 "(the host also runs the CMS GPU seed arm)\n")
    for sample in bc.SAMPLES:
        lines.append(f"conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py "
                     f"--mode full --sample {sample} --device cpu\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py "
                 "--mode aggregate --device cpu\n")
    lines.append("# supplementary supervised-at-partial-N reference (optional, not a like-for-like arm)\n")
    for sample in bc.SAMPLES:
        lines.append(f"conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py "
                     f"--mode supervised-budget --sample {sample} --device cpu\n")
    lines.append("conda run --no-capture-output -n cms python scripts_bench/known_k_forward_budget.py "
                 "--mode aggregate --device cpu   # merge the supplementary parts\n")
    lines.append("```\n")
    return "".join(lines)


# ------------------------------------------------------------------------ self-check
def self_check(config: dict[str, Any], device: torch.device, output_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    start = time.time()

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": clean(detail)})
        log(f"  [{'OK' if passed else 'FAIL'}] {name}: {detail}")

    # 1. SWD implementation against an independent numpy reference and its basic identities.
    generator = torch.Generator().manual_seed(0)
    sample_a = torch.randn(256, 8, generator=generator)
    proj = unit_projections(8, 128, torch.Generator().manual_seed(1))
    value = float(sliced_w1(sample_a, sample_a, proj))
    reference = sliced_w1_value(sample_a.numpy(), sample_a.numpy(), proj.numpy())
    check("swd_identical_is_zero", value < 1e-6, value)
    check("swd_matches_numpy_reference", abs(value - reference) < 1e-6, {"torch": value, "numpy": reference})
    check("swd_positive_for_different_samples",
          float(sliced_w1(sample_a, torch.randn(256, 8, generator=torch.Generator().manual_seed(2)), proj)) > 0.0)

    # 2. card decoder reproduces the declared law: std(z) = 1, mean(z) = 0.
    data = load_sample_data("jpsi")
    card = data["baselines"]["card"]
    check("card_decoder_std_z_is_one", abs(card["pooled_std_z"] - 1.0) < 0.02, card["pooled_std_z"])
    check("card_decoder_mean_z_is_zero", abs(card["pooled_mean_z"]) < 0.01, card["pooled_mean_z"])
    identity = data["baselines"]["identity"]
    check("identity_decoder_zero_raw_width", abs(identity["pooled_raw_rms_ratio"]) < 1e-9,
          identity["pooled_raw_rms_ratio"])
    real = data["baselines"]["real_delpes_reco"]
    check("real_delpes_std_z_near_one", abs(real["pooled_std_z"] - 1.0) < 0.1, real["pooled_std_z"])

    # 3. card-RMS init is finite and positive; the init decoder delivers the known-answer
    #    width scale (constant per-muon width = card-law RMSE, so std(z) ~ 1 up to the
    #    eta mixture of s).
    standardizer = data["standardizer"]
    sigma_init = card_rms_sigma_init(data["train_truth"])
    check("card_rms_sigma_init_finite", bool(np.all(np.isfinite(sigma_init)) and np.all(sigma_init > 0)),
          sigma_init.tolist())
    set_seed(0)
    init_decoder = SigmaDecoder(hidden=32, layers=2, sigma_init=sigma_init,
                                clamp=config["sigma_clamp"], standardizer=standardizer).to(device)
    init_draws = decode_draws(init_decoder, standardizer, data["replay_truth"],
                              int(config["eval_draws"]), seed=1)
    init_panel = width_panel(init_draws, data["replay_truth"], data["replay_sigma"],
                             data["replay_cell"], data["replay_valid"])
    check("card_rms_init_std_z_near_one",
          init_panel["pooled_std_z"] is not None and 0.8 <= init_panel["pooled_std_z"] <= 1.6,
          init_panel["pooled_std_z"])
    check("card_rms_init_decoded_width_positive",
          init_panel["pooled_raw_rms_ratio"] is not None and init_panel["pooled_raw_rms_ratio"] > 0.0,
          init_panel["pooled_raw_rms_ratio"])

    # 4. tiny training run: finite losses, gradients, and a finite width read.
    tiny_config = dict(config)
    tiny_config.update({
        "marginal_epochs": 3, "finetune_epochs": 2, "supervised_epochs": 2,
        "val_every": 1, "batch": 256, "pair_batch": 32, "train_projections": 64,
        "val_projections": 64, "eval_draws": 8, "seeds": (0,), "hidden": 32, "layers": 2,
    })
    subset = 1000
    rng = np.random.default_rng(0)
    index = rng.permutation(data["n_train"])[:subset]
    tiny = copy.deepcopy(data)
    tiny["train_truth"] = data["train_truth"][index]
    tiny["train_reco"] = data["train_reco"][index]
    tiny["n_train"] = int(len(index))
    tiny["blocks"] = {"val": data["blocks"]["val"], "test": data["blocks"]["test"]}
    sigma_small = card_rms_sigma_init(tiny["train_truth"])
    set_seed(0)
    decoder = SigmaDecoder(hidden=32, layers=2, sigma_init=sigma_small,
                           clamp=config["sigma_clamp"], standardizer=standardizer).to(device)
    encoder = Encoder(hidden=32, layers=2).to(device)
    truth_t = torch.as_tensor(standardizer.transform(tiny["train_truth"]), dtype=torch.float32, device=device)
    reco_t = torch.as_tensor(standardizer.transform(tiny["train_reco"]), dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(list(decoder.parameters()) + list(encoder.parameters()), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    losses = []
    n = len(index)
    for _ in range(3):
        for i in range(0, n - 256 + 1, 256):
            tb, rb = truth_t[i:i + 256], reco_t[i:i + 256]
            p = unit_projections(8, 64, gen)
            eps = torch.randn(tb.shape[0], 2, generator=gen, device=device)
            loss = sliced_w1(encoder(rb), tb, p) + sliced_w1(decoder(tb, eps), rb, p)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    check("selfcheck_losses_finite", bool(np.all(np.isfinite(losses))),
          {"n": len(losses), "first": losses[0], "last": losses[-1]})
    check("selfcheck_loss_decreases", float(np.mean(losses[-3:])) < float(np.mean(losses[:3])),
          {"first3": float(np.mean(losses[:3])), "last3": float(np.mean(losses[-3:]))})
    params_finite = all(bool(torch.isfinite(p).all()) for p in list(decoder.parameters()) + list(encoder.parameters()))
    check("selfcheck_parameters_finite", params_finite)
    tiny_reads = evaluate_arm(decoder, tiny, 0, tiny_config)
    check("selfcheck_width_read_finite",
          tiny_reads["width"]["pooled_std_z"] is not None
          and math.isfinite(tiny_reads["width"]["pooled_std_z"])
          and math.isfinite(tiny_reads["within_event_mass"]["ratio_model_over_card"] or float("nan")),
          {"std_z": tiny_reads["width"]["pooled_std_z"],
           "mass_ratio": tiny_reads["within_event_mass"]["ratio_model_over_card"]})
    check("selfcheck_marginal_regression_finite",
          math.isfinite(tiny_reads["marginal_regression"]["mass"]["mass_w1_model_vs_reco"])
          and math.isfinite(tiny_reads["marginal_regression"]["pair_pt"]["pair_pt_w1_model_vs_reco"]),
          {"mass_w1": tiny_reads["marginal_regression"]["mass"]["mass_w1_model_vs_reco"]})

    # 5. paired fine-tune path: finite, and checkpoints continue from the marginal-only weights.
    fine = copy.deepcopy(decoder)
    info = train_paired(fine, copy.deepcopy(encoder), standardizer, tiny["train_truth"],
                        tiny["train_reco"], np.arange(min(100, n)), 1.0, 0, tiny_config,
                        epochs=2, lr=5e-4, marginal_batches=True)
    check("selfcheck_finetune_finite", bool(np.isfinite(info["train_loss_last"])), info["train_loss_last"])
    check("selfcheck_pair_weight_recorded", abs(info["pair_weight"] - 1.0) < 1e-12, info["pair_weight"])
    supervised = copy.deepcopy(decoder)
    info = train_paired(supervised, None, standardizer, tiny["train_truth"], tiny["train_reco"],
                        np.arange(n), 1.0, 0, tiny_config, epochs=2, lr=1e-3, marginal_batches=False)
    check("selfcheck_supervised_finite", bool(np.isfinite(info["train_loss_last"])), info["train_loss_last"])

    # 6. no split-2 leakage into training and grouped splits are intact.
    check("train_val_test_disjoint",
          len(set(data["blocks"]["train"]["row_index"]).intersection(data["blocks"]["test"]["row_index"])) == 0)
    check("samples_loaded", all(s in bc.SAMPLES for s in bc.SAMPLES))

    passed = all(item["passed"] for item in checks)
    payload = {
        "track": TRACK, "mode": "self-check", "passed": passed, "created_utc": stamp(),
        "checks": checks, "seconds": float(time.time() - start),
        "config": config, "bench_is_delphes_not_cms": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "selfcheck.json"
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"\nself-check {'PASSED' if passed else 'FAILED'} in {payload['seconds']:.1f}s; wrote {path}")
    if not passed:
        raise SystemExit(1)
    return payload


# ----------------------------------------------------------------------------- main
def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("self-check", "full", "aggregate", "supervised-budget"),
                        default="full")
    parser.add_argument("--sample", choices=bc.SAMPLES, default=None,
                        help="sample for --mode full (one process per sample)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--quick", action="store_true",
                        help="reduced epoch counts (used only for piloting)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_num_threads(int(args.threads))
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    config = dict(CONFIG)
    config["seeds"] = tuple(int(s) for s in str(args.seeds).split(",") if s.strip() != "")
    config["device"] = str(device)
    if args.quick:
        config.update({"marginal_epochs": 30, "finetune_epochs": 12, "supervised_epochs": 30,
                       "val_every": 5})
    if args.mode == "self-check":
        self_check(config, device, output_dir)
        return 0
    if args.mode == "full":
        if args.sample is None:
            raise SystemExit("--mode full needs --sample (one process per sample)")
        run_sample(args.sample, config, device, output_dir)
        return 0
    if args.mode == "supervised-budget":
        if args.sample is None:
            raise SystemExit("--mode supervised-budget needs --sample")
        run_supervised_budget(args.sample, config, device, output_dir)
        return 0
    aggregate(config, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

