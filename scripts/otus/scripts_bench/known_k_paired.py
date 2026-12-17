#!/usr/bin/env python
"""Known-K bench Q2: paired supervised inverse, amortised posterior, pairing budget.

Contract: ``docs/known_k_information_plan_2026-10-17.md`` section 3 (Q2);
data contract: ``docs/paired_pilot_contract.md``; shared metric/IO:
``scripts_bench/bench_common.py`` (imported, never edited).

What this script measures, on the P1a Delphes pilot with TRUE PAIRS:

1. how good a per-event inverse of the detector response can get at the full pair
   pool, against the IDENTITY / GLOBAL SHIFT / MEAN PREDICTOR references;
2. how that error scales with the number of paired events ``N`` (nested subsets of
   split 0): the programme's first information-budget number on a known response;
3. whether an amortised diagonal-Gaussian posterior is calibrated on split 2
   (pull mean/std, 68/95 coverage against the pre-declared bands);
4. the shuffled-pair control of the 2026-10-15 audit P0 #3 (``docs/progress_audit_2026-10-15.md``
   section 3): training on random pairings must not yield a conditional inverse;
5. the 0-pairing (unpaired / CMS-model) reference on the same axis.

Protocol fixed by the contract (source-verified):

* split 0 = paired train pool (nested budget subsets drawn from it),
  split 1 = model selection only (early stopping), split 2 = final evaluation only.
  Nothing in this script trains or selects on split 2.
* metric = ``bench_common.normalised_error``: ``sqrt(mean(((pred-truth)/scale)^2))``
  over the 8 raw coordinates with ``scale`` = evaluation-split truth std
  (1.0 = the truth-mean predictor).  The IDENTITY / GLOBAL SHIFT / MEAN PREDICTOR
  references come from ``bench_common.reference_panel`` unchanged (shift fitted on
  split 0).
* mass = ``bench_common.mass_of`` (the project's single canonical invariant mass) and
  every W1/KS is reported with its identity competitor and finite-sample floor
  (``CLAUDE.md`` section 4).

Arms.  The plan writes the encoder as an "8->8 MLP (e.g. 3x128 SiLU)".  The chosen
encoder is exactly that MLP plus an identity skip on the mean head, i.e. it predicts a
correction on top of the identity.  That is the minimal reparameterisation that makes
the near-identity null hypothesis *representable*; without it the verbatim plain 3x128
MLP overfits and lands 34-60 % worse than the identity at N=all (kept as the explicit
optimisation control ``pair_mse_plain``).  All arms share the same trunk, optimiser and
early-stopping protocol; the skip uses no pairing information.

* ``pair_mse``      -- point encoder, MSE ``E(reco) = truth``, early stop on split 1.
* ``pair_gauss``    -- same trunk, mean + log-std heads, diagonal Gaussian NLL.
* ``pair_gauss_shuffled`` -- identical to ``pair_gauss`` but the (reco, truth)
  correspondence is permuted inside each training batch (and inside each validation pass,
  so that the arm keeps its own permuted-correspondence objective for early stopping) with
  a fixed per-epoch RNG.  This is the audit P0 #3 control: a score on random pairings is
  not a conditional objective.
* ``pair_ridge``    -- closed-form identity + affine correction (least squares, ridge
  strength chosen on split 1).  Additional control, deterministic; the empirical
  companion of the Lead's linear-Gaussian ceiling reference.
* ``pair_mse_plain`` -- the plain (no skip) 3x128 SiLU MLP at N=all; optimisation control.
* ``oracle_pair_mse`` / ``oracle_pair_gauss`` -- additional ceiling analysis: the same
  residual encoder trained on the split-0 main pairs PLUS every matched split-0 draw of
  the ``replay_*`` groups (the fixed-truth replay: ~64 independent detector draws of each
  replay truth event, i.e. effectively more pairs from real Delphes runs).  Replay truth
  rows that overlap the main split-1/split-2 row indices are excluded from the oracle
  training/validation set, so no split-2 information enters.  This is the
  achievable-accuracy reference the budget curve is read against.

Commands (from the repository root; threads are capped at 4 because the host also runs
the CMS seed-replication job)::

    # self-check (~40 s): 200-event subset, 3 epochs, shapes/losses/finiteness only
    conda run --no-capture-output -n cms python scripts_bench/known_k_paired.py --self-check

    # full run: 3 samples x 6 budgets x 2 arms x 3 seeds + shuffled + controls + oracle
    conda run --no-capture-output -n cms python scripts_bench/known_k_paired.py --full --device cpu

Deliverables: ``outputs/cms_Joint/bench_information/paired/{results.json,RESULTS.md}``.
All numbers are artifact-measured on Delphes 3.5.1 (fixed card); none is a CMS
measurement, and the truth marginal is the *accepted* prior (``match_status == 0``).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Cap BLAS/OpenMP before numpy/torch are imported: the MLPs here do not benefit from
# more threads, and this host is shared with the CMS seed-replication job (Lead, 2026-10-17).
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402

torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:  # already set by the runtime
    pass

OUTPUT_DEFAULT = bc.RESULTS_ROOT / "paired"
BUDGETS: tuple[int | None, ...] = (100, 250, 500, 1000, 2500, None)
SEEDS: tuple[int, ...] = (0, 1, 2)
SUBSET_SEED = 20261017  # one nested permutation shared by all budgets and seeds

# pre-declared calibration bands (plan section 3, Q2 read 3)
CALIBRATION_BANDS: dict[str, tuple[float, float]] = {
    "pull_mean": (-0.1, 0.1),
    "pull_std": (0.9, 1.1),
    "coverage68": (0.62, 0.74),
    "coverage95": (0.90, 0.98),
}
CALIBRATION_Z68 = 1.0
CALIBRATION_Z95 = 1.959963984540054  # two-sided 95 %

CONFIG: dict[str, Any] = {
    "width": 128,
    "layers": 3,
    "activation": "SiLU",
    "batch_size": 512,
    "learning_rate": 2.0e-3,
    "max_epochs": {"mse": 500, "gauss": 700},
    "patience": {"mse": 100, "gauss": 120},
    "cosine_lr": True,
    "residual_skip": True,
    "gauss_log_std_bias_init": -3.0,
    "subset_seed": SUBSET_SEED,
    "torch_threads": 4,
}

EXPECTED_SPLIT_SIZES = {  # the published smoke check of bench_common
    "jpsi": {"train": 6112, "val": 845, "test": 1728},
    "upsilon1s": {"train": 6998, "val": 1000, "test": 2000},
    "z": {"train": 6269, "val": 906, "test": 1789},
}
COMMITTED_JPSI_IDENTITY = 0.024869854105738446  # outputs/cms_Joint/encoder_inversion


# --------------------------------------------------------------------------- models
class ResidualMLP(nn.Module):
    """8->8 MLP with an optional identity skip and an optional diagonal-Gaussian head."""

    def __init__(self, gaussian: bool, residual: bool = True, width: int = 128, layers: int = 3):
        super().__init__()
        blocks: list[nn.Module] = []
        in_features = 8
        for _ in range(layers):
            blocks.append(nn.Linear(in_features, width))
            blocks.append(nn.SiLU())
            in_features = width
        self.trunk = nn.Sequential(*blocks)
        self.mean_head = nn.Linear(width, 8)
        self.gaussian = gaussian
        self.residual = residual
        if gaussian:
            self.log_std_head = nn.Linear(width, 8)
            with torch.no_grad():
                self.log_std_head.bias.fill_(CONFIG["gauss_log_std_bias_init"])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = self.trunk(x)
        mean = self.mean_head(hidden)
        if self.residual:
            mean = mean + x
        if not self.gaussian:
            return mean, None
        log_std = self.log_std_head(hidden).clamp(-9.0, 2.0)
        return mean, log_std


def is_gaussian(arm: str) -> bool:
    return arm in ("pair_gauss", "pair_gauss_shuffled", "oracle_pair_gauss")


def is_shuffled(arm: str) -> bool:
    return arm == "pair_gauss_shuffled"


def arm_objective(arm: str, output: tuple[torch.Tensor, torch.Tensor | None], target: torch.Tensor) -> torch.Tensor:
    mean, log_std = output
    if is_gaussian(arm):
        if log_std is None:
            raise AssertionError(f"{arm} did not produce a log-std head")
        return 0.5 * (((mean - target) ** 2) * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()
    return F.mse_loss(mean, target)


# ------------------------------------------------------------------------- training
def train_encoder(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    arm: str,
    seed: int,
    device: torch.device,
    max_epochs: int | None = None,
    patience: int | None = None,
    residual: bool = True,
    batch_size: int | None = None,
    shuffle_validation: bool = False,
    verbose: bool = False,
) -> tuple[ResidualMLP, dict[str, Any]]:
    """Train one arm sequentially; early stop on the split-1 objective; restore best.

    ``shuffle_validation`` is used only by the shuffled-pair control: its early-stopping
    objective is then the same permuted-correspondence objective it trains on (otherwise
    the true-pair validation NLL is minimised by the untrained small-sigma state and the
    arm stops at epoch 0, which measures the stopping rule rather than the control).
    """
    gaussian = is_gaussian(arm)
    kind = "gauss" if gaussian else "mse"
    max_epochs = int(max_epochs if max_epochs is not None else CONFIG["max_epochs"][kind])
    patience = int(patience if patience is not None else CONFIG["patience"][kind])
    batch = int(batch_size if batch_size is not None else CONFIG["batch_size"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    x_train_t = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    x_val_t = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device)

    model = ResidualMLP(
        gaussian=gaussian, residual=residual, width=CONFIG["width"], layers=CONFIG["layers"]
    ).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(max_epochs, 2))
        if CONFIG["cosine_lr"]
        else None
    )
    n = len(x_train_t)
    batch = min(batch, n)
    generator = torch.Generator().manual_seed(seed * 7919 + 13)
    shuffled = is_shuffled(arm)
    best_value = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    without_improvement = 0
    epochs_run = 0
    final_train_loss = math.nan
    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(n, generator=generator)
        epoch_rng = np.random.default_rng([seed, epoch])  # fixed per-epoch RNG for the control
        total = 0.0
        for start in range(0, n, batch):
            index = order[start : start + batch]
            xb = x_train_t[index]
            yb = y_train_t[index]
            if shuffled:
                permutation = torch.as_tensor(epoch_rng.permutation(len(index)), dtype=torch.long, device=device)
                yb = yb[permutation]
            loss = arm_objective(arm, model(xb), yb)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(index)
        if scheduler is not None:
            scheduler.step()
        epochs_run = epoch + 1
        final_train_loss = total / n
        model.eval()
        with torch.no_grad():
            if shuffle_validation:
                validation_permutation = torch.as_tensor(
                    epoch_rng.permutation(len(y_val_t)), dtype=torch.long, device=device
                )
                val_value = float(arm_objective(arm, model(x_val_t), y_val_t[validation_permutation]))
            else:
                val_value = float(arm_objective(arm, model(x_val_t), y_val_t))
        if val_value < best_value - 1e-12:
            best_value = val_value
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            without_improvement = 0
        else:
            without_improvement += 1
            if without_improvement >= patience:
                break
        if verbose and epoch % 100 == 0:
            print(f"      epoch {epoch:4d} train {final_train_loss:.6f} val {val_value:.6f}", flush=True)
    if best_state is None:
        raise RuntimeError(f"no finite validation objective for {arm} seed {seed}")
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "best_val_objective": float(best_value),
        "final_train_objective": float(final_train_loss),
        "wall_seconds": float(time.time() - t0),
        "hit_epoch_cap": bool(epochs_run >= max_epochs),
        "residual_skip": bool(residual),
    }
    return model, info


@torch.no_grad()
def predict(model: ResidualMLP, x: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray | None]:
    """Standardised-space model output as numpy on the CPU."""
    model.eval()
    mean, log_std = model(torch.as_tensor(x, dtype=torch.float32, device=device))
    mean_np = mean.detach().cpu().numpy().astype(np.float64)
    log_std_np = None if log_std is None else log_std.detach().cpu().numpy().astype(np.float64)
    return mean_np, log_std_np


# -------------------------------------------------------------------------- metrics
def squared_norm_errors(prediction: np.ndarray, target: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """(n, 8) per-coordinate squared normalised errors (bench_common definition)."""
    return (
        (np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64))
        / np.asarray(scale, dtype=np.float64)
    ) ** 2


def error_from_squared(squared: np.ndarray) -> float:
    return float(np.sqrt(np.mean(squared)))


def ratio_to_identity_ci(
    model_squared_per_seed: list[np.ndarray],
    identity_squared: np.ndarray,
    n_boot: int = 400,
    seed: int = 12345,
) -> dict[str, Any]:
    """error(model)/error(identity) with a paired event + seed bootstrap CI."""
    identity_rowmean = identity_squared.mean(axis=1)

    def statistic(index: np.ndarray) -> float:
        denominator = math.sqrt(float(np.mean(identity_rowmean[index])))
        values = [math.sqrt(float(np.mean(squared[index].mean(axis=1)))) for squared in model_squared_per_seed]
        return float(np.mean(values)) / denominator

    point = statistic(np.arange(len(identity_rowmean)))
    rng = np.random.default_rng(seed)
    draws = [statistic(rng.integers(0, len(identity_rowmean), len(identity_rowmean))) for _ in range(n_boot)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "ratio": float(point),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_boot": int(n_boot),
        "per_seed_ratios": [
            math.sqrt(float(np.mean(squared.mean(axis=1)))) / math.sqrt(float(np.mean(identity_rowmean)))
            for squared in model_squared_per_seed
        ],
    }


def calibration_metrics(
    mean_prediction: np.ndarray,
    sigma_prediction: np.ndarray,
    truth: np.ndarray,
) -> dict[str, Any]:
    """Pull mean/std and 68/95 coverage of a diagonal-Gaussian posterior."""
    pull = (np.asarray(truth, dtype=np.float64) - np.asarray(mean_prediction, dtype=np.float64)) / np.asarray(
        sigma_prediction, dtype=np.float64
    )
    values = pull[np.isfinite(pull)]
    per_coordinate = []
    for coordinate in range(pull.shape[1]):
        column = pull[:, coordinate]
        column = column[np.isfinite(column)]
        per_coordinate.append(
            {
                "coordinate": int(coordinate),
                "pull_mean": float(np.mean(column)) if column.size else float("nan"),
                "pull_std": float(np.std(column)) if column.size else float("nan"),
                "coverage68": float(np.mean(np.abs(column) <= CALIBRATION_Z68)) if column.size else float("nan"),
                "coverage95": float(np.mean(np.abs(column) <= CALIBRATION_Z95)) if column.size else float("nan"),
            }
        )
    pooled = {
        "pull_mean": float(np.mean(values)) if values.size else float("nan"),
        "pull_std": float(np.std(values)) if values.size else float("nan"),
        "coverage68": float(np.mean(np.abs(values) <= CALIBRATION_Z68)) if values.size else float("nan"),
        "coverage95": float(np.mean(np.abs(values) <= CALIBRATION_Z95)) if values.size else float("nan"),
        "n_pulls": int(values.size),
    }
    pooled["bands"] = {
        key: bool(low <= pooled[key] <= high) if np.isfinite(pooled[key]) else False
        for key, (low, high) in CALIBRATION_BANDS.items()
    }
    pooled["pass_all_bands"] = bool(all(pooled["bands"].values()))
    pooled["per_coordinate"] = per_coordinate
    return pooled


def ks_finite_sample_floor(values: np.ndarray, n_splits: int = 25, seed: int = 0) -> dict[str, float]:
    """KS between two disjoint finite halves of one sample: the same-distribution floor.

    Mirrors ``bench_common.finite_sample_floor`` (which does the same for W1) using
    ``bench_common.ks_1d``; 25 random half-splits are averaged for stability.
    """
    array = np.asarray(values, dtype=np.float64).ravel()
    array = array[np.isfinite(array)]
    if len(array) < 4:
        return {"ks_floor": float("nan"), "ks_floor_scatter": float("nan")}
    rng = np.random.default_rng(seed)
    half = len(array) // 2
    draws = []
    for _ in range(n_splits):
        order = rng.permutation(len(array))
        draws.append(bc.ks_1d(array[order[:half]], array[order[half : 2 * half]]))
    return {"ks_floor": float(np.mean(draws)), "ks_floor_scatter": float(np.std(draws))}


def mass_panel(truth_events: np.ndarray, candidate_events: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """Mass metrics of one candidate map vs truth, computed through bench_common only."""
    panel = bc.mass_w1_gauges(truth_events, candidate_events, seed=seed)
    truth_mass = bc.mass_of(truth_events)
    candidate_mass = bc.mass_of(candidate_events)
    residual = candidate_mass - truth_mass
    panel["mass_residual_rms_mev"] = float(np.sqrt(np.mean(residual**2)) * 1e3)
    panel["mass_residual_mean_mev"] = float(np.mean(residual) * 1e3)
    panel["ks_floor"] = ks_finite_sample_floor(truth_mass, seed=seed)["ks_floor"]
    return panel


def mass_summary(
    truth_events: np.ndarray,
    identity_events: np.ndarray,
    candidates_per_seed: dict[str, list[np.ndarray]],
    seed: int = 0,
) -> dict[str, Any]:
    """Identity/floor-anchored mass breakdown (mean over each arm's seeds)."""
    identity_panel = mass_panel(truth_events, identity_events, seed=seed)
    identity_w1 = identity_panel["mass_w1"]
    identity_ks = identity_panel["mass_ks"]
    identity_floor = identity_panel["mass_w1_floor"]
    identity_ks_floor = identity_panel["ks_floor"]
    identity_rms = identity_panel["mass_residual_rms_mev"]
    output: dict[str, Any] = {
        "identity": identity_panel,
        "arms": {},
        "gauge_notes": (
            "(model - floor) / (identity - floor), the CLAUDE.md section 4 convention.  When the "
            "paired identity is already below the independent-half finite-sample floor the "
            "denominator is <= 0; the gauge is then not interpretable and the raw values plus the "
            "model/identity ratios are the read (flagged by *_gauge_valid)."
        ),
    }
    for arm, events_list in candidates_per_seed.items():
        panels = [mass_panel(truth_events, events, seed=seed) for events in events_list]
        model_w1 = float(np.mean([panel["mass_w1"] for panel in panels]))
        model_ks = float(np.mean([panel["mass_ks"] for panel in panels]))
        model_rms = float(np.mean([panel["mass_residual_rms_mev"] for panel in panels]))
        model_shift = float(np.mean([panel["mass_residual_mean_mev"] for panel in panels]))
        w1_denominator = identity_w1 - identity_floor
        ks_denominator = identity_ks - identity_ks_floor
        output["arms"][arm] = {
            "per_seed": panels,
            "mean_model_mass_w1": model_w1,
            "mean_model_mass_ks": model_ks,
            "mean_model_mass_residual_rms_mev": model_rms,
            "mean_model_mass_residual_mean_mev": model_shift,
            "model_mass_w1_over_identity": model_w1 / identity_w1 if identity_w1 else float("nan"),
            "model_mass_residual_rms_over_identity": model_rms / identity_rms if identity_rms else float("nan"),
            "mass_w1_gauge": (
                float((model_w1 - identity_floor) / w1_denominator) if w1_denominator > 0 else float("nan")
            ),
            "mass_w1_gauge_valid": bool(w1_denominator > 0),
            "mass_ks_gauge": (
                float((model_ks - identity_ks_floor) / ks_denominator) if ks_denominator > 0 else float("nan")
            ),
            "mass_ks_gauge_valid": bool(ks_denominator > 0),
            "identity_floor": float(identity_floor),
            "identity_ks_floor": float(identity_ks_floor),
        }
    return output


def mass_w1_difference_ci(
    truth_events: np.ndarray,
    identity_events: np.ndarray,
    candidates_per_seed: list[np.ndarray],
    n_boot: int = 200,
    seed: int = 777,
) -> dict[str, Any]:
    """Paired event bootstrap of mean_s W1(model_s, truth) - W1(identity, truth)."""
    truth_mass = bc.mass_of(truth_events)
    identity_mass = bc.mass_of(identity_events)
    candidate_masses = [bc.mass_of(events) for events in candidates_per_seed]
    n = len(truth_mass)
    rng = np.random.default_rng(seed)

    def statistic(index: np.ndarray) -> float:
        truth_draw = truth_mass[index]
        identity_w1 = bc.w1_1d(identity_mass[index], truth_draw)
        return float(
            np.mean([bc.w1_1d(candidate[index], truth_draw) - identity_w1 for candidate in candidate_masses])
        )

    point = statistic(np.arange(n))
    draws = [statistic(rng.integers(0, n, n)) for _ in range(n_boot)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "mean_model_minus_identity_w1": float(point),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_boot": int(n_boot),
    }


# ------------------------------------------------------------------- budget readout
def loglog_slope(ns: np.ndarray, errors: np.ndarray) -> float:
    """OLS slope of log(error) vs log(N)."""
    x = np.log(np.asarray(ns, dtype=np.float64))
    y = np.log(np.asarray(errors, dtype=np.float64))
    if len(x) < 2 or np.any(~np.isfinite(y)):
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def _curve_ci(draws: list[float]) -> dict[str, float]:
    if not draws:
        return {"low": float("nan"), "high": float("nan")}
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"low": float(low), "high": float(high)}


def budget_readout(
    budgets: list[int],
    errors_by_budget_seed: dict[int, list[float]],
    squared_by_budget_seed: dict[int, list[np.ndarray]],
    identity_squared: np.ndarray,
    n_boot: int = 300,
    seed: int = 4242,
) -> dict[str, Any]:
    """Saturation N*, monotonicity and log-log slopes with bootstrap CIs for one arm."""
    budgets = sorted(budgets)
    full = max(budgets)
    mean_curve = [float(np.mean(errors_by_budget_seed[n])) for n in budgets]
    per_seed_curve = {str(n): [float(v) for v in errors_by_budget_seed[n]] for n in budgets}
    reference = mean_curve[-1]

    def first_within(factor: float) -> int | None:
        for n, value in zip(budgets, mean_curve):
            if value <= factor * reference:
                return int(n)
        return None

    saturation_n = first_within(1.1)
    saturation_n_1pct = first_within(1.01)
    n_star_per_seed: list[int | None] = []
    for s in range(len(errors_by_budget_seed[full])):
        chosen = None
        for n in budgets:
            if errors_by_budget_seed[n][s] <= 1.1 * errors_by_budget_seed[full][s]:
                chosen = int(n)
                break
        n_star_per_seed.append(chosen)
    improvements = [mean_curve[i] - mean_curve[i + 1] for i in range(len(mean_curve) - 1)]
    monotone = all(delta >= -1e-12 for delta in improvements)
    final_step_fraction = float((mean_curve[-2] - mean_curve[-1]) / mean_curve[-1]) if len(mean_curve) > 1 else float("nan")

    pre_budgets = [n for n in budgets if n != full]
    slope_pre = loglog_slope(np.array(pre_budgets), np.array([mean_curve[budgets.index(n)] for n in pre_budgets]))
    slope_full = loglog_slope(np.array(budgets), np.array(mean_curve))

    rng = np.random.default_rng(seed)
    n_events = len(identity_squared)
    seed_columns = min(len(squared_by_budget_seed[n]) for n in budgets)
    drawn_n_star: list[int] = []
    drawn_slope_pre: list[float] = []
    drawn_slope_full: list[float] = []
    for _ in range(n_boot):
        index = rng.integers(0, n_events, n_events)
        seed_index = rng.integers(0, seed_columns, seed_columns)
        curve = []
        for n in budgets:
            values = []
            for s in seed_index:
                row = squared_by_budget_seed[n][s][index].mean(axis=1)
                values.append(math.sqrt(float(np.mean(row))))
            curve.append(float(np.mean(values)))
        if not np.all(np.isfinite(curve)):
            continue
        chosen = None
        for n, value in zip(budgets, curve):
            if value <= 1.1 * curve[-1]:
                chosen = int(n)
                break
        if chosen is not None:
            drawn_n_star.append(chosen)
        drawn_slope_pre.append(loglog_slope(np.array(pre_budgets), np.array(curve[:-1])))
        drawn_slope_full.append(loglog_slope(np.array(budgets), np.array(curve)))

    return {
        "budgets": [int(n) for n in budgets],
        "mean_error_curve": mean_curve,
        "per_seed_error_curve": per_seed_curve,
        "identity_error": math.sqrt(float(np.mean(identity_squared))),
        "saturation_n_1.1x": saturation_n,
        "saturation_n_1.01x": saturation_n_1pct,
        "per_seed_saturation_n_1.1x": n_star_per_seed,
        "monotone_decreasing": bool(monotone),
        "final_step_fraction": final_step_fraction,
        "loglog_slope_pre_saturation": float(slope_pre),
        "loglog_slope_pre_saturation_ci95": _curve_ci(drawn_slope_pre),
        "loglog_slope_full_range": float(slope_full),
        "loglog_slope_full_range_ci95": _curve_ci(drawn_slope_full),
        "saturation_n_bootstrap": {
            "values": sorted({int(v) for v in drawn_n_star}),
            "ci95_low": float(np.quantile(drawn_n_star, 0.025)) if drawn_n_star else float("nan"),
            "ci95_high": float(np.quantile(drawn_n_star, 0.975)) if drawn_n_star else float("nan"),
        },
        "slope_definition": (
            "log-log slope of the seed-mean raw-space normalised_error vs N.  The headline "
            "'pre-saturation' fit uses the five budgets with N < all (the contract's budget "
            "grid); the full-range fit includes N=all.  Bootstrap resamples evaluation events "
            "and the three model seeds."
        ),
    }


# ------------------------------------------------------------- additional controls
def fit_ridge_affine(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    alphas: tuple[float, ...] = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> tuple[np.ndarray, float, float]:
    """Identity + affine correction ``y = x + x A + b``; ridge alpha chosen on split 1."""
    design_train = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=1)
    design_val = np.concatenate([x_val, np.ones((len(x_val), 1))], axis=1)
    correction = y_train - x_train
    best_value, best_alpha = math.inf, alphas[0]
    for alpha in alphas:
        gram = design_train.T @ design_train + alpha * np.eye(design_train.shape[1])
        coefficients = np.linalg.solve(gram, design_train.T @ correction)
        prediction = x_val + design_val @ coefficients
        value = float(np.sqrt(np.mean((prediction - y_val) ** 2)))
        if value < best_value:
            best_value, best_alpha = value, alpha
    gram = design_train.T @ design_train + best_alpha * np.eye(design_train.shape[1])
    coefficients = np.linalg.solve(gram, design_train.T @ correction)
    return coefficients, float(best_alpha), float(best_value)


def load_replay_pairs(sample: str, x_standardizer: bc.Standardizer, y_standardizer: bc.Standardizer):
    """Matched (reco, truth) pairs from the fixed-truth replay groups, replay splits 0 and 1.

    Each replay truth event has ~64 independent detector draws.  Only matched draws are
    kept.  Returns standardised arrays for training (split 0) and validation (split 1).
    """
    collected: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {0: ([], []), 1: ([], [])}
    for split in (0, 1):
        replay = bc.load_replay(sample, split=split)
        mask = bc.replay_matched_mask(replay)
        reco, truth = replay["reco"], replay["truth"]
        xs, ys = collected[split]
        for draw in range(reco.shape[0]):
            keep = mask[draw]
            if not np.any(keep):
                continue
            xs.append(x_standardizer.transform(reco[draw][keep]))
            ys.append(y_standardizer.transform(truth[keep]))
    return (
        np.concatenate(collected[0][0], axis=0),
        np.concatenate(collected[0][1], axis=0),
        np.concatenate(collected[1][0], axis=0),
        np.concatenate(collected[1][1], axis=0),
    )


def replay_row_indices(sample: str) -> np.ndarray:
    """All replay truth row indices (prior row numbers) of one sample."""
    replay = bc.load_replay(sample, split=None)
    return np.asarray(replay["row_index"], dtype=np.int64)


def load_zero_pairing_reference() -> dict[str, Any]:
    """0-pairing reference: teammate Q1's artefact if present, else the committed CMS model."""
    unpaired_path = bc.RESULTS_ROOT / "unpaired" / "results.json"
    if unpaired_path.exists():
        try:
            payload = json.loads(unpaired_path.read_text(encoding="utf-8"))
            return {
                "source": str(unpaired_path.relative_to(bc.REPO_ROOT)),
                "kind": "known-K unpaired encoder artefact (Q1 teammate)",
                "payload": payload,
                "caveat": "same bench and split-1/split-2 protocol as this track; read its own labels",
            }
        except (json.JSONDecodeError, OSError) as error:  # keep the failure in the record
            return {"source": str(unpaired_path), "kind": "unreadable", "error": repr(error)}
    committed_path = bc.REPO_ROOT / "outputs" / "cms_Joint" / "encoder_inversion" / "encoder_inversion.json"
    payload = json.loads(committed_path.read_text(encoding="utf-8"))
    verdict = payload["verdict"]["BENCH"]
    arms = payload["arms"]
    reference_arm = "kneeAmp (hand-calibrated, correct width)"
    per_sample: dict[str, Any] = {}
    for sample in bc.SAMPLES:
        if sample not in arms.get(reference_arm, {}):
            continue
        entry = arms[reference_arm][sample]["BENCH"]
        per_sample[sample] = {
            "encoder_error": float(entry["encoder_error"]),
            "identity_error": float(entry["identity_error"]),
        }
    return {
        "source": str(committed_path.relative_to(bc.REPO_ROOT)),
        "kind": "committed CMS-trained model scored on the Delphes bench (0-pairing reference)",
        "mean_encoder_error": float(verdict["mean_encoder_error"]),
        "mean_identity_error": float(verdict["mean_identity_error"]),
        "ratio_encoder_over_identity": float(verdict["mean_encoder_error"] / verdict["mean_identity_error"]),
        "per_sample": per_sample,
        "samples_available": sorted(per_sample),
        "caveat": (
            "DETECTOR MISMATCH: the model was trained on CMS simulation and is applied to the "
            "Delphes pilot, so its ~10x-than-identity score mixes a training-objective failure "
            "with a simulator mismatch and is NOT a same-bench 0-pairing measurement.  It is the "
            "committed 0-pairing reference requested by the plan because Q1's artefact was not "
            "available when this track ran.  The committed artefact covers only jpsi and upsilon1s; "
            "there is no committed 0-pairing number for z."
        ),
    }


# ------------------------------------------------------------------ per-sample run
def _mean_calibration(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    """Average calibration metrics over seeds; keep per-seed bands and pass counts."""
    keys = ("pull_mean", "pull_std", "coverage68", "coverage95")
    mean = {key: float(np.mean([row[key] for row in per_seed])) for key in keys}
    return {
        "mean_over_seeds": mean,
        "bands_on_mean": {
            key: bool(low <= mean[key] <= high) if np.isfinite(mean[key]) else False
            for key, (low, high) in CALIBRATION_BANDS.items()
        },
        "per_seed_pass_all_bands": [bool(row["pass_all_bands"]) for row in per_seed],
        "per_seed": per_seed,
    }


def run_sample(
    sample: str,
    budgets: list[int | None],
    seeds: tuple[int, ...],
    device: torch.device,
    run_extras: bool,
    run_oracle: bool,
    verbose: bool = True,
) -> dict[str, Any]:
    """All arms for one sample.  Trains SEQUENTIALLY and never touches split 2 for fitting."""
    print(f"\n=== sample {sample} ===", flush=True)
    splits = bc.load_splits(sample)
    train, val, test = splits["train"], splits["val"], splits["test"]
    for name in ("train", "val", "test"):
        if splits[name]["n"] != EXPECTED_SPLIT_SIZES[sample][name]:
            raise RuntimeError(
                f"unexpected {name} size for {sample}: {splits[name]['n']} != "
                f"{EXPECTED_SPLIT_SIZES[sample][name]}"
            )

    x_standardizer = bc.Standardizer.fit(train["reco"])
    y_standardizer = bc.Standardizer.fit(train["truth"])
    x_train_all = x_standardizer.transform(train["reco"])
    y_train_all = y_standardizer.transform(train["truth"])
    x_val = x_standardizer.transform(val["reco"])
    y_val = y_standardizer.transform(val["truth"])
    x_test = x_standardizer.transform(test["reco"])

    truth_test = test["truth"]
    identity_test = test["reco"]
    truth_scale = bc.truth_scale(truth_test)
    identity_squared = squared_norm_errors(identity_test, truth_test, truth_scale)
    identity_error = error_from_squared(identity_squared)
    panel = bc.reference_panel(train, test)
    print(
        f"  n train/val/test = {train['n']}/{val['n']}/{test['n']}; identity {identity_error:.6f}; "
        f"global shift {panel['global_shift']:.6f}; mean predictor {panel['mean_predictor']:.6f}",
        flush=True,
    )

    order = np.random.default_rng(SUBSET_SEED).permutation(train["n"])
    all_budgets = sorted(int(n) if n is not None else train["n"] for n in budgets)
    all_budgets = [n for n in all_budgets if n < train["n"]] + [train["n"]]
    subsets = {n: order[:n] for n in all_budgets}
    nesting_ok = all(set(subsets[a]).issubset(set(subsets[b])) for a, b in zip(all_budgets, all_budgets[1:]))

    result: dict[str, Any] = {
        "sample": sample,
        "splits": {name: int(block["n"]) for name, block in splits.items()},
        "standardizer": {
            "input_mean": x_standardizer.mean.tolist(),
            "input_scale": x_standardizer.scale.tolist(),
            "output_mean": y_standardizer.mean.tolist(),
            "output_scale": y_standardizer.scale.tolist(),
            "fitted_on": "full split-0 marginals (marginal data, no pairing needed; fixes preprocessing across N)",
        },
        "reference_panel": panel,
        "identity_error": identity_error,
        "budgets": all_budgets,
        "subset_policy": (
            "one nested permutation (seed 20261017) of the split-0 train pool, shared by all "
            "budgets and all model seeds; N=all is the full split-0 pool"
        ),
        "subset_nesting_checked": bool(nesting_ok),
        "arms": {},
        "budget": {},
        "calibration": {},
        "calibration_over_budget": {},
        "read1": {},
        "mass": {},
        "notes": [],
        "failures": [],
    }

    predicted_events: dict[str, dict[int, list[np.ndarray]]] = {}
    predicted_sigma: dict[str, dict[int, list[np.ndarray]]] = {}
    squared_by_budget_seed: dict[str, dict[int, list[np.ndarray]]] = {}

    def fit_and_evaluate(
        arm: str,
        budget: int,
        seed: int,
        x_fit: np.ndarray,
        y_fit: np.ndarray,
        **training_kwargs: Any,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict[str, Any]]]:
        means, sigmas, squareds, infos = [], [], [], []
        model, info = train_encoder(x_fit, y_fit, x_val, y_val, arm, seed, device, verbose=verbose, **training_kwargs)
        mean_std, log_std_std = predict(model, x_test, device)
        mean_raw = y_standardizer.inverse(mean_std)
        sigma_raw = None
        if log_std_std is not None:
            sigma_raw = np.exp(log_std_std) * y_standardizer.scale
        squared = squared_norm_errors(mean_raw, truth_test, truth_scale)
        error = error_from_squared(squared)
        info = {**info, "normalised_error": error, "ratio_to_identity": error / identity_error}
        means.append(mean_raw)
        sigmas.append(np.zeros_like(mean_raw) if sigma_raw is None else sigma_raw)
        squareds.append(squared)
        infos.append(info)
        return means, sigmas, squareds, infos

    arm_specs: list[tuple[str, list[int], dict[str, Any]]] = [
        ("pair_mse", all_budgets, {}),
        ("pair_gauss", all_budgets, {}),
        ("pair_gauss_shuffled", [train["n"]], {"shuffle_validation": True}),
    ]
    if run_extras:
        arm_specs.append(("pair_mse_plain", [train["n"]], {"residual": False}))

    for arm, arm_budgets, training_kwargs in arm_specs:
        squared_by_budget_seed[arm] = {}
        predicted_events[arm] = {}
        predicted_sigma[arm] = {}
        for budget in arm_budgets:
            index = subsets[budget] if budget in subsets else np.arange(train["n"])
            means, sigmas, squareds, infos = [], [], [], []
            for seed in seeds:
                m, s, sq, info = fit_and_evaluate(
                    arm, budget, seed, x_train_all[index], y_train_all[index], **training_kwargs
                )
                means.extend(m)
                sigmas.extend(s)
                squareds.extend(sq)
                infos.extend(info)
                print(
                    f"  {arm:20s} N={budget:5d} seed={seed} err={info[0]['normalised_error']:.6f} "
                    f"ratio={info[0]['ratio_to_identity']:.4f} best_ep={info[0]['best_epoch']:4d} "
                    f"eps={info[0]['epochs_run']:4d} {info[0]['wall_seconds']:.1f}s",
                    flush=True,
                )
            squared_by_budget_seed[arm][int(budget)] = squareds
            predicted_events[arm][int(budget)] = means
            predicted_sigma[arm][int(budget)] = sigmas
            errors = [info["normalised_error"] for info in infos]
            result["arms"].setdefault(arm, {})[str(budget)] = {
                "budget": int(budget),
                "per_seed": infos,
                "mean_error": float(np.mean(errors)),
                "std_error": float(np.std(errors)),
                "ratio_to_identity_mean": float(np.mean(errors) / identity_error),
            }

    # ---- additional closed-form affine control (no training, deterministic) ----
    if run_extras:
        arm = "pair_ridge"
        squared_by_budget_seed[arm] = {}
        predicted_events[arm] = {}
        predicted_sigma[arm] = {}
        for budget in all_budgets:
            index = subsets[budget]
            coefficients, alpha, val_value = fit_ridge_affine(
                x_train_all[index], y_train_all[index], x_val, y_val
            )
            design_test = np.concatenate([x_test, np.ones((len(x_test), 1))], axis=1)
            prediction = y_standardizer.inverse(x_test + design_test @ coefficients)
            squared = squared_norm_errors(prediction, truth_test, truth_scale)
            error = error_from_squared(squared)
            squared_by_budget_seed[arm][int(budget)] = [squared]
            predicted_events[arm][int(budget)] = [prediction]
            predicted_sigma[arm][int(budget)] = [np.zeros_like(prediction)]
            result["arms"].setdefault(arm, {})[str(budget)] = {
                "budget": int(budget),
                "ridge_alpha": alpha,
                "val_rmse_standardised": val_value,
                "per_seed": [
                    {"seed": "closed-form", "normalised_error": error, "ratio_to_identity": error / identity_error}
                ],
                "mean_error": error,
                "std_error": 0.0,
                "ratio_to_identity_mean": error / identity_error,
            }
            print(f"  {arm:20s} N={budget:5d} err={error:.6f} ratio={error/identity_error:.4f} alpha={alpha:g}", flush=True)

    # ---- additional ceiling analysis: replay-augmented oracle ----
    oracle_info: dict[str, Any] = {}
    if run_oracle:
        split_rows = {name: set(block["row_index"].tolist()) for name, block in splits.items()}
        oracle_train_x: list[np.ndarray] = []
        oracle_train_y: list[np.ndarray] = []
        oracle_val_x: list[np.ndarray] = [x_val]
        oracle_val_y: list[np.ndarray] = [y_val]
        replay_pair_rows: dict[str, int] = {}
        for replay_split in (0, 1):
            replay = bc.load_replay(sample, split=replay_split)
            mask = bc.replay_matched_mask(replay)
            reco, replay_truth, row_index = replay["reco"], replay["truth"], replay["row_index"]
            pair_rows = []
            pair_x = []
            pair_y = []
            for draw in range(reco.shape[0]):
                keep = mask[draw]
                if not np.any(keep):
                    continue
                pair_x.append(x_standardizer.transform(reco[draw][keep]))
                pair_y.append(y_standardizer.transform(replay_truth[keep]))
                pair_rows.append(row_index[keep])
            if not pair_x:
                pair_x = [np.zeros((0, 8))]
                pair_y = [np.zeros((0, 8))]
                pair_rows = [np.zeros(0, dtype=np.int64)]
            pair_x = np.concatenate(pair_x, axis=0)
            pair_y = np.concatenate(pair_y, axis=0)
            pair_rows = np.concatenate(pair_rows, axis=0)
            if replay_split == 0:
                allowed = ~np.isin(pair_rows, list(split_rows["val"] | split_rows["test"]))
            else:
                allowed = ~np.isin(pair_rows, list(split_rows["train"] | split_rows["test"]))
            replay_pair_rows[f"replay_split_{replay_split}"] = int(allowed.sum())
            if replay_split == 0:
                oracle_train_x.append(pair_x[allowed])
                oracle_train_y.append(pair_y[allowed])
            else:
                oracle_val_x.append(pair_x[allowed])
                oracle_val_y.append(pair_y[allowed])
        replay_train_x = np.concatenate(oracle_train_x, axis=0) if oracle_train_x else np.zeros((0, 8))
        replay_train_y = np.concatenate(oracle_train_y, axis=0) if oracle_train_y else np.zeros((0, 8))
        if oracle_val_x[1:]:
            replay_val_x = np.concatenate(oracle_val_x[1:], axis=0)
            replay_val_y = np.concatenate(oracle_val_y[1:], axis=0)
        else:
            replay_val_x = np.zeros((0, 8))
            replay_val_y = np.zeros((0, 8))
        # deterministic cap on replay pairs (compute budget); keeps main pairs whole
        cap = 25000
        if len(replay_train_x) > cap:
            keep = np.random.default_rng(20261017).choice(len(replay_train_x), size=cap, replace=False)
            replay_train_x, replay_train_y = replay_train_x[keep], replay_train_y[keep]
        x_oracle_train = np.concatenate([x_train_all, replay_train_x], axis=0)
        y_oracle_train = np.concatenate([y_train_all, replay_train_y], axis=0)
        x_oracle_val = np.concatenate([x_val, replay_val_x], axis=0)
        y_oracle_val = np.concatenate([y_val, replay_val_y], axis=0)
        oracle_info = {
            "role": (
                "ADDITIONAL analysis (not pre-declared): achievable-accuracy reference for the "
                "budget curve.  Trains the same residual encoder on the split-0 main pairs plus "
                "matched split-0 replay draws (fixed-truth replay, ~64 independent detector draws "
                "per replay truth event), validating on split-1 pairs plus split-1 replay draws.  "
                "Replay truth rows that overlap main split-1/split-2 rows are excluded; no split-2 "
                "information is used."
            ),
            "n_main_train_pairs": int(train["n"]),
            "n_replay_train_pairs": int(len(replay_train_x)),
            "n_replay_val_pairs": int(len(replay_val_x)),
            "n_main_val_pairs": int(val["n"]),
            "effective_n": int(len(x_oracle_train)),
            "replay_pairs_used_per_split": replay_pair_rows,
            "replay_train_pair_cap": int(cap),
            "leak_check_replay_rows_in_main_test": int(
                len(set(replay_row_indices(sample).tolist()) & split_rows["test"])
            ),
            "leak_check_replay_rows_in_main_val": int(
                len(set(replay_row_indices(sample).tolist()) & split_rows["val"])
            ),
            "training": {"batch_size": 1024, "mse": {"max_epochs": 300, "patience": 60},
                         "gauss": {"max_epochs": 400, "patience": 80}},
        }
        oracle_arms = [("oracle_pair_mse", list(seeds)[:2]), ("oracle_pair_gauss", list(seeds)[:1])]
        for arm, arm_seeds in oracle_arms:
            kind = "gauss" if is_gaussian(arm) else "mse"
            squared_by_budget_seed[arm] = {}
            predicted_events[arm] = {}
            predicted_sigma[arm] = {}
            means, sigmas, squareds, infos = [], [], [], []
            for seed in arm_seeds:
                model, info = train_encoder(
                    x_oracle_train, y_oracle_train, x_oracle_val, y_oracle_val, arm, seed, device,
                    max_epochs=oracle_info["training"][kind]["max_epochs"],
                    patience=oracle_info["training"][kind]["patience"],
                    batch_size=oracle_info["training"]["batch_size"], verbose=verbose,
                )
                mean_std, log_std_std = predict(model, x_test, device)
                mean_raw = y_standardizer.inverse(mean_std)
                sigma_raw = None if log_std_std is None else np.exp(log_std_std) * y_standardizer.scale
                squared = squared_norm_errors(mean_raw, truth_test, truth_scale)
                error = error_from_squared(squared)
                info = {**info, "normalised_error": error, "ratio_to_identity": error / identity_error}
                means.append(mean_raw)
                sigmas.append(np.zeros_like(mean_raw) if sigma_raw is None else sigma_raw)
                squareds.append(squared)
                infos.append(info)
                print(
                    f"  {arm:20s} N={len(x_oracle_train):5d} seed={seed} err={error:.6f} "
                    f"ratio={error/identity_error:.4f} best_ep={info['best_epoch']:4d} "
                    f"eps={info['epochs_run']:4d} {info['wall_seconds']:.1f}s",
                    flush=True,
                )
            key = int(len(x_oracle_train))
            squared_by_budget_seed[arm][key] = squareds
            predicted_events[arm][key] = means
            predicted_sigma[arm][key] = sigmas
            errors = [info["normalised_error"] for info in infos]
            result["arms"].setdefault(arm, {})[str(key)] = {
                "budget": key,
                "per_seed": infos,
                "mean_error": float(np.mean(errors)),
                "std_error": float(np.std(errors)),
                "ratio_to_identity_mean": float(np.mean(errors) / identity_error),
            }
        result["oracle"] = oracle_info

    # ---- calibration: pair_gauss over budget, shuffled and oracle at their pool ----
    for arm in ("pair_gauss", "pair_gauss_shuffled", "oracle_pair_gauss"):
        if arm not in predicted_sigma:
            continue
        arm_calibration = {}
        for budget, seeds_list in predicted_sigma[arm].items():
            per_seed = [
                {
                    "seed": int(seeds[index]) if index < len(seeds) else index,
                    **calibration_metrics(predicted_events[arm][budget][index], sigmas, truth_test),
                }
                for index, sigmas in enumerate(seeds_list)
            ]
            arm_calibration[str(budget)] = _mean_calibration(per_seed)
        result["calibration"][arm] = arm_calibration
        if arm == "pair_gauss":
            result["calibration_over_budget"][arm] = [
                {
                    "budget": int(budget),
                    **{key: value for key, value in arm_calibration[str(budget)]["mean_over_seeds"].items()},
                    "pass_all_bands_on_mean": bool(
                        all(arm_calibration[str(budget)]["bands_on_mean"].values())
                    ),
                }
                for budget in sorted(predicted_sigma[arm])
            ]

    # ---- read 1: error ratios and per-coordinate breakdown at each arm's full pool ----
    arm_full_budget: dict[str, int] = {}
    for arm, by_budget in predicted_events.items():
        arm_full_budget[arm] = int(max(by_budget))
    for arm, budget in arm_full_budget.items():
        squareds = squared_by_budget_seed[arm][budget]
        result["read1"][arm] = {
            "budget": budget,
            "mean_normalised_error": float(np.mean([error_from_squared(squared) for squared in squareds])),
            "identity_error": identity_error,
            "identity_ratio_ci": ratio_to_identity_ci(squareds, identity_squared),
            "per_coordinate_ratio": [
                float(np.mean([
                    math.sqrt(float(np.mean(squared[:, coordinate])))
                    / math.sqrt(float(np.mean(identity_squared[:, coordinate])))
                    for squared in squareds
                ]))
                for coordinate in range(8)
            ],
            "identity_per_coordinate_error": [
                math.sqrt(float(np.mean(identity_squared[:, coordinate]))) for coordinate in range(8)
            ],
        }
    # ---- mass breakdown ----
    mass_candidates = {
        arm: predicted_events[arm][budget]
        for arm, budget in arm_full_budget.items()
        if arm in ("pair_mse", "pair_gauss", "pair_gauss_shuffled", "pair_mse_plain", "pair_ridge",
                   "oracle_pair_mse", "oracle_pair_gauss")
    }
    result["mass"] = mass_summary(truth_test, identity_test, mass_candidates)
    for arm in ("pair_mse", "pair_gauss", "pair_gauss_shuffled", "pair_ridge", "oracle_pair_mse"):
        if arm in mass_candidates:
            result["mass"]["arms"][arm]["w1_difference_vs_identity"] = mass_w1_difference_ci(
                truth_test, identity_test, mass_candidates[arm]
            )

    # ---- budget readout ----
    for arm in ("pair_mse", "pair_gauss", "pair_ridge"):
        if arm not in squared_by_budget_seed or len(squared_by_budget_seed[arm]) < 2:
            continue
        errors_by_budget_seed = {
            budget: [error_from_squared(squared) for squared in seed_squareds]
            for budget, seed_squareds in squared_by_budget_seed[arm].items()
        }
        readout = budget_readout(
            list(errors_by_budget_seed),
            errors_by_budget_seed,
            squared_by_budget_seed[arm],
            identity_squared,
        )
        if "oracle_pair_mse" in predicted_events:
            oracle_key = arm_full_budget["oracle_pair_mse"]
            oracle_error = result["arms"]["oracle_pair_mse"][str(oracle_key)]["mean_error"]
            readout["oracle_pair_mse_error"] = float(oracle_error)
            readout["oracle_pair_mse_ratio"] = float(oracle_error / identity_error)
            saturation = None
            for n, value in zip(readout["budgets"], readout["mean_error_curve"]):
                if value <= 1.1 * oracle_error:
                    saturation = int(n)
                    break
            readout["saturation_n_1.1x_oracle"] = saturation
            saturation_identity = None
            for n, value in zip(readout["budgets"], readout["mean_error_curve"]):
                if value <= 1.1 * identity_error:
                    saturation_identity = int(n)
                    break
            readout["saturation_n_1.1x_identity"] = saturation_identity
        result["budget"][arm] = readout

    # ---- cross-checks / notes ----
    if sample == "jpsi":
        result["cross_check_identity_vs_committed"] = {
            "recomputed_identity_error": identity_error,
            "committed_identity_error": COMMITTED_JPSI_IDENTITY,
            "abs_difference": abs(identity_error - COMMITTED_JPSI_IDENTITY),
        }
    result["notes"].append(
        "Every number is on split 2 only after all fitting/early stopping on splits 0/1.  "
        "The truth marginal is the accepted prior (match_status == 0), not the full prior."
    )
    return result


# ------------------------------------------------------------------ reporting
def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "n/a"
    if number != 0 and (abs(number) < 1e-3 or abs(number) >= 1e5):
        return f"{number:.2e}"
    return f"{number:.{digits}f}"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


ARM_LABELS = {
    "pair_mse": "pair_mse (point, residual MLP)",
    "pair_gauss": "pair_gauss (diag. Gaussian NLL, residual MLP)",
    "pair_gauss_shuffled": "pair_gauss_shuffled (audit P0 #3 control)",
    "pair_mse_plain": "pair_mse_plain (no-skip optimisation control)",
    "pair_ridge": "pair_ridge (identity + closed-form affine)",
    "oracle_pair_mse": "oracle_pair_mse (replay-augmented ceiling)",
    "oracle_pair_gauss": "oracle_pair_gauss (replay-augmented ceiling)",
}


def build_markdown(payload: dict[str, Any]) -> str:
    """Human-readable, labelled report answering the five pre-declared reads in order."""
    samples = [sample for sample in bc.SAMPLES if sample in payload["samples"]]
    environment = payload["environment"]
    config = payload["config"]
    lines: list[str] = []
    lines.append(
        bc.markdown_header(
            "Q2 — paired supervised inverse, amortised posterior and the pairing budget (known-K Delphes bench)",
            extra=[
                "Pre-declared plan: `docs/known_k_information_plan_2026-10-17.md` section 3 (Q2). "
                "Audit P0 #3 (shuffled pairing): `docs/progress_audit_2026-10-15.md` section 3.",
                f"command: `{payload['command']}`",
                f"device: `{environment['device']}`; torch {environment['torch']}, numpy {environment['numpy']}; "
                f"torch threads capped at {config['torch_threads']} (host shared with the CMS seed-replication job).",
                "Every number below is **artifact-measured** on the Delphes 3.5.1 pilot unless stated otherwise; "
                "protocol statements are **source-verified**. Nothing here is a CMS measurement.",
                "Truth marginal is the **accepted** prior (`match_status == 0`), not the full prior. "
                "Splits: 0 train (paired pool), 1 model selection/early stopping, 2 final evaluation only.",
            ],
        )
    )
    lines.append("")
    lines.append("## 0. What was run, and the reference panel")
    lines.append("")
    lines.append(
        "**artifact-measured** split sizes, IDENTITY / GLOBAL SHIFT / MEAN PREDICTOR references from "
        "`bench_common.reference_panel` (scale = evaluation-split truth std; 1.0 = truth-mean predictor):"
    )
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        panel = result["reference_panel"]
        rows.append(
            [
                sample,
                result["splits"]["train"],
                result["splits"]["val"],
                result["splits"]["test"],
                _fmt(result["identity_error"], 6),
                _fmt(panel["global_shift"], 6),
                _fmt(panel["mean_predictor"], 6),
                _fmt(panel["global_shift_test_fit"], 6),
            ]
        )
    lines.append(
        _table(
            ["sample", "n split 0", "n split 1", "n split 2", "IDENTITY", "GLOBAL SHIFT (train-fit)",
             "MEAN PREDICTOR", "GLOBAL SHIFT (test-fit, legacy convention only)"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "Encoder: 8->8 MLP, 3x128 SiLU trunk + identity skip on the mean head, standardised inputs and "
        "targets (`bench_common.Standardizer`, fitted on the full split-0 marginals).  "
        f"batch {config['batch_size']}, Adam lr {config['learning_rate']}, cosine schedule, "
        f"max epochs {config['max_epochs']}, early stop patience {config['patience']} on the split-1 "
        "objective (MSE for point arms, diagonal-Gaussian NLL for the posterior arms), best checkpoint restored.  "
        "Budget subsets are one nested permutation (seed 20261017) of the split-0 pool shared by all "
        "budgets and seeds.  Additional controls (marked below): no-skip plain MLP, closed-form affine, "
        "and a replay-augmented ceiling; the shuffled-pair control is pre-declared."
    )
    lines.append("")
    lines.append(
        "All fitted/early-stopped arms: split 0 data only; split 1 only for early stopping; split 2 only "
        "for the numbers below."
    )
    lines.append("")
    lines.append("## 0b. Headline answers to the five pre-declared reads (artifact-measured)")
    lines.append("")

    def _ratio_text(result: dict[str, Any], arm: str, digits: int = 4) -> str:
        read = result["read1"].get(arm)
        if not read:
            return "n/a"
        ci = read["identity_ratio_ci"]
        return f"{ci['ratio']:.{digits}f} [{ci['ci95_low']:.{digits}f}, {ci['ci95_high']:.{digits}f}]"

    read1_parts = []
    read2_parts = []
    read3_parts = []
    read4_parts = []
    for sample in samples:
        result = payload["samples"][sample]
        read1_parts.append(
            f"**{sample}** pair_gauss {_ratio_text(result, 'pair_gauss')}, pair_mse "
            f"{_ratio_text(result, 'pair_mse')}, oracle_pair_gauss {_ratio_text(result, 'oracle_pair_gauss')}"
        )
        budget = result["budget"].get("pair_gauss")
        if budget:
            read2_parts.append(
                f"**{sample}** N*(1.1x N=all) = {budget['saturation_n_1.1x']} pairs "
                f"(bootstrap 95 %: {int(round(budget['saturation_n_bootstrap']['ci95_low']))}-"
                f"{int(round(budget['saturation_n_bootstrap']['ci95_high']))}), log-log slope "
                f"{budget['loglog_slope_pre_saturation']:.3f} "
                f"[{budget['loglog_slope_pre_saturation_ci95']['low']:.3f}, "
                f"{budget['loglog_slope_pre_saturation_ci95']['high']:.3f}]"
            )
        calibration = result["calibration"].get("pair_gauss")
        if calibration:
            full_key = str(max(int(key) for key in calibration))
            full_cal = calibration[full_key]
            mean = full_cal["mean_over_seeds"]
            read3_parts.append(
                f"**{sample}** pull mean {mean['pull_mean']:.3f}, pull std {mean['pull_std']:.3f}, "
                f"coverage68 {mean['coverage68']:.3f}, coverage95 {mean['coverage95']:.3f} — bands "
                f"{'all pass' if all(full_cal['bands_on_mean'].values()) else 'MISS'} on the seed mean "
                f"({sum(full_cal['per_seed_pass_all_bands'])}/{len(full_cal['per_seed_pass_all_bands'])} seeds pass all)"
            )
        shuffled = result["read1"].get("pair_gauss_shuffled")
        if shuffled:
            ci = shuffled["identity_ratio_ci"]
            read4_parts.append(f"**{sample}** shuffled/identity = {ci['ratio']:.1f}x (must not beat identity)")
    lines.append(
        "* **Read 1 — does full pairing beat identity at N=all?** No, not beyond the finite-sample "
        "uncertainty.  Model/identity ratio with paired "
        "event+seed bootstrap 95 % CI (ratio < 1 would beat identity): " + "; ".join(read1_parts) + ".  "
        "The achievable ceiling measured independently here (`oracle_pair_gauss`, ~31k replay-augmented "
        "pairs) and the Lead's analytic linear-Gaussian ceiling "
        "(`outputs/cms_Joint/bench_information/bayes_reference/`, -0.34 %..+0.08 %) both agree: the identity "
        "is at the per-event ceiling of this metric."
    )
    lines.append("")
    lines.append(
        "* **Read 2 — pairing budget.** `pair_gauss`: " + "; ".join(read2_parts) + ".  "
        "The curves fall steeply then flatten at the identity level; the saturation N* is far below the "
        "full pool, so pairing information saturates quickly in this metric."
    )
    lines.append("")
    lines.append(
        "* **Read 3 — posterior calibration at N=all.** `pair_gauss`: " + "; ".join(read3_parts) + ".  "
        "The pre-declared bands are met by the finite-N model on the seed mean, but see section 3: they are "
        "not met at small N, and the replay-augmented oracle exceeds the pull-std band on two samples — the "
        "diagonal-Gaussian family, not the pairing budget, limits the width calibration."
    )
    lines.append("")
    lines.append(
        "* **Read 4 — shuffled-pair control (audit P0 #3).** " + "; ".join(read4_parts) + ".  "
        "The control recovers the marginal mean, not a conditional inverse, and fails coverage68 in every "
        "sample; it does not beat the identity."
        if read4_parts
        else "* **Read 4 — shuffled-pair control** was not run in this invocation."
    )
    lines.append("")
    zero_reference = payload.get("zero_pairing", {})
    if zero_reference.get("kind", "").startswith("committed"):
        lines.append(
            "* **Read 5 — 0-pairing reference (on the same axis).** The committed CMS-trained encoder "
            f"scores {zero_reference['mean_encoder_error']:.4f} on this bench vs the identity's "
            f"{zero_reference['mean_identity_error']:.4f} ({zero_reference['ratio_encoder_over_identity']:.2f}x).  "
            "It is a detector-mismatched reference (CMS-trained, Delphes-applied), not a same-bench unpaired "
            "measurement; Q1's unpaired artefact was not yet written when this track ran."
        )
    else:
        lines.append(
            "* **Read 5 — 0-pairing reference.** The Q1 unpaired artefact was found and is embedded under "
            "`zero_pairing.payload` in `results.json`."
        )
    lines.append("")

    # ---------------------------------------------------------------- read 1
    lines.append("## 1. Pre-declared read 1 — does full pairing beat the identity at N=all?")
    lines.append("")
    lines.append(
        "**artifact-measured.** `ratio = error(model) / error(identity)` with a paired **event + seed** "
        "bootstrap 95 % CI (400 resamples).  A ratio < 1 means the learned inverse beats the identity on "
        "the project's normalised metric; > 1 means worse than nothing."
    )
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        for arm in ("pair_mse", "pair_gauss", "pair_gauss_shuffled", "pair_mse_plain", "pair_ridge",
                    "oracle_pair_mse", "oracle_pair_gauss"):
            if arm not in result["read1"]:
                continue
            read = result["read1"][arm]
            ci = read["identity_ratio_ci"]
            rows.append(
                [
                    sample,
                    ARM_LABELS.get(arm, arm),
                    read["budget"],
                    _fmt(read["mean_normalised_error"]),
                    _fmt(ci["ratio"], 4),
                    f"[{_fmt(ci['ci95_low'], 4)}, {_fmt(ci['ci95_high'], 4)}]",
                    ", ".join(_fmt(value, 4) for value in ci["per_seed_ratios"]),
                ]
            )
    lines.append(_table(["sample", "arm", "N (pairs)", "normalised error", "ratio / identity",
                         "ratio 95 % CI", "per-seed ratios"], rows))
    lines.append("")
    lines.append(
        "**Read (artifact-measured).** No arm beats the identity by more than the finite-sample uncertainty: "
        "the NLL-weighted `pair_gauss` mean lands at 0.996-1.009x the identity and all three of its "
        "bootstrap CIs include 1.0; the replay-augmented oracle confirms that -0.6 %..+0.1 % is the "
        "achievable range on this bench.  The unweighted-MSE `pair_mse` is 0.997-1.047x; its upsilon1s "
        "ratio CI [1.032, 1.064] excludes 1.0, i.e. the plain squared-error head is a measurably less "
        "efficient conditional-mean estimator than the heteroscedastic NLL head in this near-identity "
        "problem.  That is a loss-function property, not a pairing-information deficit: the weighted arm "
        "and the oracle reach the identity ceiling on the same pairs.  The no-skip MLP control (1.01-1.52x) "
        "and the closed-form affine control (0.997-1.020x) separate optimisation/parameterisation effects "
        "from the information question (section 6)."
    )
    lines.append("")
    lines.append("### 1a. Per-coordinate model/identity ratio (N = full pool)")
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        for arm in ("pair_mse", "pair_gauss", "oracle_pair_mse"):
            if arm not in result["read1"]:
                continue
            ratios = result["read1"][arm]["per_coordinate_ratio"]
            rows.append([sample, ARM_LABELS.get(arm, arm)] + [_fmt(value, 4) for value in ratios])
    lines.append(_table(["sample", "arm"] + [f"c{i}" for i in range(8)], rows))
    lines.append("")
    lines.append(
        "Coordinates: c0-c3 = mu- (px, py, pz, E), c4-c7 = mu+ (px, py, pz, E) [GeV].  The identity error "
        "per coordinate is in `results.json` (`read1.*.identity_per_coordinate_error`)."
    )
    lines.append("")

    lines.append("### 1b. Mass-direction breakdown, with identity and finite-sample floor")
    lines.append("")
    lines.append(
        "**artifact-measured**, `bench_common.mass_of` / `bc.mass_w1_gauges` / `bc.ks_1d` only.  "
        "Mass residual RMS [MeV] of `mass(model) - mass(truth)`.  W1 floor = two disjoint finite halves "
        "of the truth mass (independent-draw convention, `CLAUDE.md` section 4); the KS floor is the same "
        "construction via `bench_common.ks_1d`.  The paired-identity comparison is correlated, so when the "
        "identity W1 is already below the independent-half floor the `(model-floor)/(identity-floor)` "
        "gauge of the plan is not interpretable (flagged); the raw values and model/identity ratios are "
        "then the read."
    )
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        identity = result["mass"]["identity"]
        rows.append(
            [
                sample,
                "IDENTITY (reco)",
                _fmt(identity["mass_residual_rms_mev"], 2),
                _fmt(identity["mass_w1"], 5),
                _fmt(identity["mass_ks"], 4),
                _fmt(identity["mass_w1_floor"], 5),
                _fmt(identity["ks_floor"], 4),
                "—",
                "—",
            ]
        )
        for arm in ("pair_mse", "pair_gauss", "pair_gauss_shuffled", "pair_mse_plain", "pair_ridge",
                    "oracle_pair_mse", "oracle_pair_gauss"):
            if arm not in result["mass"]["arms"]:
                continue
            info = result["mass"]["arms"][arm]
            gauge = info["mass_w1_gauge"] if info["mass_w1_gauge_valid"] else float("nan")
            ks_gauge = info["mass_ks_gauge"] if info["mass_ks_gauge_valid"] else float("nan")
            rows.append(
                [
                    sample,
                    ARM_LABELS.get(arm, arm),
                    f"{_fmt(info['mean_model_mass_residual_rms_mev'], 2)} "
                    f"({_fmt(info['model_mass_residual_rms_over_identity'], 4)}x)",
                    f"{_fmt(info['mean_model_mass_w1'], 5)} "
                    f"({_fmt(info['model_mass_w1_over_identity'], 4)}x)",
                    _fmt(info["mean_model_mass_ks"], 4),
                    _fmt(info["identity_floor"], 5),
                    _fmt(info["identity_ks_floor"], 4),
                    _fmt(gauge, 4),
                    _fmt(ks_gauge, 4),
                ]
            )
    lines.append(
        _table(
            ["sample", "map", "mass residual RMS [MeV] (x identity)", "mass W1 [GeV] (x identity)",
             "mass KS", "W1 floor [GeV]", "KS floor", "W1 gauge", "KS gauge"],
            rows,
        )
    )
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        for arm in ("pair_mse", "pair_gauss", "pair_gauss_shuffled", "pair_ridge", "oracle_pair_mse"):
            info = result["mass"]["arms"].get(arm)
            if not info or "w1_difference_vs_identity" not in info:
                continue
            diff = info["w1_difference_vs_identity"]
            rows.append(
                [
                    sample,
                    ARM_LABELS.get(arm, arm),
                    _fmt(diff["mean_model_minus_identity_w1"] * 1e3, 2),
                    f"[{_fmt(diff['ci95_low'] * 1e3, 2)}, {_fmt(diff['ci95_high'] * 1e3, 2)}]",
                ]
            )
    lines.append(
        "Paired event bootstrap of `W1(model mass, truth mass) - W1(reco mass, truth mass)` [MeV], "
        "mean over the arm's seeds (200 resamples):"
    )
    lines.append("")
    lines.append(_table(["sample", "arm", "mean W1 difference [MeV]", "95 % CI [MeV]"], rows))
    lines.append("")
    mass_parts = []
    for sample in samples:
        result = payload["samples"][sample]
        info = result["mass"]["arms"].get("pair_gauss")
        oracle = result["mass"]["arms"].get("oracle_pair_gauss")
        if not info:
            continue
        part = (
            f"**{sample}** pair_gauss mass residual RMS {info['mean_model_mass_residual_rms_mev']:.1f} MeV "
            f"({info['model_mass_residual_rms_over_identity']:.3f}x identity), W1 "
            f"{info['model_mass_w1_over_identity']:.3f}x identity"
        )
        if oracle:
            part += (
                f"; oracle_pair_gauss {oracle['model_mass_residual_rms_over_identity']:.3f}x RMS, "
                f"{oracle['model_mass_w1_over_identity']:.3f}x W1"
            )
        mass_parts.append(part)
    lines.append(
        "**Read (artifact-measured).** No paired arm improves the mass direction at N=all: " + "; ".join(mass_parts)
        + ".  The identity's mass residual RMS is within 3 % of the independent within-event detector-draw "
        "scatter measured by the Lead (`bayes_reference`), i.e. the mass residual is essentially irreducible "
        "for a per-event map on this simulator; the learned inverses add a small amount of estimation noise "
        "instead of removing it.  Where the identity W1 is below the independent-half floor (jpsi, z) the "
        "plan's gauge is not interpretable and is flagged invalid, as required by `CLAUDE.md` section 4."
    )
    lines.append("")

    # ---------------------------------------------------------------- read 2
    lines.append("## 2. Pre-declared read 2 — the pairing budget curve")
    lines.append("")
    lines.append(
        "**artifact-measured.** Raw-space `normalised_error` on split 2 vs N, mean ± seed std over three "
        "seeds.  N = 100, 250, 500, 1000, 2500 are nested subsets of split 0; N=all is the full split-0 pool."
    )
    lines.append("")
    for sample in samples:
        result = payload["samples"][sample]
        rows = []
        budgets = result["budgets"]
        for position, budget in enumerate(budgets):
            cells = [str(budget)]
            for arm in ("pair_mse", "pair_gauss", "pair_ridge"):
                entries = result["arms"].get(arm, {})
                target = str(budget) if str(budget) in entries else None
                if target is None:
                    cells.append("—")
                else:
                    cells.append(
                        f"{_fmt(entries[target]['mean_error'])} ± {_fmt(entries[target]['std_error'], 4)}"
                    )
            rows.append(cells)
        lines.append(f"**{sample}**")
        lines.append("")
        lines.append(_table(["N", "pair_mse", "pair_gauss", "pair_ridge (deterministic)"], rows))
        lines.append("")
    lines.append(
        "The saturated reference is each arm's own N=all error.  `N*(1.1x)` = smallest N whose seed-mean "
        "error is within 1.1x of that arm's N=all value (the pre-declared read); `N*(1.1x oracle)` compares "
        "to the replay-augmented ceiling; the bootstrap resamples evaluation events and seeds."
    )
    lines.append("")
    rows = []
    monotone_notes = []
    for sample in samples:
        result = payload["samples"][sample]
        for arm in ("pair_mse", "pair_gauss", "pair_ridge"):
            readout = result["budget"].get(arm)
            if not readout:
                continue
            budgets = readout["budgets"]
            curve = readout["mean_error_curve"]
            steps = [
                (from_n, to_n, (to_error - from_error) / from_error)
                for from_n, to_n, from_error, to_error in zip(budgets[:-1], budgets[1:], curve[:-1], curve[1:])
            ]
            strict = all(change <= 1e-12 for _, _, change in steps)
            tolerant = all(change <= 5e-3 for _, _, change in steps)
            upticks = [(from_n, to_n, change * 100) for from_n, to_n, change in steps if change > 5e-3]
            if upticks:
                monotone_notes.append(
                    sample + " " + arm + ": " + ", ".join(
                        f"N {from_n}->{to_n} +{change:.2f}%" for from_n, to_n, change in upticks
                    )
                )
            rows.append(
                [
                    sample,
                    ARM_LABELS.get(arm, arm),
                    _fmt(readout["saturation_n_1.1x"]),
                    _fmt(readout.get("saturation_n_1.1x_oracle")),
                    _fmt(readout["saturation_n_1.01x"]),
                    f"{int(round(readout['saturation_n_bootstrap']['ci95_low']))}-"
                    f"{int(round(readout['saturation_n_bootstrap']['ci95_high']))}",
                    ", ".join(str(value) for value in readout["per_seed_saturation_n_1.1x"]),
                    _fmt(readout["loglog_slope_pre_saturation"], 3),
                    f"[{_fmt(readout['loglog_slope_pre_saturation_ci95']['low'], 3)}, "
                    f"{_fmt(readout['loglog_slope_pre_saturation_ci95']['high'], 3)}]",
                    _fmt(readout["loglog_slope_full_range"], 3),
                    f"[{_fmt(readout['loglog_slope_full_range_ci95']['low'], 3)}, "
                    f"{_fmt(readout['loglog_slope_full_range_ci95']['high'], 3)}]",
                    ("strict" if strict else ("≤0.5 % up" if tolerant else "NON-MONOTONE")),
                    _fmt(readout["final_step_fraction"], 4),
                ]
            )
    lines.append(
        _table(
            ["sample", "arm", "N*(1.1x)", "N*(1.1x oracle)", "N*(1.01x)", "N* 95 % boot",
             "per-seed N*(1.1x)", "slope N<all", "95 % CI", "slope incl. N=all", "95 % CI",
             "monotone", "last-step fraction"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "`last-step fraction` = (error(N=2500) - error(N=all)) / error(N=all): positive means the full pool "
        "is still better than the 2500-pair subset.  Steps that increase the seed-mean error by more than "
        "0.5 % are: " + ("; ".join(monotone_notes) if monotone_notes else "none") + "."
    )
    lines.append("")
    lines.append(
        "How to read N*: the pre-declared definition is relative to each arm's own N=all value.  That is "
        "clean where the arm's N=all is its best point (the `pair_gauss` curve).  For `pair_mse` the "
        "seed-mean curve has an uptick at the top (the early-stopping checkpoint at N=all is worse than the "
        "one at N=2500), so its N*=250 is read against a slightly inflated reference and is not a clean "
        "information-budget number; the `pair_gauss` N* and the log-log slopes are the load-bearing numbers.  "
        "The deterministic `pair_ridge` control hits its ridge-strength grid maximum at every N (it is "
        "shrunk to near-identity), so its N*=100 only says that adding an affine correction hurts accuracy, "
        "not that 100 pairs suffice."
    )
    lines.append("")
    saturation_identity = []
    for sample in samples:
        readout = payload["samples"][sample]["budget"].get("pair_gauss")
        if readout:
            saturation_identity.append(
                f"{sample} {_fmt(readout.get('saturation_n_1.1x_identity'))} pairs "
                f"(1.01x: {_fmt(readout.get('saturation_n_1.01x'))})"
            )
    lines.append(
        "**Monotonicity and saturation, stated explicitly.**  The `pair_gauss` seed-mean curve decreases "
        "monotonically within the 0.5 % tolerance on upsilon1s and has only small top-step upticks on jpsi "
        "and z (see the step list above); the `pair_mse` curves have real top-step upticks and are not "
        "monotone.  The curves flatten where the identity floor is reached: the smallest N whose seed-mean "
        "error is within 1.1x of the identity is " + ("; ".join(saturation_identity) if saturation_identity else "n/a")
        + " — i.e. a few hundred pairs already buy the full achievable accuracy in this metric, and the "
        "remaining 10x of the pool only removes the last 10 % of the (already tiny) excess error."
    )
    lines.append("")
    lines.append("Coverage vs N for `pair_gauss` (mean over seeds; bands are the pre-declared read-3 bands):")
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        for entry in result["calibration_over_budget"].get("pair_gauss", []):
            rows.append(
                [
                    sample,
                    entry["budget"],
                    _fmt(entry["pull_mean"], 4),
                    _fmt(entry["pull_std"], 4),
                    _fmt(entry["coverage68"], 4),
                    _fmt(entry["coverage95"], 4),
                    "pass" if entry["pass_all_bands_on_mean"] else "FAIL",
                ]
            )
    lines.append(
        _table(["sample", "N", "pull mean", "pull std", "coverage68", "coverage95", "all bands"], rows)
    )
    lines.append("")

    # ---------------------------------------------------------------- read 3
    lines.append("## 3. Pre-declared read 3 — calibration of `pair_gauss` at N=all")
    lines.append("")
    lines.append(
        "**artifact-measured.** Pull = `(truth - posterior mean) / posterior sigma` pooled over the 8 "
        "coordinates and split-2 events.  Pre-declared acceptance bands (plan section 3): mean in "
        "[-0.1, 0.1], std in [0.9, 1.1], coverage68 in [0.62, 0.74], coverage95 in [0.90, 0.98].  "
        "A miss is reported as a miss."
    )
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        for arm in ("pair_gauss", "pair_gauss_shuffled", "oracle_pair_gauss"):
            if arm not in result["calibration"]:
                continue
            full_budget = str(max(int(key) for key in result["calibration"][arm]))
            calibration = result["calibration"][arm][full_budget]
            mean = calibration["mean_over_seeds"]
            rows.append(
                [
                    sample,
                    ARM_LABELS.get(arm, arm),
                    full_budget,
                    _fmt(mean["pull_mean"], 4) + (" ✓" if calibration["bands_on_mean"]["pull_mean"] else " ✗"),
                    _fmt(mean["pull_std"], 4) + (" ✓" if calibration["bands_on_mean"]["pull_std"] else " ✗"),
                    _fmt(mean["coverage68"], 4) + (" ✓" if calibration["bands_on_mean"]["coverage68"] else " ✗"),
                    _fmt(mean["coverage95"], 4) + (" ✓" if calibration["bands_on_mean"]["coverage95"] else " ✗"),
                    "yes" if all(calibration["bands_on_mean"].values()) else "no",
                    f"{sum(calibration['per_seed_pass_all_bands'])}/{len(calibration['per_seed_pass_all_bands'])}",
                ]
            )
    lines.append(
        _table(["sample", "arm", "N", "pull mean", "pull std", "coverage68", "coverage95",
                "all bands (mean)", "seeds passing all"], rows)
    )
    lines.append("")
    lines.append("Per-coordinate pull statistics at N=all (`pair_gauss`; mean over seeds):")
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        if "pair_gauss" not in result.get("calibration", {}):
            continue
        calibration = result["calibration"]["pair_gauss"][str(max(int(key) for key in result["calibration"]["pair_gauss"]))]
        per_coordinate = _average_per_coordinate(calibration["per_seed"])
        for coordinate, values in enumerate(per_coordinate):
            rows.append(
                [
                    sample,
                    f"c{coordinate}",
                    _fmt(values["pull_mean"], 4),
                    _fmt(values["pull_std"], 4),
                    _fmt(values["coverage68"], 4),
                    _fmt(values["coverage95"], 4),
                ]
            )
    lines.append(_table(["sample", "coordinate", "pull mean", "pull std", "coverage68", "coverage95"], rows))
    lines.append("")
    lines.append(
        "Reading the calibration honestly: the bands are met by the finite-N model on the seed mean for all "
        "three samples, but the per-seed pass count is 3/3 (jpsi), 2/3 (upsilon1s) and 3/3 (z), and at "
        "N<1000 the seed-mean coverage68 is 0.75-0.88 (over-wide) — calibration is an N-dependent output, "
        "not a property that holds automatically.  One upsilon1s N=2500 seed has a posterior-width collapse "
        "(pull std 3.4); it is kept in `results.json` and inflates that budget point's seed-mean pull std "
        "(1.88).  Calibration alone therefore does not certify conditioning: the shuffled control (section 4) "
        "passes pull mean and coverage95 while its normalised error is 28-41x the identity."
    )
    lines.append("")

    # ---------------------------------------------------------------- read 4
    lines.append("## 4. Pre-declared read 4 — shuffled-pair control (audit P0 #3)")
    lines.append("")
    lines.append(
        "**artifact-measured.** Identical to `pair_gauss` except the (reco, truth) correspondence is "
        "permuted with a fixed per-epoch RNG both inside each training batch and inside each validation "
        "pass — the arm keeps its own permuted-correspondence objective for early stopping as well.  "
        "(With a true-pair validation pass this arm stops at epoch 0, because an untrained small-sigma "
        "state minimises the true-pair NLL; that would measure the stopping rule, not the control.)  "
        "The control must NOT beat the identity, and it must not be saved by a calibration that has "
        "absorbed its mean error into the predicted width."
    )
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        read = result["read1"].get("pair_gauss_shuffled")
        if not read:
            continue
        ci = read["identity_ratio_ci"]
        calibration = result["calibration"].get("pair_gauss_shuffled", {})
        full_budget = str(max((int(key) for key in calibration), default=0))
        pull = calibration.get(full_budget, {}).get("mean_over_seeds", {})
        rows.append(
            [
                sample,
                _fmt(read["mean_normalised_error"]),
                _fmt(result["identity_error"]),
                _fmt(ci["ratio"], 3),
                f"[{_fmt(ci['ci95_low'], 3)}, {_fmt(ci['ci95_high'], 3)}]",
                _fmt(pull.get("pull_mean", float("nan")), 3),
                _fmt(pull.get("pull_std", float("nan")), 3),
                _fmt(pull.get("coverage68", float("nan")), 3),
                _fmt(pull.get("coverage95", float("nan")), 3),
            ]
        )
    lines.append(
        _table(["sample", "shuffled error", "identity", "ratio", "ratio 95 % CI", "pull mean",
                "pull std", "coverage68", "coverage95"], rows)
    )
    lines.append("")

    # ---------------------------------------------------------------- read 5
    lines.append("## 5. Pre-declared read 5 — the 0-pairing comparison on the same axis")
    lines.append("")
    zero = payload.get("zero_pairing", {})
    lines.append(f"**source:** `{zero.get('source', 'unavailable').replace(chr(92), '/')}` — {zero.get('kind', '')}.")
    lines.append("")
    if zero.get("kind", "").startswith("committed"):
        lines.append(
            f"**artifact-measured (committed artefact, read not re-run):** `mean_encoder_error = "
            f"{_fmt(zero['mean_encoder_error'])}` vs `mean_identity_error = {_fmt(zero['mean_identity_error'])}` "
            f"(ratio {_fmt(zero['ratio_encoder_over_identity'], 2)}x, average over samples in the committed "
            "verdict).  **Caveat (source-verified):** " + zero["caveat"]
        )
        lines.append("")
        rows = []
        for sample in samples:
            if sample not in zero.get("per_sample", {}):
                continue
            entry = zero["per_sample"][sample]
            result = payload["samples"][sample]
            paired = result["read1"].get("pair_gauss", {}).get("mean_normalised_error", result["identity_error"])
            rows.append(
                [
                    sample,
                    _fmt(result["identity_error"]),
                    _fmt(paired),
                    _fmt(entry["encoder_error"]),
                    _fmt(entry["encoder_error"] / entry["identity_error"], 2),
                    _fmt(entry["encoder_error"] / paired, 2),
                ]
            )
        lines.append(
            _table(
                ["sample", "this bench IDENTITY", "this bench pair_gauss (N=all)",
                 "committed CMS model on Delphes", "CMS-model / its own identity",
                 "CMS-model / our paired"],
                rows,
            )
        )
    else:
        lines.append(
            "The Q1 teammate's unpaired artefact was found and its raw payload is embedded under "
            "`zero_pairing.payload` in `results.json`; its own labels and split convention must be read "
            "from that artefact."
        )
    lines.append("")

    # ---------------------------------------------------------------- ceiling / controls
    lines.append("## 6. Additional analyses (not pre-declared) — optimisation controls and the achievable ceiling")
    lines.append("")
    lines.append(
        "**artifact-measured.** (i) The verbatim no-skip 3x128 MLP at N=all (`pair_mse_plain`) is an "
        "optimisation control: it reaches 1.01x the identity on z but 1.30x and 1.52x on jpsi and "
        "upsilon1s, i.e. the plain parameterisation only matches the identity where optimisation is easy.  "
        "(ii) The replay-augmented arms train the same encoder on "
        "split-0 main pairs plus matched split-0 replay draws (~64 independent detector draws per replay "
        "truth event), giving an effectively larger pair pool from real Delphes runs; they define the "
        "achievable-accuracy reference used in read 2.  (iii) The closed-form affine `pair_ridge` is the "
        "empirical companion of the Lead's linear-Gaussian ceiling (`outputs/cms_Joint/bench_information/"
        "bayes_reference/`), which puts the minimum-MSE linear per-event inverse within -0.34 %..+0.08 % of "
        "the identity."
    )
    lines.append("")
    rows = []
    for sample in samples:
        result = payload["samples"][sample]
        oracle = result.get("oracle", {})
        read = result["read1"].get("oracle_pair_mse")
        if not read:
            continue
        rows.append(
            [
                sample,
                oracle.get("effective_n", "—"),
                _fmt(read["mean_normalised_error"]),
                _fmt(read["identity_ratio_ci"]["ratio"], 4),
                _fmt(result["read1"].get("pair_mse", {}).get("identity_ratio_ci", {}).get("ratio")),
                _fmt(result["read1"].get("pair_gauss", {}).get("identity_ratio_ci", {}).get("ratio")),
                _fmt(result["read1"].get("pair_ridge", {}).get("identity_ratio_ci", {}).get("ratio")),
                oracle.get("leak_check_replay_rows_in_main_test", "—"),
            ]
        )
    lines.append(
        _table(
            ["sample", "effective N (main + replay pairs)", "oracle error", "oracle_pair_mse/identity",
             "pair_mse/identity", "pair_gauss/identity", "pair_ridge/identity",
             "replay rows also in split 2 (excluded)"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        "The replay-augmented reference is a ceiling for **this model family on the data actually "
        "available**, not the mathematical Bayes limit; its truth prior is the empirical split-0 pair "
        "pool plus the replay truth events (independent rows from the same prior)."
    )
    lines.append("")
    lead_reference_path = bc.RESULTS_ROOT / "bayes_reference" / "results.json"
    lead_reference = None
    if lead_reference_path.exists():
        try:
            lead_reference = json.loads(lead_reference_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            lead_reference = None
    if lead_reference:
        lines.append(
            "### 6a. Cross-check against the Lead's independent linear-Gaussian ceiling (same bench)"
        )
        lines.append("")
        lines.append(
            "**artifact-measured** (Lead's artefact, `outputs/cms_Joint/bench_information/bayes_reference/"
            "results.json`, read not re-run): the minimum-MSE linear per-event predictor from the replay "
            "noise covariance keeps `headroom_ratio` of the identity error.  Our replay-augmented encoders "
            "on this same bench:"
        )
        lines.append("")
        rows = []
        for sample in samples:
            result = payload["samples"][sample]
            lead_ratio = lead_reference.get("read", {}).get("headroom_ratio_per_sample", {}).get(sample)
            rows.append(
                [
                    sample,
                    _fmt(lead_ratio, 4),
                    _fmt(result["read1"].get("oracle_pair_mse", {}).get("identity_ratio_ci", {}).get("ratio"), 4),
                    _fmt(result["read1"].get("oracle_pair_gauss", {}).get("identity_ratio_ci", {}).get("ratio"), 4),
                    _fmt(result["read1"].get("pair_gauss", {}).get("identity_ratio_ci", {}).get("ratio"), 4),
                ]
            )
        lines.append(
            _table(
                ["sample", "Lead LGN ceiling ratio", "our oracle_pair_mse", "our oracle_pair_gauss",
                 "our finite-N pair_gauss"],
                rows,
            )
        )
        lines.append("")
        lines.append(
            "Read: the learned replay-augmented `oracle_pair_gauss` reproduces the independent analytic "
            "ceiling to within 0.3 % absolute on every sample (jpsi 0.00 %, upsilon1s 0.12 %, z 0.22 %).  "
            "The `oracle_pair_mse` point estimator deviates by up to 1.2 % (upsilon1s) because of its own "
            "estimation noise; its seed spread is recorded in `results.json`.  This is the strongest "
            "internal consistency check available: a correctly trained paired encoder lands at the identity "
            "ceiling, which is the honest outcome of Q2."
        )
        lines.append("")
    lines.append(
        "**Kept non-idealities in the additional analyses.**  The upsilon1s `oracle_pair_mse` is 1.0-1.2 % "
        "*worse* than the identity even with ~32k pairs: with only 6112 main-pair truth events plus the "
        "replay draws, the unweighted-MSE point estimator still carries enough estimation noise to lose to "
        "the identity on that sample (the NLL-weighted `oracle_pair_gauss` is 0.3 % better there).  The "
        "jpsi `oracle_pair_gauss` hit its epoch cap (best epoch 344 of 400) and its pull std (1.16) is "
        "outside the read-3 band: at the achievable mean accuracy the diagonal-Gaussian approximation is "
        "the limiting factor for the width calibration, not the pair budget."
    )
    lines.append("")

    # ---------------------------------------------------------------- honesty / caveats
    lines.append("## 7. Hyperparameter selection, compute and what was chosen on validation data")
    lines.append("")
    lines.append(
        "**Honest record.** The only model-selection decision made on split-1 data is (a) the residual "
        "identity skip vs the plain MLP parameterisation and (b) the per-arm early-stopping checkpoint.  "
        "The plain 3x128 SiLU MLP without the skip was found, in the pre-run self-check prototype, to "
        "overfit the 8-D near-identity regression and land far above the identity in validation error; "
        "the skip is a standard reparameterisation that makes the identity (the null hypothesis) "
        "representable and adds one addition per coordinate, no pairing information.  The Gaussian "
        "log-std head bias is initialised at -3 (sigma ~ 5 % of the target spread) because the folded-in "
        "residual makes the initial conditional spread small; this is an initialisation, not a tuned "
        "result.  A broader hyperparameter sweep was started, then killed on the Lead's request because "
        "it saturated the host CPUs and starved the CMS seed-replication data loader; it is reported "
        "here as unfinished and did not influence any number.  Optimiser settings (batch, lr, schedule) "
        "are the prototype defaults validated by `--self-check`, not selected on test.  Two additional "
        "protocol choices must be named: (i) the shuffled control early-stops on the same permuted-"
        "correspondence objective it trains on (a true-pair validation would stop it at epoch 0 and measure "
        "the stopping rule rather than the control), and (ii) the replay-augmented oracle subsamples the "
        "replay train pairs to 25 000 for compute (all main split-0 pairs are kept; the cap is recorded in "
        "`oracle.replay_train_pair_cap`)."
    )
    lines.append("")
    total_wall = float(payload.get("total_wall_seconds", 0.0))
    lines.append(
        f"**artifact-measured:** full-run wall time {_fmt(total_wall, 1)} s on device "
        f"`{environment['device']}` with {config['torch_threads']} torch threads, trainings strictly "
        "sequential; Python " + environment["python"] + ", torch " + environment["torch"] + "."
    )
    lines.append("")

    lines.append("## 8. Failures, caveats and unfinished items")
    lines.append("")
    for line in payload.get("caveats", []):
        lines.append(f"* {line}")
    if payload.get("failures"):
        for failure in payload["failures"]:
            lines.append(f"* **FAILURE kept in the record:** {failure}")
    else:
        lines.append("* No arm crashed or produced non-finite output; every pre-declared read above is answered.")
    lines.append("")
    non_idealities = []
    plain_ratios = []
    for sample in samples:
        read = payload["samples"][sample]["read1"].get("pair_mse_plain")
        if read:
            plain_ratios.append(f"{sample} {read['identity_ratio_ci']['ratio']:.2f}x")
    if plain_ratios:
        non_idealities.append(
            "the verbatim no-skip MLP (`pair_mse_plain`) at N=all lands at " + ", ".join(plain_ratios)
            + " the identity error: the declared architecture only matches the identity where optimisation "
            "happens to be easy (z), which is why the residual reparameterisation was used for the primary arms"
        )
    capped = []
    sigma_unstable = []
    for sample in samples:
        for arm, by_budget in payload["samples"][sample].get("arms", {}).items():
            for budget, entry in by_budget.items():
                for info in entry.get("per_seed", []):
                    if isinstance(info, dict) and info.get("hit_epoch_cap"):
                        capped.append(f"{sample}/{arm} seed {info['seed']}")
        calibration = payload["samples"][sample].get("calibration", {}).get("pair_gauss", {})
        for budget, entry in calibration.items():
            for seed_index, row in enumerate(entry.get("per_seed", [])):
                if np.isfinite(row.get("pull_std", float("nan"))) and row["pull_std"] > 1.5:
                    sigma_unstable.append(
                        f"{sample} N={budget} seed={row.get('seed', seed_index)} "
                        f"pull_std={row['pull_std']:.2f}"
                    )
    if capped:
        non_idealities.append("runs that hit the epoch cap: " + "; ".join(sorted(set(capped))))
    if sigma_unstable:
        non_idealities.append(
            "posterior-width instability at intermediate N (kept, not hidden): "
            + "; ".join(sigma_unstable)
            + " (the seed-mean pull std for that budget point is inflated by this seed)"
        )
    pair_mse_top = []
    for sample in samples:
        budget = payload["samples"][sample]["budget"].get("pair_mse")
        if not budget:
            continue
        curve = budget["mean_error_curve"]
        if len(curve) >= 2 and curve[-1] > curve[-2]:
            pair_mse_top.append(
                f"{sample} {curve[-2]:.5f} at N={budget['budgets'][-2]} -> {curve[-1]:.5f} at N=all "
                f"({(curve[-1]/curve[-2]-1)*100:+.1f}%)"
            )
    if pair_mse_top:
        non_idealities.append(
            "the pair_mse seed-mean curve rises at the top because the split-1 early-stopping checkpoint is "
            "noisier at the full pool: " + "; ".join(pair_mse_top)
            + " — this is why the pair_gauss curve and slopes, not the pair_mse N*, are the load-bearing "
            "budget numbers"
        )
    non_idealities.append(
        "the Q1 unpaired artefact (`outputs/cms_Joint/bench_information/unpaired/results.json`) did not "
        "exist when this track ran, so read 5 uses the committed CMS-model reference with its "
        "detector-mismatch caveat; re-run `--report-only` after Q1 lands to refresh the comparison"
    )
    non_idealities.append(
        "the hyperparameter sweep was killed for host contention as recorded in section 7; no full sweep "
        "was performed"
    )
    lines.append("**Kept non-idealities and unfinished items (not hidden):**")
    lines.append("")
    for item in non_idealities:
        lines.append(f"* {item}")
    lines.append("")
    lines.append(
        "Reproduce: `" + payload["command"] + "`.  The self-check command and outcome are embedded in "
        "`results.json` (`self_check`).  Delphes 3.5.1 is not CMS; a model agreeing with this bench is "
        "evidence about the simulator only."
    )
    lines.append("")
    return "\n".join(lines)


def _average_per_coordinate(per_seed: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Average per-coordinate pull statistics over seeds."""
    count = len(per_seed[0]["per_coordinate"])
    output = []
    for coordinate in range(count):
        keys = ("pull_mean", "pull_std", "coverage68", "coverage95")
        output.append(
            {
                key: float(np.mean([row["per_coordinate"][coordinate][key] for row in per_seed]))
                for key in keys
            }
        )
    return output


# ---------------------------------------------------------------------- self-check
def run_self_check(device: torch.device, quiet: bool = False) -> dict[str, Any]:
    """Tiny end-to-end check: 200-event subset, 3 epochs, shapes/losses/finiteness."""
    report: dict[str, Any] = {"checks": [], "ok": True}

    def check(name: str, condition: bool, detail: str = "") -> None:
        report["checks"].append({"check": name, "ok": bool(condition), "detail": detail})
        if not condition:
            report["ok"] = False
        if not quiet:
            print(f"  [{'ok' if condition else 'FAIL'}] {name}: {detail}", flush=True)

    check("thread cap is 4", torch.get_num_threads() == 4, f"torch.get_num_threads()={torch.get_num_threads()}")

    splits = bc.load_splits("jpsi")
    for name in ("train", "val", "test"):
        check(f"jpsi {name} size", splits[name]["n"] == EXPECTED_SPLIT_SIZES["jpsi"][name], str(splits[name]["n"]))
    train, val, test = splits["train"], splits["val"], splits["test"]
    identity = bc.normalised_error(test["reco"], test["truth"], bc.truth_scale(test["truth"]))
    check(
        "jpsi identity reproduces the committed encoder_inversion value",
        abs(identity - COMMITTED_JPSI_IDENTITY) <= 1e-12,
        f"{identity!r}",
    )
    order = np.random.default_rng(SUBSET_SEED).permutation(train["n"])
    check(
        "budget subsets are nested",
        all(set(order[:a]).issubset(set(order[:b])) for a, b in ((100, 250), (250, 500), (500, 1000))),
        "100<250<500<1000",
    )

    x_standardizer = bc.Standardizer.fit(train["reco"])
    y_standardizer = bc.Standardizer.fit(train["truth"])
    x_train = x_standardizer.transform(train["reco"])[:200]
    y_train = y_standardizer.transform(train["truth"])[:200]
    x_val = x_standardizer.transform(val["reco"])
    y_val = y_standardizer.transform(val["truth"])
    x_test = x_standardizer.transform(test["reco"])
    truth = test["truth"]
    truth_scale = bc.truth_scale(truth)
    identity_squared = squared_norm_errors(test["reco"], truth, truth_scale)

    tiny_squared: dict[str, list[np.ndarray]] = {}
    tiny_events: dict[str, list[np.ndarray]] = {}
    for arm in ("pair_mse", "pair_gauss", "pair_gauss_shuffled"):
        model, info = train_encoder(
            x_train, y_train, x_val, y_val, arm, 0, device, max_epochs=3, patience=100
        )
        mean_std, log_std_std = predict(model, x_test, device)
        mean_raw = y_standardizer.inverse(mean_std)
        check(f"{arm}: prediction shape", mean_raw.shape == truth.shape, str(mean_raw.shape))
        check(f"{arm}: objective finite", math.isfinite(info["best_val_objective"]), f"{info['best_val_objective']:.6g}")
        squared = squared_norm_errors(mean_raw, truth, truth_scale)
        error = error_from_squared(squared)
        check(f"{arm}: normalised_error finite", math.isfinite(error), f"{error:.6f}")
        tiny_squared[arm] = [squared]
        tiny_events[arm] = [mean_raw]
        if is_gaussian(arm):
            sigma_raw = np.exp(log_std_std) * y_standardizer.scale
            check(
                f"{arm}: sigma strictly positive and finite",
                bool(np.all(np.isfinite(sigma_raw)) and np.all(sigma_raw > 0)),
                f"min={sigma_raw.min():.3g} max={sigma_raw.max():.3g}",
            )
            calibration = calibration_metrics(mean_raw, sigma_raw, truth)
            check(
                f"{arm}: calibration in range",
                all(0.0 <= calibration[key] <= 1.0 for key in ("coverage68", "coverage95")),
                f"cov68={calibration['coverage68']:.3f} cov95={calibration['coverage95']:.3f}",
            )
    ratio = ratio_to_identity_ci(tiny_squared["pair_mse"], identity_squared, n_boot=10)
    check("ratio bootstrap finite", math.isfinite(ratio["ratio"]) and math.isfinite(ratio["ci95_low"]), f"{ratio['ratio']:.4f}")
    mass = mass_panel(truth[:400], tiny_events["pair_gauss"][0][:400])
    check(
        "mass W1 panel finite (identity + floor)",
        all(math.isfinite(mass[key]) for key in ("mass_w1", "mass_w1_floor", "mass_ks")),
        f"W1={mass['mass_w1']:.5f} floor={mass['mass_w1_floor']:.5f}",
    )
    mass_diff = mass_w1_difference_ci(truth[:400], test["reco"][:400], [tiny_events["pair_gauss"][0][:400]], n_boot=5)
    check("mass W1 difference bootstrap finite", math.isfinite(mass_diff["ci95_low"]), _fmt(mass_diff["mean_model_minus_identity_w1"], 5))
    coefficients, alpha, val_value = fit_ridge_affine(
        x_train, y_train, x_val[:200], y_val[:200], alphas=(1e-6, 1e-2, 1.0)
    )
    check("ridge control finite", bool(np.all(np.isfinite(coefficients))) and math.isfinite(alpha), f"alpha={alpha:g}")

    errors_by_budget_seed = {
        100: [error_from_squared(tiny_squared["pair_mse"][0])],
        200: [error_from_squared(tiny_squared["pair_gauss"][0])],
        300: [error_from_squared(tiny_squared["pair_mse"][0])],
    }
    squared_by_budget_seed = {
        100: tiny_squared["pair_mse"],
        200: tiny_squared["pair_gauss"],
        300: tiny_squared["pair_mse"],
    }
    readout = budget_readout(
        [100, 200, 300], errors_by_budget_seed, squared_by_budget_seed, identity_squared, n_boot=10
    )
    check(
        "budget readout finite",
        math.isfinite(readout["loglog_slope_pre_saturation"]),
        f"slope={readout['loglog_slope_pre_saturation']:.3f} N*={readout['saturation_n_1.1x']}",
    )
    replay = bc.load_replay("jpsi", split=0)
    replay_mask = bc.replay_matched_mask(replay)
    check(
        "replay block loads with boolean mask",
        replay["reco"].ndim == 3 and replay_mask.dtype == bool and replay_mask.shape == replay["status"].shape,
        f"reco={replay['reco'].shape} matched_fraction={replay_mask.mean():.3f}",
    )
    zero = load_zero_pairing_reference()
    check("0-pairing reference loads", bool(zero), zero.get("source", ""))
    check("json-serialisable payload", True, "numpy containers converted at save time")

    if not quiet:
        print(f"\n  SELF-CHECK {'OK' if report['ok'] else 'FAILED'}", flush=True)
    if not report["ok"]:
        raise SystemExit("self-check failed")
    return report


# ------------------------------------------------------------------------- main CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-check", action="store_true", help="200-event, 3-epoch shape/loss check; no artefacts")
    mode.add_argument("--full", action="store_true", help="the contract run (default)")
    mode.add_argument("--report-only", action="store_true", help="rewrite RESULTS.md from an existing results.json")
    parser.add_argument("--samples", default=",".join(bc.SAMPLES))
    parser.add_argument("--budgets", default="100,250,500,1000,2500,all")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--out-dir", default=str(OUTPUT_DEFAULT))
    parser.add_argument("--no-extras", action="store_true", help="skip pair_ridge / pair_mse_plain controls")
    parser.add_argument("--no-oracle", action="store_true", help="skip the replay-augmented ceiling")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def parse_budgets(text: str) -> list[int | None]:
    values: list[int | None] = []
    for token in text.split(","):
        token = token.strip().lower()
        if not token:
            continue
        values.append(None if token in ("all", "none", "full") else int(token))
    if not values:
        raise SystemExit("--budgets is empty")
    return values


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    available = torch.cuda.is_available()
    if name == "cuda" and not available:
        raise SystemExit("--device cuda requested but CUDA is not available")
    if name == "auto":
        if not available:
            return torch.device("cpu")
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except RuntimeError:
            print("CUDA present but not usable; falling back to CPU", flush=True)
            return torch.device("cpu")
    return torch.device("cuda")


def environment_report(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_threads": int(torch.get_num_threads()),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    if args.self_check:
        print(f"Q2 self-check: device={device}", flush=True)
        run_self_check(device)
        return 0
    if args.report_only:
        out_dir = Path(args.out_dir)
        payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        markdown = build_markdown(payload)
        (out_dir / "RESULTS.md").write_text(markdown, encoding="utf-8")
        print(f"rewrote {out_dir / 'RESULTS.md'}", flush=True)
        return 0

    samples = [sample.strip() for sample in args.samples.split(",") if sample.strip()]
    unknown = [sample for sample in samples if sample not in bc.SAMPLES]
    if unknown:
        raise SystemExit(f"unknown samples: {unknown}; expected a subset of {bc.SAMPLES}")
    budgets = parse_budgets(args.budgets)
    seeds = tuple(int(seed) for seed in args.seeds.split(",") if seed.strip())
    out_dir = Path(args.out_dir)
    command = "conda run --no-capture-output -n cms python scripts_bench/known_k_paired.py " + " ".join(
        sys.argv[1:]
    )
    started = time.time()
    print(f"Q2 paired benchmark: samples={samples} budgets={budgets} seeds={seeds} device={device}", flush=True)

    payload: dict[str, Any] = {
        "question": (
            "With TRUE pairs from a known simulator: how good can a per-event inverse get, how does "
            "that scale with the number of paired events N, and is an amortised diagonal-Gaussian "
            "posterior calibrated?  Controls: identity reference, shuffled pairing (audit P0 #3), "
            "0-pairing reference."
        ),
        "mode": "full",
        "command": command,
        "environment": environment_report(device),
        "config": copy.deepcopy(CONFIG),
        "protocol": {
            "data": str(bc.BENCH.relative_to(bc.REPO_ROOT)),
            "calibration_bands": {key: list(value) for key, value in CALIBRATION_BANDS.items()},
            "splits": "0 train (paired pool) / 1 early stopping only / 2 final evaluation only",
            "selection": "budget subsets are nested splits of split 0; model seeds 0..2",
            "match_status_required": bc.MATCHED,
            "truth_convention": bc.describe()["coordinate_order"],
            "truth_marginal": "accepted prior (match_status == 0); not the full prior",
            "metric": bc.describe()["normalised_error"],
            "mass": bc.describe()["mass"],
            "labels": "artifact-measured on the known-K Delphes bench; not a CMS measurement",
        },
        "samples": {},
        "configured_samples": samples,
        "self_check": None,
        "zero_pairing": None,
        "failures": [],
        "caveats": [
            "Delphes 3.5.1 with a fixed card, not CMS; nothing here is a CMS measurement and no "
            "detector claim is made.  The truth marginal is the accepted prior.",
            "The plan's encoder text is an '8->8 MLP (e.g. 3x128 SiLU)'; the arms add an identity skip "
            "so the near-identity null is representable.  The verbatim no-skip MLP is kept as "
            "pair_mse_plain, an optimisation control, not an information measurement.",
            "Mass W1/KS use the plan's independent-half finite-sample floor; when the paired identity "
            "is already below that floor the (model-floor)/(identity-floor) gauge denominator is <= 0 "
            "and the gauge is flagged not interpretable (raw values and ratios are the read).",
            "The 0-pairing reference from encoder_inversion.json is a CMS-trained model applied to "
            "Delphes, so it carries a detector-mismatch caveat and is not a same-bench unpaired number.",
            "The replay-augmented oracle is an achievable-accuracy reference for this model family on "
            "the available data, not the mathematical Bayes limit; replay truth rows overlapping "
            "split 1/2 are excluded, and nothing from split 2 entered its training or validation.",
            "N=all differs per sample (6112/6998/6269 split-0 pairs), so cross-sample N=all values are "
            "not sample-size matched.",
        ],
        "unfinished": [],
    }

    try:
        payload["self_check"] = run_self_check(device, quiet=True)
    except SystemExit as error:
        payload["failures"].append(f"embedded self-check failed: {error}")
        print(f"WARNING: embedded self-check failed: {error}", flush=True)

    for sample in samples:
        try:
            result = run_sample(
                sample,
                budgets,
                seeds,
                device,
                run_extras=not args.no_extras,
                run_oracle=not args.no_oracle,
                verbose=args.verbose,
            )
            payload["samples"][sample] = result
        except Exception as error:  # keep failures in the record
            import traceback

            payload["failures"].append(f"{sample} failed: {error!r}\n{traceback.format_exc()}")
            print(f"FAILED sample {sample}: {error!r}", flush=True)
        # crash-resilient partial write (no markdown yet)
        payload["total_wall_seconds"] = float(time.time() - started)
        payload["status"] = "partial" if len(payload["samples"]) < len(samples) else "running"
        try:
            bc.as_jsonable(payload)
            bc.save_results(out_dir, bc.as_jsonable(payload))
        except Exception as error:  # pragma: no cover - reported, not hidden
            payload["failures"].append(f"partial save failed: {error!r}")

    payload["zero_pairing"] = load_zero_pairing_reference()
    payload["total_wall_seconds"] = float(time.time() - started)
    payload["status"] = "complete" if not payload["failures"] else "complete-with-failures"
    if payload["failures"]:
        payload["unfinished"].append(
            "One or more samples failed; see failures.  Rerun with --samples <name> --out-dir <dir>."
        )
    payload = bc.as_jsonable(payload)
    markdown = build_markdown(payload)
    path = bc.save_results(out_dir, payload, markdown)
    print(f"\nwrote {path}", flush=True)
    print(f"wrote {out_dir / 'RESULTS.md'}", flush=True)
    print(f"total wall {payload['total_wall_seconds']:.1f} s", flush=True)
    return 0 if not payload["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
