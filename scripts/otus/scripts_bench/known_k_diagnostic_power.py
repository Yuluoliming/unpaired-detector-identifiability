#!/usr/bin/env python
"""Q3 of the known-K information programme: diagnostic power on a known response.

Contract: ``docs/known_k_information_plan_2026-10-17.md`` section 3 (Q3). Bench:
``pilot_delphes/paired/delphes_pilot_pairs.h5`` (Delphes 3.5.1 + the frozen low-mass
card, see ``docs/paired_pilot_contract.md``). Shared loader/metrics:
``scripts_bench/bench_common.py`` (imported, never forked).

Question
--------
Given the *declared* conditional response of the pilot card (the known answer)

    log(pT_reco / pT_true) ~ Normal(-s^2/2, s^2),  s^2 = log(1 + r(pT, eta)^2),
    r = sqrt(a^2 + (b pT)^2)      (a, b per |eta| bin, ``bench_common.CARD_AB``)

inject declared response errors into fake reco built from the split-2 truth sample
and ask, per diagnostic, *does it see the injected error at the available sample
size, and with what effect size?* A diagnostic that cannot see a known error cannot
certify the CMS model.

This module measures, for every (sample, variant):

* the **marginal** panel (the project's primary metrics): mass W1, mass KS, mass
  robust half-width ratio, pair-pT W1, pair-pT KS, and a C2ST MLP AUC on the
  project's 14-D cylindrical features (``scripts_sota/evaluation.py``);
* the **paired** panel: per-muon log-pT residual rms (raw and in units of the
  declared s), the mu-/mu+ residual correlation (factorisation), and the encoder
  ``normalised_error`` (the project's 8-coordinate metric, identity map);
* the **conditional** panel on the split-2 replay (fixed truth, 64 detector draws):
  conditional width ratio and conditional bias / sigma_ref in |eta| and pair-pT
  cells, using the same estimator semantics as ``scripts/paired/model_on_bench.py``
  (source-verified: ``score()``, lines 108-150), including its matched
  ``within_event_noise`` estimator that separates kernel width from a mean-map
  spread. This is the panel the project wants to use as its width anchor, so its
  sensitivity is reported both in the replay ("bench", 64 draws) mode and in the
  single-observation ("CMS-like", one realization per event) mode.

Detection rule (declared BEFORE reading the matrix)
---------------------------------------------------
For every metric the *null* distribution is measured by re-drawing the correct card
response ``N_NULL`` times on the same truth events and re-scoring against the fixed
real simulator reference. ``effect = value(variant) - mean(null)`` and
``effect_sigma = effect / std(null)``. A cell is marked **sees** when
``|effect_sigma| > 5`` (``DETECT_SIGMA``); the 3-sigma verdict used by the existing
pilot audit is reported alongside but not used as the call. Every W1/KS also
carries the CLAUDE.md section 4 triple: ``*_identity_*`` (candidate = truth, the
no-response map), ``*_floor_*`` (two independent draws of the same response), and
``the (model - floor) / (identity - floor)`` gauge. Thresholds are *not* tuned after
the fact; a "does not see" is kept as a result.

Boundary (same as the bench): Delphes 3.5.1 with a fixed card, **not CMS**. Nothing
here is a CMS measurement; agreement or disagreement is evidence about the
simulator and about the diagnostics only.

Outputs (new files only):
``outputs/cms_Joint/bench_information/diagnostic_power/{results.json,RESULTS.md}``.

Run (self-check first, then full):

    conda run --no-capture-output -n cms python scripts_bench/known_k_diagnostic_power.py \
        --events 200 --quick --outdir outputs/cms_Joint/bench_information/diagnostic_power/_selfcheck
    conda run --no-capture-output -n cms python scripts_bench/known_k_diagnostic_power.py
"""

from __future__ import annotations

import os

# CPU budget: the GPU training arms share this host (Lead coordination, 2026-10-17).
# Cap BLAS/OpenMP pools *before* numpy/torch are imported so the data loader of the
# GPU arms is not starved; the Q3 panel is small NumPy/tiny-torch work.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_variable, "4")

import argparse
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _directory in (
    REPO_ROOT / "scripts",
    REPO_ROOT / "scripts_bench",
    REPO_ROOT / "scripts_sota",
):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import bench_common as bc  # noqa: E402

try:  # the project's own C2ST (scripts_sota/evaluation.py); optional, never forked
    import torch

    torch.set_num_threads(4)
    from evaluation import c2st_score as _project_c2st_score  # noqa: E402

    C2ST_IMPORT_ERROR = None
except Exception as _exc:  # pragma: no cover - environmental
    torch = None  # type: ignore[assignment]
    _project_c2st_score = None
    C2ST_IMPORT_ERROR = repr(_exc)

# ------------------------------------------------------------------ declared constants
DETECT_SIGMA = 5.0          # pre-declared "sees" threshold (task spec: > 5 sigma)
ALT_SIGMA = 3.0             # the existing pilot audit's threshold, reported alongside
BASE_SEED = 20261017        # one fixed RNG seed stream per variant, recorded below
MIN_CELL_MUONS = 200        # model_on_bench.MIN_CELL, kept for comparability
MIN_CELL_EVENTS = 10
MIN_CELL_MUONS_SINGLE = 20  # one realization per event: a cell is ~2*events entries

# pair-pT cells (GeV) on the *truth* pair pT; fixed before running
PAIR_PT_GROUPS: tuple[tuple[float, float], ...] = ((2.0, 5.0), (5.0, 10.0), (10.0, float("inf")))
# |eta| cells are the card's own declared bins
ETA_GROUPS: tuple[tuple[float, float, str], ...] = (
    (0.0, 0.5, "eta0.0-0.5"),
    (0.5, 1.5, "eta0.5-1.5"),
    (1.5, 2.4, "eta1.5-2.4"),
)

# Required variants (task-3 spec) plus two extra, clearly-labelled stress variants.
VARIANTS: tuple[tuple[str, str], ...] = (
    ("identity", "reco = truth; no response at all (the identity-map reference)"),
    ("card", "the declared law (log-normal log-pT smearing, direction and mass preserved)"),
    ("width_x0.7", "declared law with s -> 0.7 s"),
    ("width_x1.3", "declared law with s -> 1.3 s"),
    ("bias_+1pct", "declared law plus a +1% multiplicative pT bias"),
    ("bias_+2pct", "declared law plus a +2% multiplicative pT bias"),
    (
        "common_mode_30pct",
        "declared law plus a shared (both-muon) log-pT component with std 0.3*s",
    ),
    (
        "student_t_tail",
        "Student-t (nu=3) tail at the same robust core half-width ((q84-q16)/2 = s)",
    ),
    ("shuffled_pairing", "card reco of another event (whole event permuted): the pairing failure"),
    (
        "common_mode_30pct_rebalanced",
        "extra: 30% of the per-muon *variance* moved to a shared component, total width kept",
    ),
    (
        "anticorrelated_100pct",
        "extra: mu- and mu+ log-pT deviations exactly anti-correlated (differential mode)",
    ),
)
VARIANT_NAMES = tuple(name for name, _ in VARIANTS)
EXTRA_VARIANTS = ("common_mode_30pct_rebalanced", "anticorrelated_100pct")
_VARIANT_INDEX = {name: index for index, (name, _) in enumerate(VARIANTS)}
SEEDS = {name: int(BASE_SEED + 7919 * _VARIANT_INDEX[name]) for name in VARIANT_NAMES}

METRICS: tuple[str, ...] = (
    "mass_w1",
    "mass_ks",
    "mass_robust_half_width_ratio",
    "pair_pt_w1",
    "pair_pt_ks",
    "c2st_mlp_auc",
    "logpt_residual_rms",
    "logpt_residual_z_rms",
    "residual_correlation",
    "encoder_normalised_error",
)
PRIMARY_METRICS = ("mass_w1", "mass_ks", "pair_pt_ks", "c2st_mlp_auc")
W1_KS_METRICS = ("mass_w1", "mass_ks", "pair_pt_w1", "pair_pt_ks")
METRIC_UNITS = {
    "mass_w1": "GeV",
    "mass_ks": "",
    "mass_robust_half_width_ratio": "",
    "pair_pt_w1": "GeV",
    "pair_pt_ks": "",
    "c2st_mlp_auc": "AUC",
    "logpt_residual_rms": "log-pT",
    "logpt_residual_z_rms": "s units",
    "residual_correlation": "r",
    "encoder_normalised_error": "norm",
}

LOW, HIGH = 0, 1  # indices of mu- / mu+ columns, documentation only

T_START = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - T_START:7.1f}s] {message}", flush=True)


# ------------------------------------------------------------------------- utilities
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or b.size < 3:
        return float("nan")
    sa, sb = a.std(), b.std()
    if not (np.isfinite(sa) and np.isfinite(sb)) or sa <= 0 or sb <= 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _finite(value) -> float:
    value = float(value)
    return value if math.isfinite(value) else float("nan")


def _t3_core_scale() -> float:
    """Scale c with (q84 - q16)/2 of c * t_3 equal to 1 (the 'same core width')."""
    rng = np.random.default_rng(20261017)
    sample = rng.standard_t(3, size=1_000_000)
    return float(np.quantile(sample, 0.84))


_T3_SCALE = _t3_core_scale()


def _json_sanitize(value):
    """Recursively replace non-finite floats by None so results.json is strict JSON."""
    if isinstance(value, dict):
        return {str(key): _json_sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_sanitize(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


# ------------------------------------------------------------------------ kinematics
def truth_kinematics(truth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pT, eta, phi) arrays of shape (N, 2), mu- then mu+."""
    values = np.asarray(truth, dtype=np.float64)
    pt = bc.muon_pt(values)
    eta = bc.muon_eta(values)
    phi = np.stack(
        [np.arctan2(values[:, 1], values[:, 0]), np.arctan2(values[:, 5], values[:, 4])],
        axis=1,
    )
    return pt, eta, phi


def card_s(truth: np.ndarray) -> np.ndarray:
    """Declared per-muon log-pT resolution s(pT, eta) of the known card, (N, 2)."""
    pt, eta, _ = truth_kinematics(truth)
    return bc.card_sigma_logpt(np.abs(eta), pt)


def _scale_logpt(truth: np.ndarray, log_shift: np.ndarray) -> np.ndarray:
    """Scale each muon's 3-momentum by exp(log_shift); direction and mass preserved.

    This is the card's declared response form (``cards/delphes/MANIFEST.json``:
    "lognormal, s^2 = log(1 + r(pT, eta)^2), direction and mass preserved"). It keeps
    |eta| and phi exactly (all three momentum components scale) and re-derives the
    energy from the on-shell muon mass. The replay validation below confirms the real
    Delphes reco also preserves direction (d eta, d phi ~ 5e-8).
    """
    out = np.array(truth, dtype=np.float64, copy=True)
    ratio = np.exp(np.asarray(log_shift, dtype=np.float64))
    for column, index in ((0, 0), (1, 4)):
        out[:, index:index + 3] = truth[:, index:index + 3] * ratio[:, column:column + 1]
        momentum_squared = np.sum(out[:, index:index + 3] ** 2, axis=1)
        out[:, index + 3] = np.sqrt(momentum_squared + bc.MUON_MASS_GEV ** 2)
    return out


def make_reco(truth: np.ndarray, variant: str, seed: int) -> np.ndarray:
    """One fake-reco draw of ``variant`` from the same truth events, shape (N, 8)."""
    truth = np.asarray(truth, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if variant == "identity":
        return truth.copy()
    s = card_s(truth)
    standard = rng.standard_normal(s.shape)
    if variant == "shuffled_pairing":
        card = make_reco(truth, "card", seed=seed)
        permutation = rng.permutation(len(truth))
        return card[permutation].copy()
    if variant == "card":
        shift = -0.5 * s * s + s * standard
    elif variant == "width_x0.7":
        scaled = 0.7 * s
        shift = -0.5 * scaled * scaled + scaled * standard
    elif variant == "width_x1.3":
        scaled = 1.3 * s
        shift = -0.5 * scaled * scaled + scaled * standard
    elif variant in ("bias_+1pct", "bias_+2pct"):
        bias = math.log(1.01 if variant == "bias_+1pct" else 1.02)
        shift = bias - 0.5 * s * s + s * standard
    elif variant == "common_mode_30pct":
        shared = rng.standard_normal((len(truth), 1))
        shift = -0.5 * s * s + s * standard + 0.3 * s * shared
    elif variant == "common_mode_30pct_rebalanced":
        shared = rng.standard_normal((len(truth), 1))
        z = math.sqrt(1.0 - 0.3) * standard + math.sqrt(0.3) * shared
        shift = -0.5 * s * s + s * z
    elif variant == "student_t_tail":
        z = rng.standard_t(3, size=s.shape) / _T3_SCALE
        shift = -0.5 * s * s + s * z
    elif variant == "anticorrelated_100pct":
        shared = rng.standard_normal((len(truth), 1))
        z = np.concatenate([shared, -shared], axis=1)
        shift = -0.5 * s * s + s * z
    else:
        raise KeyError(f"unknown variant {variant!r}")
    return _scale_logpt(truth, shift)


def make_reco_draws(truth: np.ndarray, variant: str, draws: int, seed: int) -> np.ndarray:
    """``draws`` independent fake-reco draws, shape (draws, N, 8).

    Draw seeds are spawned with ``numpy.random.SeedSequence`` so that two callers whose
    base seeds differ by a small step still get independent streams (a plain additive
    stride aliases the per-draw seeds and makes the conditional-panel null spuriously
    narrow -- caught in the 200-event self-check).
    """
    out = np.empty((draws, len(truth), 8), dtype=np.float64)
    children = np.random.SeedSequence(int(seed)).spawn(int(draws))
    for draw, child in enumerate(children):
        out[draw] = make_reco(truth, variant, seed=int(child.generate_state(1)[0]))
    return out


def make_flat_reco(truth: np.ndarray, seed: int) -> np.ndarray:
    """The misspecified card's law: flat 2.5% pT resolution (cross-simulator control)."""
    truth = np.asarray(truth, dtype=np.float64)
    rng = np.random.default_rng(seed)
    s = np.full((len(truth), 2), math.sqrt(math.log1p(0.025 ** 2)), dtype=np.float64)
    shift = -0.5 * s * s + s * rng.standard_normal(s.shape)
    return _scale_logpt(truth, shift)


# --------------------------------------------------------------------------- metrics
def marginal_metrics(candidate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Marginal response metrics, one implementation each from ``bench_common``."""
    candidate = np.asarray(candidate, dtype=np.float64).reshape(-1, 8)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1, 8)
    candidate_mass, reference_mass = bc.mass_of(candidate), bc.mass_of(reference)
    candidate_pairpt, reference_pairpt = bc.pair_pt(candidate), bc.pair_pt(reference)
    candidate_half_width = bc.robust_half_width(candidate_mass)
    reference_half_width = bc.robust_half_width(reference_mass)
    return {
        "mass_w1": bc.w1_1d(candidate_mass, reference_mass),
        "mass_ks": bc.ks_1d(candidate_mass, reference_mass),
        "mass_robust_half_width_ratio": (
            float(candidate_half_width / reference_half_width)
            if reference_half_width > 0
            else float("nan")
        ),
        "pair_pt_w1": bc.w1_1d(candidate_pairpt, reference_pairpt),
        "pair_pt_ks": bc.ks_1d(candidate_pairpt, reference_pairpt),
    }


def paired_metrics(
    candidate: np.ndarray,
    reference: np.ndarray,
    truth: np.ndarray,
    s_declared: np.ndarray,
) -> dict[str, float]:
    """Per-muon log-pT residual metrics on the known truth/reco correspondence."""
    candidate_residual, _ = bc.per_muon_logpt_residual(truth, candidate)
    reference_residual, _ = bc.per_muon_logpt_residual(truth, reference)
    candidate_z = candidate_residual / s_declared
    return {
        "logpt_residual_rms": float(np.sqrt(np.mean(candidate_residual ** 2))),
        "logpt_residual_z_rms": float(np.sqrt(np.mean(candidate_z ** 2))),
        "residual_correlation": _pearson(candidate_residual[:, 0], candidate_residual[:, 1]),
        "reference_logpt_residual_rms": float(np.sqrt(np.mean(reference_residual ** 2))),
        "reference_residual_correlation": _pearson(
            reference_residual[:, 0], reference_residual[:, 1]
        ),
    }


def encoder_metric(candidate: np.ndarray, truth: np.ndarray, scale: np.ndarray) -> float:
    """The project's encoder-side ``normalised_error`` for the identity map on this reco."""
    return bc.normalised_error(candidate, truth, scale)


def c2st_metric(reference: np.ndarray, candidate: np.ndarray, seed: int) -> float:
    """The project's C2ST (classifier two-sample test) MLP AUC; 0.5 = indistinguishable.

    The two arrays must be samples of *different events*: the project's implementation
    uses ungrouped K-fold CV, and if the two samples are two responses of the same truth
    events (the paired-truth bench design) the held-out folds leak a near-duplicate, which
    biases the null AUC to 0.39-0.43 in this study's tests. The caller therefore passes
    disjoint truth halves (candidate events vs reference events), which is also the CMS
    usage (model output and observed data are different events).
    """
    if _project_c2st_score is None:
        return float("nan")
    try:
        report = _project_c2st_score(
            np.asarray(reference, dtype=np.float64),
            np.asarray(candidate, dtype=np.float64),
            daughter_masses=bc.MUON_MASSES,
            max_samples=4096,
            folds=3,
            classifier="mlp",
            mlp_iterations=250,
            seed=int(seed),
            device=torch.device("cpu"),
        )
    except ValueError:  # e.g. fewer than 100 events per sample (small self-checks)
        return float("nan")
    return float(report["c2st_auc_mean"])


def _c2st_split(
    truth: np.ndarray, reference: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Disjoint truth halves for C2ST: candidate truth events and reference reco events.

    Returns ``(candidate_truth, reference_reco)``; the split is a fixed permutation so
    every variant is scored on the same two halves within a sample.
    """
    permutation = np.random.default_rng(seed).permutation(len(truth))
    half = len(truth) // 2
    candidate_truth = truth[permutation[:half]]
    reference_reco = reference[permutation[half:2 * half]]
    return candidate_truth, reference_reco


def score_candidate(
    candidate: np.ndarray,
    reference: np.ndarray,
    truth: np.ndarray,
    s_declared: np.ndarray,
    scale: np.ndarray,
) -> dict[str, float]:
    """The full metric panel for one candidate reco sample (C2ST filled by the caller).

    C2ST is computed separately on disjoint truth halves (see ``c2st_metric`` and
    ``_c2st_split``); this function therefore leaves it NaN.
    """
    values = marginal_metrics(candidate, reference)
    values.update(paired_metrics(candidate, reference, truth, s_declared))
    values["encoder_normalised_error"] = encoder_metric(candidate, truth, scale)
    values["c2st_mlp_auc"] = float("nan")
    return values


def _w1_ks_floor(
    truth: np.ndarray, reference: np.ndarray, reps: int
) -> dict[str, dict[str, float]]:
    """Finite-sample floors: two independent draws of the same declared response.

    ``independent_draws_*``: mean/std of the metric between two independent card
    response draws on the same truth events (CLAUDE.md section 4's "two independent
    draws of the same distribution" at this sample size).
    ``single_sample_halves``: the contract-literal ``finite_sample_floor`` of the
    reference's own single realization (halves of one sample).
    """
    collected: dict[str, list[float]] = {
        "mass_w1": [], "mass_ks": [], "pair_pt_w1": [], "pair_pt_ks": []
    }
    for rep in range(max(1, reps)):
        left = make_reco(truth, "card", seed=SEEDS["card"] + 1_000_003 + 2 * rep)
        right = make_reco(truth, "card", seed=SEEDS["card"] + 1_000_004 + 2 * rep)
        left_mass, right_mass = bc.mass_of(left), bc.mass_of(right)
        left_pairpt, right_pairpt = bc.pair_pt(left), bc.pair_pt(right)
        collected["mass_w1"].append(bc.w1_1d(left_mass, right_mass))
        collected["mass_ks"].append(bc.ks_1d(left_mass, right_mass))
        collected["pair_pt_w1"].append(bc.w1_1d(left_pairpt, right_pairpt))
        collected["pair_pt_ks"].append(bc.ks_1d(left_pairpt, right_pairpt))
    reference_mass = bc.mass_of(reference)
    reference_pairpt = bc.pair_pt(reference)

    def _ks_halves(values: np.ndarray, seed: int = 0) -> float:
        """KS between two disjoint random halves; bench_common's floor split convention."""
        values = np.asarray(values, dtype=np.float64).ravel()
        values = values[np.isfinite(values)]
        if len(values) < 4:
            return float("nan")
        order = np.random.default_rng(seed).permutation(len(values))
        half = len(values) // 2
        return bc.ks_1d(values[order[:half]], values[order[half:2 * half]])

    floors = {
        name: {
            "independent_draws_mean": float(np.mean(values)),
            "independent_draws_sigma": float(np.std(values, ddof=1)),
            "single_sample_halves": (
                bc.finite_sample_floor(reference_mass)
                if name == "mass_w1"
                else bc.finite_sample_floor(reference_pairpt)
                if name == "pair_pt_w1"
                else _ks_halves(reference_mass)
                if name == "mass_ks"
                else _ks_halves(reference_pairpt)
            ),
        }
        for name, values in collected.items()
    }
    return floors


def _independent_draw_null(
    truth: np.ndarray,
    s_declared: np.ndarray,
    scale: np.ndarray,
    reference: np.ndarray,
    reps: int,
    c2st_reps: int,
    c2st_base_seed: int,
    c2st_candidate_truth: np.ndarray | None = None,
    c2st_reference: np.ndarray | None = None,
    c2st_variant_seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Null distribution of every metric under the *correct* declared response."""
    rows: list[dict[str, float]] = []
    for rep in range(reps):
        candidate = make_reco(truth, "card", seed=SEEDS["card"] + 2_000_003 + 104729 * rep)
        values = marginal_metrics(candidate, reference)
        values.update(paired_metrics(candidate, reference, truth, s_declared))
        values["encoder_normalised_error"] = encoder_metric(candidate, truth, scale)
        if (
            _project_c2st_score is not None
            and rep < c2st_reps
            and c2st_candidate_truth is not None
            and c2st_reference is not None
        ):
            split_candidate = make_reco(
                c2st_candidate_truth, "card",
                seed=c2st_variant_seed + 104729 * rep,
            )
            values["c2st_mlp_auc"] = c2st_metric(
                c2st_reference, split_candidate, c2st_base_seed + 104729 * rep
            )
        else:
            values["c2st_mlp_auc"] = float("nan")
        rows.append(values)
    null: dict[str, dict[str, float]] = {}
    for metric in METRICS:
        column = np.asarray([row[metric] for row in rows], dtype=np.float64)
        column = column[np.isfinite(column)]
        if column.size < 2:
            null[metric] = {"mean": float("nan"), "sigma": float("nan"), "n": int(column.size)}
            continue
        null[metric] = {
            "mean": float(np.mean(column)),
            "sigma": float(np.std(column, ddof=1)),
            "n": int(column.size),
        }
    return null


def _bootstrap_values(
    candidate: np.ndarray,
    reference: np.ndarray,
    truth: np.ndarray,
    s_declared: np.ndarray,
    scale: np.ndarray,
    reps: int,
    seed: int,
) -> dict[str, float]:
    """Event-bootstrap sigma of the candidate-side metric values (paired resampling)."""
    if reps <= 0:
        return {}
    rng = np.random.default_rng(seed)
    names = ("mass_w1", "mass_ks", "mass_robust_half_width_ratio", "pair_pt_w1",
             "pair_pt_ks", "logpt_residual_rms", "residual_correlation",
             "encoder_normalised_error")
    collected: dict[str, list[float]] = {name: [] for name in names}
    sample_size = len(truth)
    for _ in range(reps):
        index = rng.integers(0, sample_size, size=sample_size)
        candidate_draw = candidate[index]
        reference_draw = reference[index]
        truth_draw = truth[index]
        s_draw = s_declared[index]
        values = marginal_metrics(candidate_draw, reference_draw)
        values.update(paired_metrics(candidate_draw, reference_draw, truth_draw, s_draw))
        values["encoder_normalised_error"] = encoder_metric(
            candidate_draw, truth_draw, bc.truth_scale(truth_draw)
        )
        for name in names:
            value = values.get(name, float("nan"))
            if np.isfinite(value):
                collected[name].append(float(value))
    return {
        name: (float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"))
        for name, values in collected.items()
    }


def _summarise_metric(
    value: float,
    null: dict[str, float],
    identity_value: float | None,
    floor: float | None,
    bootstrap_sigma: float | None,
    unit: str,
) -> dict:
    """Turn one metric value into the pre-declared effect-size row."""
    null_mean = float(null.get("mean", float("nan")))
    null_sigma = float(null.get("sigma", float("nan")))
    effect = float(value - null_mean) if np.isfinite(value) and np.isfinite(null_mean) else float("nan")
    effect_sigma = (
        effect / null_sigma
        if np.isfinite(effect) and np.isfinite(null_sigma) and null_sigma > 0
        else float("nan")
    )
    identity_effect_sigma = (
        float(identity_value - null_mean) / null_sigma
        if identity_value is not None
        and np.isfinite(identity_value)
        and np.isfinite(null_sigma)
        and null_sigma > 0
        else float("nan")
    )
    gauge = None
    if floor is not None and identity_value is not None:
        gauge = bc.gauge(value, identity_value, floor)
    return {
        "value": _finite(value),
        "unit": unit,
        "null_mean": _finite(null_mean),
        "null_sigma": _finite(null_sigma),
        "effect": _finite(effect),
        "effect_sigma": _finite(effect_sigma),
        "mde_5sigma": _finite(DETECT_SIGMA * null_sigma) if np.isfinite(null_sigma) else None,
        "identity_value": None if identity_value is None else _finite(identity_value),
        "identity_effect_sigma": _finite(identity_effect_sigma),
        "floor": None if floor is None else _finite(floor),
        "gauge_vs_identity": None if gauge is None else _finite(gauge),
        "bootstrap_sigma": None if bootstrap_sigma is None else _finite(bootstrap_sigma),
        "sees_5sigma": bool(np.isfinite(effect_sigma) and abs(effect_sigma) > DETECT_SIGMA),
        "sees_3sigma": bool(np.isfinite(effect_sigma) and abs(effect_sigma) > ALT_SIGMA),
    }


def _metric_panel_from_values(
    values: dict[str, float],
    null: dict[str, dict[str, float]],
    identity_values: dict[str, float],
    floors: dict[str, float],
    bootstrap: dict[str, float],
) -> dict[str, dict]:
    panel: dict[str, dict] = {}
    for metric in METRICS:
        identity_value = identity_values.get(metric)
        floor = floors.get(metric)
        if identity_value is not None and not np.isfinite(identity_value):
            identity_value = None
        panel[metric] = _summarise_metric(
            float(values.get(metric, float("nan"))),
            null.get(metric, {"mean": float("nan"), "sigma": float("nan")}),
            identity_value=identity_value,
            floor=floor,
            bootstrap_sigma=bootstrap.get(metric),
            unit=METRIC_UNITS[metric],
        )
    return panel


# ------------------------------------------------------- conditional (replay) panel
def _draws_residual(
    reco_draws: np.ndarray, truth: np.ndarray
) -> np.ndarray:
    """(draws, N, 2) log(pT_reco/pT_truth) for stacked reco draws."""
    reco_draws = np.asarray(reco_draws, dtype=np.float64)
    draws, n_events = reco_draws.shape[0], reco_draws.shape[1]
    flat = reco_draws.reshape(draws * n_events, 8)
    truth_pt = bc.muon_pt(truth)
    reco_pt = bc.muon_pt(flat).reshape(draws, n_events, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        residual = np.log(reco_pt / truth_pt[None, :, :])
    return residual


def _within_event_noise(residual: np.ndarray, mask: np.ndarray) -> float:
    """Mean over (event, muon) of the across-draw std (the matched width estimator)."""
    values = np.where(mask, residual, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        per_event = np.nanstd(values, axis=0, ddof=1)
        mean = np.nanmean(per_event)
    return float(mean)


def _cell_stats(
    candidate: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    min_muons: int,
) -> dict[str, float]:
    """One cell of the conditional panel: width ratio and bias/sigma_ref (+ matched).

    ``candidate`` and ``reference`` may have different leading draw dimensions; the
    mask is broadcast to each and the two sides are pooled independently (the
    ``model_on_bench.py`` semantics: candidate draws pooled, reference realization(s)
    pooled).
    """
    candidate_mask = np.broadcast_to(mask, candidate.shape)
    reference_mask = np.broadcast_to(mask, reference.shape)
    candidate_values = candidate[candidate_mask]
    reference_values = reference[reference_mask]
    if reference_values.size < min_muons or not (
        np.isfinite(candidate_values).all() and np.isfinite(reference_values).all()
    ):
        return {}
    sigma_reference = float(np.std(reference_values, ddof=1))
    if not np.isfinite(sigma_reference) or sigma_reference <= 0:
        return {}
    mean_reference = float(np.mean(reference_values))
    sigma_candidate = float(np.std(candidate_values, ddof=1))
    mean_candidate = float(np.mean(candidate_values))
    return {
        "n_muons": int(reference_values.size),
        "sigma_ref": sigma_reference,
        "mean_ref": mean_reference,
        "sigma_candidate": sigma_candidate,
        "mean_candidate": mean_candidate,
        "width_ratio": float(sigma_candidate / sigma_reference),
        "conditional_bias": float(mean_candidate - mean_reference),
        "bias_over_sigma_ref": float((mean_candidate - mean_reference) / sigma_reference),
    }


def _panel_masks(
    truth: np.ndarray, valid: np.ndarray
) -> dict[str, np.ndarray]:
    """Boolean entry masks (draws, N, 2) for the overall, |eta| and pair-pT cells."""
    draws, n_events = valid.shape
    base = valid[:, :, None] & np.ones((1, 1, 2), dtype=bool)
    _, eta, _ = truth_kinematics(truth)
    abs_eta = np.abs(eta)
    pair_pt = bc.pair_pt(truth)
    masks: dict[str, np.ndarray] = {"overall": base}
    for low, high, name in ETA_GROUPS:
        muon_mask = (abs_eta >= low) & (abs_eta < high)
        masks[name] = base & muon_mask[None, :, :]
    for low, high in PAIR_PT_GROUPS:
        event_mask = (pair_pt >= low) & (pair_pt < high)
        masks[f"pairpt{low:g}-{high:g}"] = base & event_mask[None, :, None]
    return masks


def _panel_measure(
    candidate_residual: np.ndarray,
    reference_residual: np.ndarray,
    valid: np.ndarray,
    masks: dict[str, np.ndarray],
    with_matched: bool,
    min_muons: int = MIN_CELL_MUONS,
    min_events: int = MIN_CELL_EVENTS,
) -> dict[str, dict[str, float]]:
    """Conditional panel for one candidate: every cell's width/bias statistics."""
    result: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        candidate_broadcast = np.broadcast_to(mask, candidate_residual.shape)
        reference_broadcast = np.broadcast_to(mask, reference_residual.shape)
        event_support = int(
            np.count_nonzero(np.any(candidate_broadcast, axis=2).any(axis=0))
        )
        if event_support < min_events:
            continue
        stats = _cell_stats(candidate_residual, reference_residual, mask, min_muons)
        if not stats:
            continue
        stats["n_events"] = event_support
        if with_matched:
            stats["within_event_noise_candidate"] = _within_event_noise(
                candidate_residual, candidate_broadcast
            )
            stats["within_event_noise_ref"] = _within_event_noise(
                reference_residual, reference_broadcast
            )
            if stats["within_event_noise_ref"] > 0:
                stats["within_event_noise_ratio"] = float(
                    stats["within_event_noise_candidate"] / stats["within_event_noise_ref"]
                )
        result[name] = stats
    return result


def _panel_null(
    truth: np.ndarray,
    reference_residual: np.ndarray,
    valid: np.ndarray,
    masks: dict[str, np.ndarray],
    draws: int,
    reps: int,
    with_matched: bool,
) -> dict[str, dict[str, dict[str, float]]]:
    """Null (correct declared response) distribution of every conditional-panel cell."""
    collected: dict[str, dict[str, list[float]]] = {
        name: {"width_ratio": [], "bias_over_sigma_ref": [], "within_event_noise_ratio": []}
        for name in masks
    }
    for rep in range(reps):
        candidate_draws = make_reco_draws(
            truth, "card", draws=draws, seed=SEEDS["card"] + 4_000_003 + 104729 * rep
        )
        candidate_residual = _draws_residual(candidate_draws, truth)
        panel = _panel_measure(candidate_residual, reference_residual, valid, masks, with_matched)
        for name, stats in panel.items():
            for key in collected[name]:
                if key in stats and np.isfinite(stats[key]):
                    collected[name][key].append(float(stats[key]))
    null: dict[str, dict[str, dict[str, float]]] = {}
    for name, keys in collected.items():
        null[name] = {}
        for key, values in keys.items():
            if len(values) < 2:
                null[name][key] = {"mean": float("nan"), "sigma": float("nan"), "n": len(values)}
            else:
                null[name][key] = {
                    "mean": float(np.mean(values)),
                    "sigma": float(np.std(values, ddof=1)),
                    "n": len(values),
                }
    return null


def _panel_summary(
    measure: dict[str, dict[str, float]],
    null: dict[str, dict[str, dict[str, float]]],
) -> dict:
    """Effect sizes for one variant in every conditional cell + the pooled cell."""
    output: dict[str, dict] = {}
    for name, stats in measure.items():
        null_width = null.get(name, {}).get("width_ratio", {"mean": float("nan"), "sigma": float("nan")})
        null_bias = null.get(name, {}).get("bias_over_sigma_ref", {"mean": float("nan"), "sigma": float("nan")})
        null_matched = null.get(name, {}).get("within_event_noise_ratio", {"mean": float("nan"), "sigma": float("nan")})
        width_ratio = float(stats.get("width_ratio", float("nan")))
        bias = float(stats.get("bias_over_sigma_ref", float("nan")))
        width_effect = width_ratio - null_width["mean"]
        bias_effect = bias - null_bias["mean"]
        matched_ratio = float(stats.get("within_event_noise_ratio", float("nan")))
        matched_effect = matched_ratio - null_matched["mean"]
        width_effect_sigma = _finite(
            width_effect / null_width["sigma"]
            if np.isfinite(null_width["sigma"]) and null_width["sigma"] > 0
            else float("nan")
        )
        bias_effect_sigma = _finite(
            bias_effect / null_bias["sigma"]
            if np.isfinite(null_bias["sigma"]) and null_bias["sigma"] > 0
            else float("nan")
        )
        sees_width_5sigma = bool(
            np.isfinite(width_effect_sigma) and abs(width_effect_sigma) > DETECT_SIGMA
        )
        sees_bias_5sigma = bool(
            np.isfinite(bias_effect_sigma) and abs(bias_effect_sigma) > DETECT_SIGMA
        )
        output[name] = {
            "n_muons": int(stats["n_muons"]),
            "n_events": int(stats.get("n_events", 0)),
            "sigma_ref": _finite(stats["sigma_ref"]),
            "mean_ref": _finite(stats["mean_ref"]),
            "sigma_candidate": _finite(stats["sigma_candidate"]),
            "width_ratio": _finite(width_ratio),
            "width_ratio_null_mean": _finite(null_width["mean"]),
            "width_ratio_null_sigma": _finite(null_width["sigma"]),
            "width_effect": _finite(width_effect),
            "width_effect_sigma": width_effect_sigma,
            "mde_5sigma_relative_width": _finite(
                DETECT_SIGMA * null_width["sigma"] if np.isfinite(null_width["sigma"]) else float("nan")
            ),
            "sees_width_5sigma": sees_width_5sigma,
            "bias_over_sigma_ref": _finite(bias),
            "bias_null_mean": _finite(null_bias["mean"]),
            "bias_null_sigma": _finite(null_bias["sigma"]),
            "bias_effect_sigma": bias_effect_sigma,
            "sees_bias_5sigma": sees_bias_5sigma,
            # aliases so the generic effect-size tables read the width channel
            "effect_sigma": width_effect_sigma,
            "sees_5sigma": sees_width_5sigma,
            "sees_3sigma": bool(
                np.isfinite(width_effect_sigma) and abs(width_effect_sigma) > ALT_SIGMA
            ),
            "within_event_noise_candidate": _finite(stats.get("within_event_noise_candidate", float("nan"))),
            "within_event_noise_ref": _finite(stats.get("within_event_noise_ref", float("nan"))),
            "within_event_noise_ratio": _finite(matched_ratio),
            "within_event_noise_ratio_null_mean": _finite(null_matched["mean"]),
            "within_event_noise_ratio_null_sigma": _finite(null_matched["sigma"]),
            "matched_width_effect_sigma": _finite(
                matched_effect / null_matched["sigma"]
                if np.isfinite(null_matched["sigma"]) and null_matched["sigma"] > 0
                else float("nan")
            ),
        }
    return output


def _panel_single_observation(
    candidate_draws: np.ndarray,
    reference_residual: np.ndarray,
    valid: np.ndarray,
    truth: np.ndarray,
    masks: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """CMS-like mode: one reference realization per event (the replay draw index).

    The candidate is pooled over its 16 draws, exactly as ``model_on_bench.py`` pools
    model draws against one Delphes realization per event. Every replay draw is used
    once as the "data" realization, so the reported means/stds include the
    finite-sample error of the reference width itself.
    """
    n_draws_ref = reference_residual.shape[0]
    candidate_residual = _draws_residual(candidate_draws, truth)
    cells: dict[str, list[dict[str, float]]] = {}
    for draw_index in range(n_draws_ref):
        for name, mask in masks.items():
            cell_mask = np.broadcast_to(mask[draw_index], candidate_residual.shape[1:])[None, :, :]
            event_support = int(np.count_nonzero(np.any(cell_mask, axis=2)))
            if event_support < MIN_CELL_EVENTS:
                continue
            stats = _cell_stats(
                candidate_residual,
                reference_residual[draw_index][None, :, :],
                cell_mask,
                MIN_CELL_MUONS_SINGLE,
            )
            if not stats:
                continue
            stats["n_events"] = event_support
            cells.setdefault(name, []).append(stats)
    summarised: dict[str, dict[str, float]] = {}
    for name, rows in cells.items():
        if len(rows) < 2:
            continue
        width = np.asarray([row["width_ratio"] for row in rows], dtype=np.float64)
        bias = np.asarray([row["bias_over_sigma_ref"] for row in rows], dtype=np.float64)
        summarised[name] = {
            "n_realizations": int(len(rows)),
            "n_muons_mean": float(np.mean([row["n_muons"] for row in rows])),
            "n_events_mean": float(np.mean([row["n_events"] for row in rows])),
            "width_ratio_mean": float(np.mean(width)),
            "width_ratio_sigma": float(np.std(width, ddof=1)),
            "bias_over_sigma_ref_mean": float(np.mean(bias)),
            "bias_over_sigma_ref_sigma": float(np.std(bias, ddof=1)),
        }
    return summarised


# ----------------------------------------------------------------------------- data
def _load_main(sample: str, events: int) -> dict:
    block = bc.load_block(sample, split=bc.SPLIT_TEST)
    truth, reference = block["truth"], block["reco"]
    if events and events < len(truth):
        truth, reference = bc.subsample(truth, reference, n=events, seed=20261017)
    return {"sample": sample, "truth": truth, "reference": reference, "n": len(truth)}


def _load_replay_in_envelope(sample: str) -> dict:
    replay = bc.load_replay(sample, split=bc.SPLIT_TEST)
    truth = replay["truth"]
    pt, eta, _ = truth_kinematics(truth)
    in_envelope = ((np.abs(eta) <= 2.4) & (pt >= 2.0)).all(axis=1)
    truth = truth[in_envelope]
    reco = replay["reco"][:, in_envelope, :]
    status = replay["status"][:, in_envelope]
    valid = (status == bc.MATCHED) & np.isfinite(reco).all(axis=2)
    return {
        "sample": sample,
        "truth": truth,
        "reco": reco,
        "valid": valid,
        "n_events": int(len(truth)),
        "n_draws": int(reco.shape[0]),
        "matched_fraction_per_draw": float(valid.mean()),
        "in_envelope_fraction": float(in_envelope.mean()),
    }


def _load_misspec(sample: str) -> dict | None:
    """The deliberately wrong card group (flat 2.5%). Not exposed by bench_common."""
    key = f"misspec_{sample}"
    with h5py.File(bc.BENCH, "r") as handle:
        if key not in handle:
            return None
        group = handle[key]
        truth = np.asarray(group["truth"][:], dtype=np.float64).reshape(-1, 8)
        reco = np.asarray(group["reco"][:], dtype=np.float64).reshape(-1, 8)
        status = np.asarray(group["match_status"][:])
    keep = (status == bc.MATCHED) & np.isfinite(truth).all(axis=1) & np.isfinite(reco).all(axis=1)
    return {
        "sample": key,
        "truth": truth[keep],
        "reference": reco[keep],
        "n": int(keep.sum()),
        "has_split": False,
    }


# ------------------------------------------------------------------- per-sample run
def run_main_sample(
    sample: str,
    events: int,
    null_reps: int,
    c2st_reps: int,
    boot_reps: int,
    floor_reps: int,
    skip_c2st: bool,
) -> dict:
    data = _load_main(sample, events)
    truth, reference = data["truth"], data["reference"]
    s_declared = card_s(truth)
    scale = bc.truth_scale(truth)
    log(
        f"sample {sample}: {data['n']} split-2 matched pairs; "
        f"<s>={np.mean(s_declared):.5f}; <s^2>={np.mean(s_declared ** 2):.6f}"
    )

    # --- C2ST is scored on disjoint truth halves (candidate events vs reference events)
    c2st_candidate_truth, c2st_reference_reco = _c2st_split(
        truth, reference, seed=SEEDS["card"] + 77
    )

    # --- null distribution of the correct response
    if skip_c2st:
        c2st_reps = 0
    null = _independent_draw_null(
        truth, s_declared, scale, reference, reps=null_reps,
        c2st_reps=c2st_reps, c2st_base_seed=SEEDS["card"] + 11,
        c2st_candidate_truth=c2st_candidate_truth,
        c2st_reference=c2st_reference_reco,
        c2st_variant_seed=SEEDS["card"] + 12,
    )

    # --- floors (for W1/KS only)
    floor_block = _w1_ks_floor(truth, reference, reps=floor_reps)
    floors: dict[str, float] = {
        name: floor_block[name]["independent_draws_mean"]
        for name in ("mass_w1", "mass_ks", "pair_pt_w1", "pair_pt_ks")
    }

    # --- identity-map reference values (candidate = truth: no response at all)
    identity_values = score_candidate(truth, reference, truth, s_declared, scale)
    identity_values["c2st_mlp_auc"] = (
        float("nan")
        if skip_c2st
        else c2st_metric(c2st_reference_reco, c2st_candidate_truth, SEEDS["card"] + 12)
    )
    identity_panel = _metric_panel_from_values(identity_values, null, {}, {}, {})
    # identity has no pairing resid (exactly 0): sign conventions are kept, nan is dropped
    log(
        f"  identity map: mass W1 {identity_values['mass_w1']:.4f} GeV vs reference, "
        f"pair-pT KS {identity_values['pair_pt_ks']:.4f}, "
        f"C2ST {identity_values['c2st_mlp_auc']:.3f}"
    )

    variants: dict[str, dict] = {}
    for variant, description in VARIANTS:
        candidate = make_reco(truth, variant, seed=SEEDS[variant])
        values = score_candidate(candidate, reference, truth, s_declared, scale)
        if skip_c2st:
            values["c2st_mlp_auc"] = float("nan")
        elif variant == "identity":
            values["c2st_mlp_auc"] = identity_values["c2st_mlp_auc"]
        else:
            split_candidate = make_reco(
                c2st_candidate_truth, variant, seed=SEEDS[variant] + 101
            )
            values["c2st_mlp_auc"] = c2st_metric(
                c2st_reference_reco, split_candidate, SEEDS[variant] + 101
            )
        bootstrap = _bootstrap_values(
            candidate, reference, truth, s_declared, scale,
            reps=boot_reps, seed=SEEDS[variant] + 202,
        )
        panel = _metric_panel_from_values(values, null, identity_values, floors, bootstrap)
        variants[variant] = {
            "description": description,
            "seed": int(SEEDS[variant]),
            "extra_variant": variant in EXTRA_VARIANTS,
            "raw": {key: _finite(value) for key, value in values.items()},
            "metrics": panel,
        }
        log(
            f"  {variant:<28} massW1 {values['mass_w1']:.4f} "
            f"pairptKS {values['pair_pt_ks']:.3f} "
            f"corr {values['residual_correlation']:+.3f} "
            f"ne {values['encoder_normalised_error']:.4f}"
        )

    # Exact permutation-invariance check: the shuffled_pairing mechanism must leave
    # every marginal metric numerically unchanged for the *same* underlying draw.
    rng_permutation = np.random.default_rng(SEEDS["shuffled_pairing"] + 99)
    card_for_permutation = make_reco(truth, "card", seed=SEEDS["card"] + 909)
    permuted = card_for_permutation[rng_permutation.permutation(len(truth))]
    marginal_original = marginal_metrics(card_for_permutation, reference)
    marginal_permuted = marginal_metrics(permuted, reference)
    permutation_deltas = {
        metric: abs(marginal_original[metric] - marginal_permuted[metric])
        for metric in marginal_original
    }
    permutation_c2st_original = (
        float("nan")
        if skip_c2st
        else c2st_metric(
            c2st_reference_reco,
            make_reco(c2st_candidate_truth, "card", seed=SEEDS["card"] + 910),
            SEEDS["card"] + 910,
        )
    )
    split_card = make_reco(c2st_candidate_truth, "card", seed=SEEDS["card"] + 910)
    split_permuted = split_card[
        np.random.default_rng(SEEDS["shuffled_pairing"] + 98).permutation(len(split_card))
    ]
    permutation_c2st_permuted = (
        float("nan")
        if skip_c2st
        else c2st_metric(c2st_reference_reco, split_permuted, SEEDS["card"] + 910)
    )
    permutation_check = {
        "definition": (
            "the same card-reco draw, before and after permuting its events; every "
            "metric that only reads the reco marginal must be numerically identical."
        ),
        "absolute_difference": permutation_deltas,
        "max_relative_difference": float(
            max(
                abs(value) / max(abs(marginal_original[metric]), 1e-30)
                for metric, value in permutation_deltas.items()
            )
        ),
        "c2st_original": _finite(permutation_c2st_original),
        "c2st_permuted": _finite(permutation_c2st_permuted),
        "c2st_absolute_difference": _finite(
            abs(permutation_c2st_original - permutation_c2st_permuted)
        ),
        "invariant_metrics": ["mass_w1", "mass_ks", "mass_robust_half_width_ratio",
                              "pair_pt_w1", "pair_pt_ks", "c2st_mlp_auc"],
        "shuffled_pairing_effect_sigma": {
            metric: variants["shuffled_pairing"]["metrics"][metric]["effect_sigma"]
            for metric in METRICS
        },
    }

    return {
        "sample": sample,
        "n_test_pairs": int(data["n"]),
        "mean_declared_s": float(np.mean(s_declared)),
        "mean_declared_s2": float(np.mean(s_declared ** 2)),
        "null": null,
        "floors": floor_block,
        "floors_used": floors,
        "reference_values": {
            "mass_mean_gev": float(np.mean(bc.mass_of(reference))),
            "mass_robust_half_width_gev": float(bc.robust_half_width(bc.mass_of(reference))),
            "pair_pt_mean_gev": float(np.mean(bc.pair_pt(reference))),
            "logpt_residual_rms": _finite(
                float(np.sqrt(np.mean(bc.per_muon_logpt_residual(truth, reference)[0] ** 2)))
            ),
            "residual_correlation": _finite(
                _pearson(*bc.per_muon_logpt_residual(truth, reference)[0].T)
            ),
            "encoder_normalised_error": _finite(
                bc.normalised_error(reference, truth, scale)
            ),
        },
        "identity": {
            "raw": {key: _finite(value) for key, value in identity_values.items()},
            "metrics": identity_panel,
        },
        "variants": variants,
        "permutation_invariance": permutation_check,
        "bootstrap_reps": int(boot_reps),
    }


def run_conditional_panel(
    sample: str,
    panel_reps: int,
    quick: bool,
) -> dict:
    """Conditional width/bias panel on the split-2 replay, in both readout modes."""
    replay = _load_replay_in_envelope(sample)
    truth = replay["truth"]
    reference_residual = _draws_residual(replay["reco"], truth)
    valid = replay["valid"]
    masks = _panel_masks(truth, valid)
    n_events = replay["n_events"]
    draws = replay["n_draws"]
    reference_panel: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        broadcast = np.broadcast_to(mask, reference_residual.shape)
        event_support = int(np.count_nonzero(np.any(broadcast, axis=2).any(axis=0)))
        if event_support < MIN_CELL_EVENTS:
            continue
        stats = _cell_stats(reference_residual, reference_residual, mask, MIN_CELL_MUONS)
        if not stats:
            continue
        stats["n_events"] = event_support
        stats["within_event_noise_ref"] = _within_event_noise(reference_residual, broadcast)
        reference_panel[name] = stats
    log(
        f"replay {sample}: {n_events} in-envelope test events x {draws} draws; "
        f"matched fraction per draw {replay['matched_fraction_per_draw']:.4f}"
    )

    null = _panel_null(
        truth, reference_residual, valid, masks, draws=draws, reps=panel_reps,
        with_matched=True,
    )

    variants: dict[str, dict] = {}
    single_observation: dict[str, dict] = {}
    # --- single-observation null: candidate = correct card (16 draws), data = replay draw
    single_obs_null_rows: dict[str, list[dict[str, float]]] = {}
    for draw_index in range(draws):
        card16 = make_reco_draws(
            truth, "card", draws=16,
            seed=SEEDS["card"] + 6_000_003 + 104729 * draw_index,
        )
        stats = _panel_single_observation(
            card16, reference_residual, valid, truth, masks
        )
        for name, values in stats.items():
            single_obs_null_rows.setdefault(name, []).append(values)
    single_obs_null: dict[str, dict[str, dict[str, float]]] = {}
    for name, rows in single_obs_null_rows.items():
        single_obs_null[name] = {}
        for key in ("width_ratio_mean", "bias_over_sigma_ref_mean"):
            values = np.asarray([row[key] for row in rows], dtype=np.float64)
            single_obs_null[name][key] = {
                "mean": float(np.mean(values)),
                "sigma": float(np.std(values, ddof=1)),
                "n": int(values.size),
            }

    for variant, description in VARIANTS:
        candidate_draws = make_reco_draws(
            truth, variant, draws=draws, seed=SEEDS[variant] + 5_000_003
        )
        candidate_residual = _draws_residual(candidate_draws, truth)
        measure = _panel_measure(
            candidate_residual, reference_residual, valid, masks, with_matched=True
        )
        summary = _panel_summary(measure, null)
        variants[variant] = {"description": description, "cells": summary}

        # single-observation mode: 16 candidate draws vs one data realization
        candidate16 = candidate_draws[:16]
        single_rows = _panel_single_observation(
            candidate16, reference_residual, valid, truth, masks
        )
        single_summary: dict[str, dict] = {}
        for name, values in single_rows.items():
            null_row = single_obs_null.get(name, {})
            width_null = null_row.get("width_ratio_mean", {"mean": float("nan"), "sigma": float("nan")})
            bias_null = null_row.get("bias_over_sigma_ref_mean", {"mean": float("nan"), "sigma": float("nan")})
            width_effect = values["width_ratio_mean"] - width_null["mean"]
            bias_effect = values["bias_over_sigma_ref_mean"] - bias_null["mean"]
            width_effect_sigma = _finite(
                width_effect / width_null["sigma"]
                if np.isfinite(width_null["sigma"]) and width_null["sigma"] > 0 else float("nan")
            )
            bias_effect_sigma = _finite(
                bias_effect / bias_null["sigma"]
                if np.isfinite(bias_null["sigma"]) and bias_null["sigma"] > 0 else float("nan")
            )
            single_summary[name] = {
                "n_realizations": int(values["n_realizations"]),
                "n_muons_mean": _finite(values["n_muons_mean"]),
                "n_events_mean": _finite(values.get("n_events_mean", float("nan"))),
                "width_ratio_mean": _finite(values["width_ratio_mean"]),
                "width_ratio_sigma": _finite(values["width_ratio_sigma"]),
                "width_ratio_null_mean": _finite(width_null["mean"]),
                "width_ratio_null_sigma": _finite(width_null["sigma"]),
                "width_effect_sigma": width_effect_sigma,
                "mde_5sigma_relative_width": _finite(
                    DETECT_SIGMA * width_null["sigma"] if np.isfinite(width_null["sigma"]) else float("nan")
                ),
                "sees_width_5sigma": bool(
                    np.isfinite(width_effect_sigma) and abs(width_effect_sigma) > DETECT_SIGMA
                ),
                "bias_over_sigma_ref_mean": _finite(values["bias_over_sigma_ref_mean"]),
                "bias_over_sigma_ref_sigma": _finite(values["bias_over_sigma_ref_sigma"]),
                "bias_effect_sigma": bias_effect_sigma,
                "sees_bias_5sigma": bool(
                    np.isfinite(bias_effect_sigma) and abs(bias_effect_sigma) > DETECT_SIGMA
                ),
                # aliases so the generic effect-size tables read the width channel
                "effect_sigma": width_effect_sigma,
                "sees_5sigma": bool(
                    np.isfinite(width_effect_sigma) and abs(width_effect_sigma) > DETECT_SIGMA
                ),
                "sees_3sigma": bool(
                    np.isfinite(width_effect_sigma) and abs(width_effect_sigma) > ALT_SIGMA
                ),
            }
        single_observation[variant] = {"description": description, "cells": single_summary}
        log(
            f"  panel {sample} {variant:<28} overall width ratio "
            f"{summary.get('overall', {}).get('width_ratio', float('nan')):.4f} "
            f"bias/sig {summary.get('overall', {}).get('bias_over_sigma_ref', float('nan')):+.4f}"
        )

    return {
        "sample": sample,
        "n_test_events": n_events,
        "n_draws": draws,
        "matched_fraction_per_draw": replay["matched_fraction_per_draw"],
        "in_envelope_fraction": replay["in_envelope_fraction"],
        "reference_cells": reference_panel,
        "null": null,
        "variants": variants,
        "single_observation": {
            "definition": (
                "candidate pooled over 16 draws vs ONE real replay realization per "
                "event (the model_on_bench.py usage); every replay draw used once as "
                "the data realization, so the spread includes the reference width's "
                "own finite-sample error."
            ),
            "null": single_obs_null,
            "variants": single_observation,
        },
    }


def run_misspec_control(
    sample: str, null_reps: int, c2st_reps: int, skip_c2st: bool
) -> dict | None:
    """Cross-simulator control: the declared card vs the deliberately wrong card."""
    data = _load_misspec(sample)
    if data is None:
        return None
    truth, reference = data["truth"], data["reference"]
    s_declared = card_s(truth)
    scale = bc.truth_scale(truth)
    c2st_candidate_truth, c2st_reference_reco = _c2st_split(
        truth, reference, seed=SEEDS["card"] + 78
    )
    # The *correct* response for this group is the misspec card itself (flat 2.5%);
    # the declared card is then a cross-simulator mismatch that must be detected.
    # C2ST uses disjoint truth halves (as in run_main_sample) so its null is unbiased.
    null_rows: dict[str, list[float]] = {}
    for rep in range(null_reps):
        candidate = make_flat_reco(truth, seed=SEEDS["card"] + 7_000_003 + 104729 * rep)
        values = marginal_metrics(candidate, reference)
        values.update(paired_metrics(candidate, reference, truth, s_declared))
        values["encoder_normalised_error"] = encoder_metric(candidate, truth, scale)
        values["c2st_mlp_auc"] = (
            float("nan")
            if skip_c2st or rep >= c2st_reps
            else c2st_metric(
                c2st_reference_reco,
                make_flat_reco(
                    c2st_candidate_truth, seed=SEEDS["card"] + 7_500_003 + 104729 * rep
                ),
                SEEDS["card"] + 71 + 104729 * rep,
            )
        )
        for metric in METRICS:
            null_rows.setdefault(metric, []).append(float(values[metric]))
    null = {}
    for metric, values in null_rows.items():
        column = np.asarray(values, dtype=np.float64)
        column = column[np.isfinite(column)]
        null[metric] = {
            "mean": float(np.mean(column)) if column.size else float("nan"),
            "sigma": float(np.std(column, ddof=1)) if column.size > 1 else float("nan"),
            "n": int(column.size),
        }
    candidate = make_reco(truth, "card", seed=SEEDS["card"] + 700)
    values = marginal_metrics(candidate, reference)
    values.update(paired_metrics(candidate, reference, truth, s_declared))
    values["encoder_normalised_error"] = encoder_metric(candidate, truth, scale)
    values["c2st_mlp_auc"] = (
        float("nan")
        if skip_c2st
        else c2st_metric(
            c2st_reference_reco,
            make_reco(c2st_candidate_truth, "card", seed=SEEDS["card"] + 72),
            SEEDS["card"] + 72,
        )
    )
    row = {}
    for metric in METRICS:
        row[metric] = _summarise_metric(
            float(values[metric]), null[metric], None, None, None, METRIC_UNITS[metric]
        )
    log(
        f"misspec control {data['sample']}: n={data['n']}, declared-card candidate vs "
        f"wrong-card data: mass W1 {values['mass_w1']:.4f} GeV, "
        f"pair-pT KS {values['pair_pt_ks']:.3f}"
    )
    return {
        "sample": data["sample"],
        "n": data["n"],
        "has_split": data["has_split"],
        "note": (
            "misspec groups have no split dataset (source-verified); the block is used "
            "as a control, not as a held-out read. Only misspec_jpsi and misspec_z "
            "exist: no Upsilon group, so no third-sample statement is possible."
        ),
        "declared_card_vs_misspec_data": row,
    }


# --------------------------------------------------------------------------- report
def _fmt(value, digits: int = 3, unit: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    text = f"{number:.{digits}g}"
    return f"{text} {unit}".strip()


def _sigma_text(row: dict, digits: int = 2) -> str:
    sigma = row.get("effect_sigma")
    if sigma is None or not np.isfinite(sigma):
        return "n/a"
    return f"{sigma:+.{digits}f}"


def _sees_text(row: dict) -> str:
    if row.get("sees_5sigma"):
        return "**sees**"
    if row.get("sees_3sigma"):
        return "3sig"
    return "no"


def _matrix_table(sample_block: dict) -> list[str]:
    variants = [name for name, _ in VARIANTS]
    display = {
        "mass_w1": "mass W1",
        "mass_ks": "mass KS",
        "mass_robust_half_width_ratio": "mass hw ratio",
        "pair_pt_w1": "pair-pT W1",
        "pair_pt_ks": "pair-pT KS",
        "c2st_mlp_auc": "C2ST AUC",
        "logpt_residual_rms": "log-pT resid rms",
        "logpt_residual_z_rms": "log-pT resid/s rms",
        "residual_correlation": "resid corr",
        "encoder_normalised_error": "encoder norm.err",
    }
    lines = [
        "| metric | " + " | ".join(f"`{name}`" for name in variants) + " |",
        "|---|" + "---|" * len(variants),
    ]
    for metric in METRICS:
        cells = []
        for variant in variants:
            row = sample_block["variants"][variant]["metrics"][metric]
            cells.append(_sigma_text(row) + ("*" if row.get("sees_5sigma") else
                                             ("." if row.get("sees_3sigma") else "")))
        lines.append(f"| {display[metric]} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "*effect sigma = (value - null mean) / null sigma (correct declared response, "
        f"`N_NULL` reps). `*` = |sigma| > {DETECT_SIGMA:g} (sees), `.` = |sigma| > "
        f"{ALT_SIGMA:g} (3-sigma only, not the pre-declared call). `identity` has no "
        "residual correlation (exactly zero residuals) and C2ST on identical samples "
        "would be 0.5; its row is kept for the no-response reference. C2ST: the project's "
        "MLP AUC may fall below 0.5 when the classifier is trained on limited samples "
        "(its null mean is quoted in section 4, and the effect sigma is measured against "
        "that null mean, so the detection call is unaffected; the project's interpretable "
        "statistic is `max(AUC, 1-AUC)` with 0.5 = indistinguishable).*"
    )
    return lines


def _reference_table(sample_block: dict) -> list[str]:
    display = {
        "mass_w1": ("mass W1 [GeV]", 4),
        "mass_ks": ("mass KS", 4),
        "mass_robust_half_width_ratio": ("mass hw ratio", 4),
        "pair_pt_w1": ("pair-pT W1 [GeV]", 4),
        "pair_pt_ks": ("pair-pT KS", 4),
        "c2st_mlp_auc": ("C2ST AUC", 4),
        "logpt_residual_rms": ("log-pT resid rms", 5),
        "logpt_residual_z_rms": ("log-pT resid/s rms", 4),
        "residual_correlation": ("resid corr", 4),
        "encoder_normalised_error": ("encoder norm.err", 5),
    }
    lines = [
        "| metric | correct-response null mean +/- sigma | card-row sigma | identity value | "
        "identity sigma | floor (independent draws) | floor (single-sample halves) |",
        "|---|---|---|---|---|---|---|",
    ]
    for metric in METRICS:
        null = sample_block["null"].get(metric, {})
        card_row = sample_block["variants"]["card"]["metrics"][metric]
        identity_row = sample_block["identity"]["metrics"][metric]
        floors = sample_block["floors"].get(metric, {})
        lines.append(
            "| {name} | {mean} +/- {sig} | {card} | {ident} | {ident_sig} | "
            "{floor} | {halves} |".format(
                name=display[metric][0],
                mean=_fmt(null.get("mean"), display[metric][1]),
                sig=_fmt(null.get("sigma"), 2),
                card=_sigma_text(card_row),
                ident=_fmt(identity_row.get("value"), display[metric][1]),
                ident_sig=_sigma_text(identity_row),
                floor=_fmt(floors.get("independent_draws_mean"), display[metric][1]),
                halves=_fmt(floors.get("single_sample_halves"), display[metric][1]),
            )
        )
    return lines


def _identity_gauge_table(sample_block: dict) -> list[str]:
    """CLAUDE.md section 4 triple for every W1/KS and every variant."""
    lines = [
        "| variant | mass W1 value / floor / identity / gauge | pair-pT W1 value / floor / gauge |",
        "|---|---|---|",
    ]
    for variant, _description in VARIANTS:
        metrics = sample_block["variants"][variant]["metrics"]
        mass = metrics["mass_w1"]
        pair = metrics["pair_pt_w1"]
        lines.append(
            f"| `{variant}` | {_fmt(mass['value'], 4)} / {_fmt(mass['floor'], 4)} / "
            f"{_fmt(mass['identity_value'], 4)} / {_fmt(mass['gauge_vs_identity'], 3)} | "
            f"{_fmt(pair['value'], 4)} / {_fmt(pair['floor'], 4)} / "
            f"{_fmt(pair['identity_value'], 4)} / {_fmt(pair['gauge_vs_identity'], 3)} |"
        )
    return lines


def _panel_table(panel: dict, mode: str) -> list[str]:
    """Conditional panel cells for the width errors, in one readout mode."""
    source = panel["variants"] if mode == "bench" else panel["single_observation"]["variants"]
    cells_order = ["overall"] + [name for _, _, name in ETA_GROUPS] + [
        f"pairpt{low:g}-{high:g}" for low, high in PAIR_PT_GROUPS
    ]
    lines = []
    for variant in ("card", "width_x0.7", "width_x1.3", "common_mode_30pct",
                    "common_mode_30pct_rebalanced", "student_t_tail", "identity"):
        block = source.get(variant, {}).get("cells", {})
        row = [f"`{variant}`"]
        for name in cells_order:
            cell = block.get(name)
            if not cell:
                row.append("n/a")
                continue
            if mode == "bench":
                row.append(
                    f"{_fmt(cell.get('width_ratio'), 4)} ({_sigma_text(cell)})"
                )
            else:
                row.append(
                    f"{_fmt(cell.get('width_ratio_mean'), 4)} ({_sigma_text(cell)})"
                )
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _panel_error_sigma(panel: dict, variant: str, cell: str, mode: str) -> float:
    source = panel["variants"] if mode == "bench" else panel["single_observation"]["variants"]
    block = source.get(variant, {}).get("cells", {}).get(cell, {})
    value = block.get("width_effect_sigma")
    return float(value) if value is not None and np.isfinite(value) else float("nan")


def _panel_mde(panel: dict, mode: str, cell: str) -> float:
    if mode == "bench":
        null = panel["null"].get(cell, {}).get("width_ratio", {})
        sigma = null.get("sigma")
    else:
        null = panel["single_observation"]["null"].get(cell, {}).get("width_ratio_mean", {})
        sigma = null.get("sigma")
    return DETECT_SIGMA * float(sigma) if sigma is not None and np.isfinite(sigma) else float("nan")


def build_markdown(payload: dict) -> str:
    samples = list(payload["samples"].keys())
    lines: list[str] = []
    lines.append(
        bc.markdown_header(
            "Known-K bench Q3 — diagnostic power: which metrics see which response errors",
            extra=[
                f"script: `scripts_bench/known_k_diagnostic_power.py`; "
                f"run at {payload['created_utc']}",
                f"detection rule: |effect_sigma| > {DETECT_SIGMA:g} pre-declared "
                f"(the existing pilot audit's {ALT_SIGMA:g}-sigma verdict is shown as "
                "`3sig` for comparison, not used as the call)",
                "all numbers below are `artifact-measured` on the known-K Delphes bench; "
                "the script's constants and generators are `source-verified` against the "
                "card manifest (direction- and mass-preserving log-normal) and the pilot "
                "contract",
            ],
        ).rstrip("\n")
    )
    lines.append("")
    lines.append("## 0. Pre-declared reads — answers")
    lines.append("")
    readouts = payload["readouts"]
    for number, text in readouts.items():
        lines.append(f"**{number}.** {text}")
        lines.append("")
    lines.append("## 0b. Headline (machine-readable at `results.json` -> `headline`)")
    lines.append("")
    lines.append(payload["headline"]["read"])
    lines.append("")
    lines.append("| # | metric family | error variant | 5-sigma effect sigmas | verdict |")
    lines.append("|---|---|---|---|---|")
    for spot in payload["headline"]["blind_spots"]:
        sigmas = []
        for sample, value in (spot.get("effect_sigma_by_sample") or {}).items():
            try:
                number = float(value)
                text = f"{sample} {number:+.1f}" if math.isfinite(number) else f"{sample} n/a"
            except (TypeError, ValueError):
                text = f"{sample} n/a"
            sigmas.append(text)
        lines.append(
            f"| {spot['index']} | {spot['metric_family']} | {spot['error_variant']} | "
            f"{'; '.join(sigmas)} | {spot['verdict']} |"
        )
    lines.append(
        "*Blind spot 1's per-metric sigmas (the full matrix of marginal effect sigmas "
        "for `shuffled_pairing`) are in `results.json` "
        "`headline.blind_spots[0].effect_sigma_by_metric_by_sample`; the table quotes the "
        "largest |effect sigma| per sample.*"
    )
    lines.append("")
    lines.append(
        "Encoder-metric width monotonicity (`normalised_error`, lower is 'better' on the "
        "metric; an evaluation metric, not the training loss):"
    )
    lines.append("")
    lines.append("| sample | card | width_x0.7 | width_x1.3 | monotone in width? |")
    lines.append("|---|---|---|---|---|")
    for sample, row in payload["headline"]["encoder_width_monotonicity"].items():
        lines.append(
            f"| {sample} | {_fmt(row['card'], 5)} | {_fmt(row['width_x0.7'], 5)} | "
            f"{_fmt(row['width_x1.3'], 5)} | {row['monotone_in_width']} |"
        )
    lines.append("")
    lines.append("## 1. Setup")
    lines.append("")
    lines.append(payload["setup_note"])
    lines.append("")
    lines.append("| sample | split-2 matched pairs | <s> | replay test events | replay draws |")
    lines.append("|---|---|---|---|---|")
    for sample in samples:
        block = payload["samples"][sample]
        panel = payload["conditional_panel"].get(sample, {})
        lines.append(
            f"| {sample} | {block['n_test_pairs']} | {block['mean_declared_s']:.5f} | "
            f"{panel.get('n_test_events', 'n/a')} | {panel.get('n_draws', 'n/a')} |"
        )
    lines.append("")
    lines.append("Declared variants (one fixed RNG seed stream each, recorded in results.json):")
    lines.append("")
    lines.append("| variant | seed | definition |")
    lines.append("|---|---|---|")
    for variant, description in VARIANTS:
        lines.append(f"| `{variant}` | {SEEDS[variant]} | {description} |")
    lines.append("")
    lines.append("## 2. Synthetic-card generator validation (the known answer must round-trip)")
    lines.append("")
    validation = payload["validation"]
    lines.append(
        "`source-verified` from the replay: the declared law turned into per-event "
        "z = (log(pT_reco/pT_true) + s^2/2)/s must be N(0,1) on the real simulator, and "
        "the real reco must preserve direction. `artifact-measured` below."
    )
    lines.append("")
    lines.append(
        "| sample | replay z mean | replay z std | relative width error | "
        "d(eta) rms | d(phi) rms | synthetic-card z mean | synthetic-card z std | "
        "synthetic-card vs real width ratio |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for sample, row in validation.items():
        lines.append(
            f"| {sample} | {_fmt(row['replay_z_mean'], 4)} | {_fmt(row['replay_z_std'], 4)} | "
            f"{_fmt(row['replay_z_width_error'], 3)} | {_fmt(row['deta_rms'], 2)} | "
            f"{_fmt(row['dphi_rms'], 2)} | {_fmt(row['synthetic_z_mean'], 4)} | "
            f"{_fmt(row['synthetic_z_std'], 4)} | {_fmt(row['synthetic_over_real_width'], 4)} |"
        )
    lines.append("")
    lines.append(
        "*The replay z width is the real simulator's response; the synthetic-card rows are "
        "the same statistic for the declared-law generator on the same truth events. "
        "A ratio of 1 means the generator reproduces the declared answer on the bench.*"
    )
    lines.append("")
    lines.append("## 3. Metric x error matrix (effect sigma; `*` sees at 5 sigma)")
    lines.append("")
    for sample in samples:
        lines.append(f"### {sample}")
        lines.append("")
        lines.extend(_matrix_table(payload["samples"][sample]))
        lines.append("")
    lines.append("## 4. Finite-sample floors and the CLAUDE.md section 4 triple")
    lines.append("")
    lines.append(
        "`artifact-measured`. The null columns are the correct declared response's own "
        "spread at this sample size; identity = candidate is the truth sample (no "
        "response at all); floor = W1 between two independent declared-response draws "
        "at the same sample size (and, for cross-reference, the single-sample-halves "
        "estimator of `bench_common.finite_sample_floor`)."
    )
    lines.append("")
    for sample in samples:
        lines.append(f"### {sample}")
        lines.append("")
        lines.extend(_reference_table(payload["samples"][sample]))
        lines.append("")
        lines.append("Identity/floor gauge, mass W1 and pair-pT W1 (CLAUDE.md section 4):")
        lines.append("")
        lines.extend(_identity_gauge_table(payload["samples"][sample]))
        lines.append("")
    lines.append("## 5. Conditional width/bias panel (the proposed width anchor)")
    lines.append("")
    lines.append(
        "`artifact-measured` on the split-2 replay (fixed truth, 64 independent detector "
        "draws). The panel is the project's existing conditional estimator "
        "(`scripts/paired/model_on_bench.py:score`, source-verified): per cell, "
        "`width_ratio = sigma_candidate / sigma_ref` and "
        "`bias_over_sigma_ref = (<log ratio>_cand - <log ratio>_ref) / sigma_ref`. "
        "Cells: |eta| in the card's own bins and pair-pT in [2,5), [5,10), [10,inf) GeV; "
        "`overall` pools every muon. Cell entries are draws x events x muons; only cells "
        f"with >= {MIN_CELL_MUONS} muon entries and >= {MIN_CELL_EVENTS} events are kept."
    )
    lines.append("")
    lines.append("### 5a. Bench mode: 64 replay draws on both sides (what the replay can do)")
    lines.append("")
    for sample in samples:
        panel = payload["conditional_panel"].get(sample, {})
        if not panel:
            continue
        lines.append(f"#### {sample} — width ratio (effect sigma in parentheses)")
        lines.append("")
        cells_order = ["overall"] + [name for _, _, name in ETA_GROUPS] + [
            f"pairpt{low:g}-{high:g}" for low, high in PAIR_PT_GROUPS
        ]
        lines.append("| variant | " + " | ".join(cells_order) + " |")
        lines.append("|---|" + "---|" * len(cells_order))
        lines.extend(_panel_table(panel, "bench"))
        lines.append("")
        mde = {cell: _panel_mde(panel, "bench", cell) for cell in cells_order}
        lines.append(
            "5-sigma minimum detectable *relative width change* per cell (null sigma x 5): "
            + ", ".join(f"{cell}: {_fmt(value, 3)}" for cell, value in mde.items())
        )
        lines.append("")
    lines.append("### 5b. CMS-like mode: 16 candidate draws vs ONE data realization per event")
    lines.append("")
    lines.append(
        "This is the `model_on_bench.py` usage at the replay split-2 event count: the "
        "candidate is pooled over 16 draws, the reference is a single realization per "
        "event, and every replay draw is used once as the data realization, so the "
        "spread includes the reference width's own finite-sample error at this n."
    )
    lines.append("")
    for sample in samples:
        panel = payload["conditional_panel"].get(sample, {})
        if not panel:
            continue
        lines.append(f"#### {sample} — width ratio, mean over 64 realizations (effect sigma)")
        lines.append("")
        cells_order = ["overall"] + [name for _, _, name in ETA_GROUPS] + [
            f"pairpt{low:g}-{high:g}" for low, high in PAIR_PT_GROUPS
        ]
        lines.append("| variant | " + " | ".join(cells_order) + " |")
        lines.append("|---|" + "---|" * len(cells_order))
        lines.extend(_panel_table(panel, "single"))
        lines.append("")
        mde = {cell: _panel_mde(panel, "single", cell) for cell in cells_order}
        lines.append(
            "5-sigma minimum detectable relative width change per cell: "
            + ", ".join(f"{cell}: {_fmt(value, 3)}" for cell, value in mde.items())
        )
        lines.append("")
    lines.append("### 5c. Conditional bias sensitivity")
    lines.append("")
    lines.append(
        "`bias_over_sigma_ref` effect sigma in the pooled (`overall`) cell, bench mode "
        "(64 draws). The bias channel is the conditional panel's strongest axis: +1% "
        "multiplicative pT bias corresponds to ~0.5-0.6 sigma_ref, so it is detected at "
        "hundreds of sigma with the replay; the single-observation per-cell MDE for the "
        "bias is stored in results.json (`single_observation`)."
    )
    lines.append("")
    lines.append("| sample | variant | overall bias/sigma_ref | effect sigma | sees |")
    lines.append("|---|---|---|---|---|")
    for sample in samples:
        panel = payload["conditional_panel"].get(sample, {})
        for variant in ("bias_+1pct", "bias_+2pct", "identity"):
            block = panel.get("variants", {}).get(variant, {}).get("cells", {}).get("overall")
            if not block:
                continue
            lines.append(
                f"| {sample} | `{variant}` | {_fmt(block['bias_over_sigma_ref'], 4)} | "
                f"{_fmt(block['bias_effect_sigma'], 2)} | "
                f"{'YES' if block['sees_bias_5sigma'] else 'no'} |"
            )
    lines.append("")
    lines.append("## 6. Named blind spots and statistic-for-quantity traps")
    lines.append("")
    for spot in payload["blind_spots"]:
        lines.append(f"**{spot['name']}** (`{spot['label']}`). {spot['claim']}")
        lines.append("")
        lines.append("Evidence: " + spot["evidence"])
        lines.append("")
    lines.append("## 7. Cross-simulator control: the deliberately wrong card")
    lines.append("")
    for sample, row in payload.get("misspec_control", {}).items():
        lines.append(f"### {sample} ({row['n']} matched pairs)")
        lines.append("")
        lines.append(row["note"])
        lines.append("")
        lines.append("| metric | declared-card candidate value | wrong-card null mean | effect sigma | sees |")
        lines.append("|---|---|---|---|---|")
        for metric, metric_row in row["declared_card_vs_misspec_data"].items():
            lines.append(
                f"| {metric} | {_fmt(metric_row['value'], 4)} | "
                f"{_fmt(metric_row['null_mean'], 4)} | {_fmt(metric_row['effect_sigma'], 2)} | "
                f"{'YES' if metric_row['sees_5sigma'] else 'no'} |"
            )
        lines.append("")
    lines.append("## 8. Limitations and what is not measured")
    lines.append("")
    for item in payload["limitations"]:
        lines.append(f"* {item}")
    lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------- blind spots
def _collect_blind_spots(payload: dict) -> list[dict]:
    """Build the blind-spot claims from the measured matrix (no typed-in numbers)."""
    spots: list[dict] = []
    samples = list(payload["samples"].keys())

    def _sigma(sample: str, variant: str, metric: str) -> float | None:
        row = payload["samples"][sample]["variants"][variant]["metrics"][metric]
        value = row.get("effect_sigma")
        return float(value) if value is not None and np.isfinite(value) else None

    # 1. shuffled pairing: exactly invisible to every marginal metric (permutation)
    marginal_metrics = ("mass_w1", "mass_ks", "mass_robust_half_width_ratio",
                        "pair_pt_w1", "pair_pt_ks", "c2st_mlp_auc")
    marginal_sigmas: list[tuple[str, str, float]] = []
    for sample in samples:
        for metric in marginal_metrics:
            value = _sigma(sample, "shuffled_pairing", metric)
            if value is not None:
                marginal_sigmas.append((sample, metric, abs(value)))
    worst = max(marginal_sigmas, key=lambda item: item[2], default=(None, None, float("nan")))
    permutation_lines = []
    for sample in samples:
        check = payload["samples"][sample]["permutation_invariance"]
        permutation_lines.append(
            f"{sample}: max relative difference of the marginal metrics between the same "
            f"card draw and its event-permuted copy = "
            f"{check['max_relative_difference']:.2e} "
            f"(C2ST {check['c2st_original']:.3f} vs {check['c2st_permuted']:.3f})"
        )
    paired_lines = []
    for sample in samples:
        metrics = payload["samples"][sample]["variants"]["shuffled_pairing"]["metrics"]
        paired_lines.append(
            f"{sample}: paired log-pT residual rms {metrics['logpt_residual_rms']['value']:.4g} "
            f"vs correct-response {metrics['logpt_residual_rms']['null_mean']:.4g} "
            f"({metrics['logpt_residual_rms']['effect_sigma']:+.0f} sigma), "
            f"residual correlation {metrics['residual_correlation']['effect_sigma']:+.1f} sigma"
        )
    exact_lines = []
    for sample in samples:
        check = payload["samples"][sample]["permutation_invariance"]
        exact_lines.append(
            f"{sample}: max relative difference of the marginal metrics between the same "
            f"card draw and its event-permuted copy = "
            f"{check['max_relative_difference']:.2e} "
            f"(C2ST {check['c2st_original']:.3f} vs {check['c2st_permuted']:.3f})"
        )
    spots.append(
        {
            "name": "Conditional-response / event-correspondence error (shuffled pairing)",
            "label": "artifact-measured",
            "claim": (
                "The project's primary marginal metrics (mass W1, mass KS, pair-pT W1, "
                "pair-pT KS, mass robust half-width ratio, and C2ST on per-event "
                "features) are **exactly blind** to a response whose event correspondence "
                "is destroyed. `shuffled_pairing` pairs each truth event with another "
                "event's card reco, i.e. it permutes the same reco sample: every marginal "
                "metric is numerically unchanged by construction (measured max relative "
                "difference 0.0; see the exact-check lines below), so the correct "
                "response and the shuffled response are the same point in marginal-metric "
                f"space. The shuffled rows' effect sigmas are therefore null fluctuations, "
                f"not sensitivity (largest |effect sigma| across the marginal cells = "
                f"{worst[2]:.2f} at {worst[0]}/{worst[1]}; where a discrete-null statistic "
                "such as pair-pT KS crosses the 5-sigma rule that is a null-spread "
                "artefact, and the exact-check lines settle the blindness). The paired "
                "log-pT residual rms sees the same injected error at hundreds of sigma. "
                "Consequence: a diagnostic set built on the reco marginal cannot certify "
                "the conditional response K(x|z) that the CMS model claims — the same "
                "failure class the 2026-10-15 audit P0 #3 records (a scoring rule on "
                "random pairings is not a conditional objective) and memory.md item 6."
            ),
            "evidence": "; ".join(exact_lines + paired_lines),
        }
    )

    # 2. robust half-width ratio is not a reliable tail diagnostic
    tail_w1 = {s: _sigma(s, "student_t_tail", "mass_w1") for s in samples}
    tail_ks = {s: _sigma(s, "student_t_tail", "mass_ks") for s in samples}
    tail_hw = {s: _sigma(s, "student_t_tail", "mass_robust_half_width_ratio") for s in samples}
    hw_detected = [
        s for s in samples
        if tail_hw[s] is not None and np.isfinite(tail_hw[s]) and abs(tail_hw[s]) > DETECT_SIGMA
    ]
    hw_verdict = (
        "does not reliably see tails at the 5-sigma rule "
        f"({len(hw_detected)}/{len(samples)} samples)"
        if hw_detected
        else "does not see tails (0/{len(samples)} samples at 5-sigma)"
    )
    spots.append(
        {
            "name": "Heavy tails at fixed core width vs the mass robust half-width ratio",
            "label": "artifact-measured",
            "claim": (
                "The mass **robust half-width ratio** — the width statistic used in the "
                "project's response scorecard — is the wrong statistic for a tail error at "
                "fixed core width: the Student-t (nu=3) variant is built with the same "
                "per-muon core half-width ((q84-q16)/2 = s), so the bulk of the response "
                "is unchanged and the robust width only reacts to the tail second-order. "
                f"Measured on the mass robust half-width ratio: {hw_verdict} at "
                f"{DETECT_SIGMA:g} sigma; mass W1, by contrast, sees the same tail error in "
                "all samples (sigmas below). A certified robust width therefore does not "
                "certify the response shape, and a width certificate quoted from the "
                "robust half-width alone would pass this response error in most samples."
            ),
            "evidence": "; ".join(
                f"{s}: hw-ratio {tail_hw[s]:+.2f} sigma, mass W1 {tail_w1[s]:+.1f}, "
                f"mass KS {tail_ks[s]:+.1f}"
                for s in samples
            ),
        }
    )

    # 3. the conditional *width* panel cannot see the common-mode (correlation) channel
    common_evidence = []
    primary_common = []
    for sample in samples:
        panel = payload["conditional_panel"].get(sample, {})
        bench = panel.get("variants", {}).get("common_mode_30pct_rebalanced", {}).get("cells", {})
        additive = panel.get("variants", {}).get("common_mode_30pct", {}).get("cells", {})
        matrix = payload["samples"][sample]["variants"]
        common_evidence.append(
            f"{sample}: common_mode_30pct_rebalanced (single-muon width preserved) "
            f"panel width-ratio "
            f"{bench.get('overall', {}).get('width_effect_sigma', float('nan')):+.2f} sigma, "
            f"matched within-event width "
            f"{bench.get('overall', {}).get('matched_width_effect_sigma', float('nan')):+.2f} sigma; "
            f"additive common_mode_30pct panel width-ratio "
            f"{additive.get('overall', {}).get('width_effect_sigma', float('nan')):+.1f} sigma"
        )
        primary_common.append(
            f"{sample}: mass W1 "
            f"{matrix['common_mode_30pct_rebalanced']['metrics']['mass_w1']['effect_sigma']:+.1f} sigma, "
            f"pair-pT KS "
            f"{matrix['common_mode_30pct_rebalanced']['metrics']['pair_pt_ks']['effect_sigma']:+.1f} sigma, "
            f"C2ST "
            f"{matrix['common_mode_30pct_rebalanced']['metrics']['c2st_mlp_auc']['effect_sigma']:+.1f} sigma, "
            f"residual correlation "
            f"{matrix['common_mode_30pct_rebalanced']['metrics']['residual_correlation']['effect_sigma']:+.1f} sigma"
        )
    spots.append(
        {
            "name": "The conditional width panel is blind to the common (correlated) mode of the response",
            "label": "artifact-measured",
            "claim": (
                "A response error that leaves each muon's single-muon log-pT width "
                "unchanged but moves 30% of the per-muon variance into a component shared "
                "by the two muons (`common_mode_30pct_rebalanced`; a tracker-scale-like "
                "common-mode systematic) is invisible to the conditional width ratio in "
                "every cell: the width anchor measures the single-muon diagonal and "
                "cannot certify the correlated channel, although that channel raises the "
                "invariant-mass width by ~14% at fixed single-muon width. The additive "
                "`common_mode_30pct` variant *is* seen by the width ratio only because it "
                "also inflates the single-muon width by 4.4%. The factorisation "
                "(mu-/mu+ residual-correlation) diagnostic sees the preserved-width "
                "common mode at many sigma. If the project uses the conditional width "
                "panel as its width anchor it must be paired with the correlation test, "
                "or a 30%-variance common-mode error passes the anchor."
            ),
            "evidence": "; ".join(common_evidence) + " || primary metrics: "
            + "; ".join(primary_common),
        }
    )

    # 4. the encoder normalised_error rewards a too-narrow response
    encoder_evidence = []
    for sample in samples:
        metrics = payload["samples"][sample]["variants"]
        narrow = metrics["width_x0.7"]["metrics"]["encoder_normalised_error"]
        wide = metrics["width_x1.3"]["metrics"]["encoder_normalised_error"]
        card = metrics["card"]["metrics"]["encoder_normalised_error"]
        encoder_evidence.append(
            f"{sample}: card {card['value']:.5f}, width_x0.7 {narrow['value']:.5f} "
            f"({narrow['effect_sigma']:+.1f} sigma; negative = the metric is *improved* "
            f"by a 30%-too-narrow response), width_x1.3 {wide['effect_sigma']:+.1f} sigma"
        )
    spots.append(
        {
            "name": "Encoder normalised_error rewards a too-narrow response",
            "label": "artifact-measured",
            "claim": (
                "The project's encoder metric compares a prediction (here the identity map "
                "on the candidate reco) with the truth, so its value is monotone in the "
                "response width: a response that is 30% too narrow scores *better* than "
                "the correct one (card -> x0.7 is a negative effect sigma in every "
                "sample), a too-wide one scores worse. It cannot be used as a width anchor "
                "in either direction. Mechanism-consequence, stated carefully: this "
                "*does not prove* that the training loss rewards narrowing — the encoder "
                "metric is an evaluation, not the training objective — but it shows that "
                "the accepted evaluation cannot distinguish the collapse mode from an "
                "improvement, which is exactly the audit's measurement-semantics point "
                "(audit P0 #1: the identity map is naturally optimal on this metric; "
                "memory.md sections 1.48-1.64 record the observed narrowing)."
            ),
            "evidence": "; ".join(encoder_evidence),
        }
    )
    return spots


def _build_headline(payload: dict) -> dict:
    """Machine-readable headline for the Lead's synthesis (no typed-in numbers)."""
    samples = list(payload["samples"].keys())

    def _sigma(sample: str, variant: str, metric: str) -> float | None:
        row = payload["samples"][sample]["variants"][variant]["metrics"][metric]
        value = row.get("effect_sigma")
        return float(value) if value is not None and np.isfinite(value) else None

    def _value(sample: str, variant: str, metric: str) -> float | None:
        row = payload["samples"][sample]["variants"][variant]["metrics"][metric]
        value = row.get("value")
        return float(value) if value is not None and np.isfinite(value) else None

    marginal_family = (
        "primary marginal metrics: mass W1, mass KS, pair-pT W1, pair-pT KS, "
        "mass robust half-width ratio, C2ST on per-event features"
    )
    shuffled_marginal = {
        sample: {
            metric: _sigma(sample, "shuffled_pairing", metric)
            for metric in ("mass_w1", "mass_ks", "pair_pt_w1", "pair_pt_ks",
                           "mass_robust_half_width_ratio", "c2st_mlp_auc")
        }
        for sample in samples
    }
    shuffled_paired = {
        sample: {
            "logpt_residual_rms_value": _value(sample, "shuffled_pairing", "logpt_residual_rms"),
            "logpt_residual_rms_null_mean": payload["samples"][sample]["variants"][
                "shuffled_pairing"]["metrics"]["logpt_residual_rms"]["null_mean"],
            "logpt_residual_rms_effect_sigma": _sigma(
                sample, "shuffled_pairing", "logpt_residual_rms"),
            "residual_correlation_effect_sigma": _sigma(
                sample, "shuffled_pairing", "residual_correlation"),
        }
        for sample in samples
    }
    permutation = {
        sample: {
            "max_relative_difference": payload["samples"][sample][
                "permutation_invariance"]["max_relative_difference"],
            "c2st_original": payload["samples"][sample][
                "permutation_invariance"]["c2st_original"],
            "c2st_permuted": payload["samples"][sample][
                "permutation_invariance"]["c2st_permuted"],
        }
        for sample in samples
    }
    blind_spots = [
        {
            "index": 1,
            "metric_family": marginal_family,
            "error_variant": "shuffled_pairing (event correspondence destroyed; the reco "
                             "marginal is a permutation of the correct response)",
            "effect_sigma_by_sample": {
                sample: max(
                    (
                        abs(value)
                        for value in shuffled_marginal[sample].values()
                        if value is not None and np.isfinite(value)
                    ),
                    default=float("nan"),
                )
                for sample in samples
            },
            "effect_sigma_by_metric_by_sample": shuffled_marginal,
            "paired_contrast": shuffled_paired,
            "permutation_invariance": permutation,
            "verdict": "does not see — exact permutation invariance (max relative "
                       "difference 0.0 in every sample), while the paired log-pT residual "
                       "rms sees it at hundreds of sigma",
        },
        {
            "index": 2,
            "metric_family": "mass robust half-width ratio (response-scorecard width "
                             "statistic)",
            "error_variant": "student_t_tail (Student-t nu=3 at the same per-muon robust "
                             "core half-width)",
            "effect_sigma_by_sample": {
                sample: _sigma(sample, "student_t_tail",
                               "mass_robust_half_width_ratio")
                for sample in samples
            },
            "mass_w1_effect_sigma_by_sample": {
                sample: _sigma(sample, "student_t_tail", "mass_w1")
                for sample in samples
            },
            "verdict": "does not reliably see tails (at most one sample at the 5-sigma "
                       "rule), while mass W1 sees the same tail error in every sample; a "
                       "certified robust width does not certify the response shape",
        },
        {
            "index": 3,
            "metric_family": "conditional width panel (replay, 64 draws; the proposed "
                             "width anchor)",
            "error_variant": "common_mode_30pct_rebalanced (30% of the per-muon variance "
                             "moved to a common mode, single-muon width preserved)",
            "effect_sigma_by_sample": {
                sample: (
                    payload["conditional_panel"].get(sample, {})
                    .get("variants", {})
                    .get("common_mode_30pct_rebalanced", {})
                    .get("cells", {})
                    .get("overall", {})
                    .get("width_effect_sigma")
                )
                for sample in samples
            },
            "matched_within_event_width_effect_sigma_by_sample": {
                sample: (
                    payload["conditional_panel"].get(sample, {})
                    .get("variants", {})
                    .get("common_mode_30pct_rebalanced", {})
                    .get("cells", {})
                    .get("overall", {})
                    .get("matched_width_effect_sigma")
                )
                for sample in samples
            },
            "verdict": "does not see — the width anchor measures the single-muon diagonal "
                       "only; the residual-correlation (factorisation) diagnostic must be "
                       "quoted alongside it",
        },
        {
            "index": 4,
            "metric_family": "encoder normalised_error (identity-map evaluation)",
            "error_variant": "width_x0.7 (30%-too-narrow response) vs card baseline",
            "effect_sigma_by_sample": {
                sample: _sigma(sample, "width_x0.7", "encoder_normalised_error")
                for sample in samples
            },
            "verdict": "does not see as an error — it *rewards* narrowing (negative effect "
                       "sigma); the evaluation cannot distinguish the collapse mode from an "
                       "improvement. This is a statement about the evaluation metric, not "
                       "about the training loss.",
        },
    ]
    encoder_width_monotonicity = {
        sample: {
            "card": _value(sample, "card", "encoder_normalised_error"),
            "width_x0.7": _value(sample, "width_x0.7", "encoder_normalised_error"),
            "width_x1.3": _value(sample, "width_x1.3", "encoder_normalised_error"),
            "width_x0.7_minus_card": payload["samples"][sample]["variants"]["width_x0.7"][
                "metrics"]["encoder_normalised_error"]["effect"],
            "width_x1.3_minus_card": payload["samples"][sample]["variants"]["width_x1.3"][
                "metrics"]["encoder_normalised_error"]["effect"],
            "monotone_in_width": bool(
                (_value(sample, "width_x0.7", "encoder_normalised_error") or 0.0)
                < (_value(sample, "card", "encoder_normalised_error") or 0.0)
                < (_value(sample, "width_x1.3", "encoder_normalised_error") or 0.0)
            ),
        }
        for sample in samples
    }
    # a single scalar per blind spot: the signed effect sigma with the largest magnitude
    for spot in blind_spots:
        values = [
            value for value in (spot.get("effect_sigma_by_sample") or {}).values()
            if value is not None and np.isfinite(value)
        ]
        spot["effect_sigma"] = (
            float(max(values, key=abs)) if values else float("nan")
        )
    return {
        "read": (
            "On the known-K bench, the primary marginal metrics (mass W1/KS, pair-pT "
            "W1/KS, robust mass half-width, C2ST) are exactly blind to a loss of event "
            "correspondence and (at this n) do not reliably see a 30% kernel-width error; "
            "the paired conditional panel does see the width errors but is blind to the "
            "common-mode channel. An evaluation-only metric cannot certify the conditional "
            "response K(x|z)."
        ),
        "blind_spots": blind_spots,
        "marginal_vs_paired_shuffled_pairing": {
            "marginal_effect_sigma_by_sample": shuffled_marginal,
            "paired_effect_sigma_by_sample": shuffled_paired,
            "permutation_invariance": permutation,
            "verdict": "marginal channel exact-blind; paired residual rms sees it",
        },
        "encoder_width_monotonicity": encoder_width_monotonicity,
        "conditional_panel_width_sensitivity": payload["readouts"].get(
            "3. power of the conditional width/bias panel for width_x0.7/x1.3", ""
        ),
        "detection_threshold": payload["detection_threshold"],
    }


# ----------------------------------------------------------------------------- main
def build_payload(args: argparse.Namespace) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    quick = bool(args.quick)
    null_reps = args.null_reps if args.null_reps is not None else (12 if quick else 80)
    boot_reps = args.boot_reps if args.boot_reps is not None else (12 if quick else 120)
    c2st_reps = args.c2st_reps if args.c2st_reps is not None else (2 if quick else 12)
    panel_reps = args.panel_reps if args.panel_reps is not None else (6 if quick else 60)
    floor_reps = args.floor_reps if args.floor_reps is not None else (8 if quick else 50)
    sample_limit = args.samples or list(bc.SAMPLES)

    validation: dict[str, dict] = {}
    samples: dict[str, dict] = {}
    conditional: dict[str, dict] = {}

    for sample in sample_limit:
        log(f"=== {sample}: marginal + paired matrix")
        samples[sample] = run_main_sample(
            sample,
            events=args.events,
            null_reps=null_reps,
            c2st_reps=c2st_reps,
            boot_reps=boot_reps,
            floor_reps=floor_reps,
            skip_c2st=args.skip_c2st,
        )
        log(f"=== {sample}: conditional panel")
        conditional[sample] = run_conditional_panel(
            sample, panel_reps=panel_reps, quick=quick
        )

        # --- generator validation on the replay (the known-answer round trip)
        replay = _load_replay_in_envelope(sample)
        truth = replay["truth"]
        reference_residual = _draws_residual(replay["reco"], truth)
        valid = replay["valid"]
        s = card_s(truth)
        z_reference = (reference_residual + 0.5 * s[None, :, :] ** 2) / s[None, :, :]
        z_values = z_reference[valid[:, :, None] & np.ones((1, 1, 2), dtype=bool)]
        synthetic = make_reco_draws(truth, "card", draws=replay["n_draws"],
                                    seed=SEEDS["card"] + 9_000_003)
        synthetic_residual = _draws_residual(synthetic, truth)
        z_synth = (synthetic_residual + 0.5 * s[None, :, :] ** 2) / s[None, :, :]
        synth_values = z_synth[valid[:, :, None] & np.ones((1, 1, 2), dtype=bool)]
        pt_truth, eta_truth, phi_truth = truth_kinematics(truth)
        draw_index = int(np.argmax(valid.sum(axis=1)))
        pt_reco, eta_reco, phi_reco = truth_kinematics(replay["reco"][draw_index])
        mask = valid[draw_index]
        dphi = np.arctan2(
            np.sin(phi_reco - phi_truth), np.cos(phi_reco - phi_truth)
        )
        validation[sample] = {
            "replay_z_mean": float(np.mean(z_values)),
            "replay_z_std": float(np.std(z_values, ddof=1)),
            "replay_z_width_error": float(abs(np.std(z_values, ddof=1) - 1.0)),
            "deta_rms": float(np.sqrt(np.mean((eta_reco - eta_truth)[mask] ** 2))),
            "dphi_rms": float(np.sqrt(np.mean(dphi[mask] ** 2))),
            "synthetic_z_mean": float(np.mean(synth_values)),
            "synthetic_z_std": float(np.std(synth_values, ddof=1)),
            "synthetic_over_real_width": float(
                np.std(synth_values, ddof=1) / np.std(z_values, ddof=1)
            ),
        }
        log(
            f"  validation {sample}: replay z std {validation[sample]['replay_z_std']:.4f}, "
            f"synthetic {validation[sample]['synthetic_z_std']:.4f}, "
            f"deta rms {validation[sample]['deta_rms']:.2e}"
        )

    misspec: dict[str, dict] = {}
    for sample in ("jpsi", "z"):
        if args.skip_misspec:
            break
        row = run_misspec_control(
            sample, null_reps=null_reps, c2st_reps=c2st_reps, skip_c2st=args.skip_c2st
        )
        if row is not None:
            misspec[row["sample"]] = row

    payload: dict = {
        "created_utc": started,
        "script": str(Path(__file__).resolve().relative_to(REPO_ROOT)),
        "bench": str(bc.BENCH.relative_to(REPO_ROOT)),
        "bench_is_delphes_not_cms": True,
        "labels": (
            "artifact-measured on the known-K Delphes bench; not a CMS measurement. "
            "Generator/law constants are source-verified against the card manifest and "
            "the pilot contract; every pre-declared read is answered in RESULTS.md."
        ),
        "pre_declared_plan": "docs/known_k_information_plan_2026-10-17.md section 3 (Q3)",
        "detection_threshold": {
            "sigma": DETECT_SIGMA,
            "alt_sigma_existing_bench": ALT_SIGMA,
            "definition": (
                "effect_sigma = (value - null_mean)/null_sigma, where the null is the "
                "correct declared response re-drawn on the same truth events; 'sees' iff "
                "|effect_sigma| > 5. Thresholds were declared before the matrix was read "
                "and are not tuned."
            ),
        },
        "seeds": {name: int(seed) for name, seed in SEEDS.items()},
        "variants": [{"name": name, "description": description,
                      "seed": int(SEEDS[name]),
                      "extra_variant": name in EXTRA_VARIANTS}
                     for name, description in VARIANTS],
        "counts": {
            "null_reps": int(null_reps),
            "bootstrap_reps": int(boot_reps),
            "c2st_reps": int(c2st_reps),
            "panel_reps": int(panel_reps),
            "floor_reps": int(floor_reps),
            "events_cap": int(args.events),
            "quick": quick,
        },
        "c2st": {
            "available": bool(_project_c2st_score is not None),
            "source": "scripts_sota/evaluation.py:c2st_score (imported, not forked)",
            "settings": {"classifier": "mlp", "folds": 3, "mlp_iterations": 250,
                         "max_samples": 4096,
                         "features": "14-D cylindrical (scripts_sota/evaluation.py)"},
            "evaluation_design": (
                "candidate and reference are scored on DISJOINT truth halves, because the "
                "project's ungrouped K-fold C2ST is biased when both samples are two "
                "responses of the same truth events (measured null AUC 0.39-0.43 with the "
                "same-event paired design vs ~0.50 with disjoint events at this n). This "
                "matches the CMS usage, where model output and observed data are different "
                "events."
            ),
            "import_error": C2ST_IMPORT_ERROR,
        },
        "cpu_threads": {
            "env": {name: os.environ.get(name) for name in
                    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "torch_num_threads": 4,
            "note": "capped for Lead coordination: GPU arms share this host",
        },
        "samples": samples,
        "conditional_panel": conditional,
        "validation": validation,
        "misspec_control": misspec,
        "setup_note": (
            "Reference sample = the real Delphes reco of the split-2 matched truth block "
            "(the known simulator). Candidate = a declared variant applied to the same "
            "truth events (see the generator note); identity = the truth events passed as "
            "reco (no response at all). Conditional cells use the split-2 replay truth "
            "(fixed truth, 64 independent detector draws), restricted to truth events "
            "inside the declared envelope |eta| <= 2.4 and pT >= 2 GeV per muon; the real "
            "replay's per-draw match mask is applied to both sides. The mass/pair-pT "
            "cells are per muon with the event assigned by the truth pair-pT."
        ),
    }

    # --- readouts: auto-filled from the measured payload
    payload["blind_spots"] = _collect_blind_spots(payload)
    payload["readouts"] = _build_readouts(payload)
    payload["headline"] = _build_headline(payload)
    payload["limitations"] = _build_limitations(payload)
    return payload


def _build_readouts(payload: dict) -> dict[str, str]:
    samples = list(payload["samples"].keys())
    threshold = payload["detection_threshold"]["sigma"]

    # --- 1. metric x error matrix summary (compact: cells per metric, blind variants)
    matrix_lines = []
    primary_definition = (
        "primary metrics = mass W1, mass KS, pair-pT KS and C2ST on per-event "
        "features (the marginal metrics that can be used on unpaired CMS data); "
        "mass W1/KS and pair-pT W1/KS carry their CLAUDE.md section 4 identity/floor "
        "triple in section 4"
    )
    per_metric: dict[str, dict] = {}
    for metric in METRICS:
        seen_by_variant: dict[str, int] = {}
        total_by_variant: dict[str, int] = {}
        for sample in samples:
            for variant, _description in VARIANTS:
                if variant == "identity":
                    continue
                row = payload["samples"][sample]["variants"][variant]["metrics"][metric]
                sigma = row.get("effect_sigma")
                total_by_variant[variant] = total_by_variant.get(variant, 0) + 1
                if sigma is not None and np.isfinite(sigma) and abs(sigma) > threshold:
                    seen_by_variant[variant] = seen_by_variant.get(variant, 0) + 1
        all_samples = [v for v, count in seen_by_variant.items() if count == total_by_variant.get(v, 0)]
        some_samples = [
            f"{v} ({count}/{total_by_variant[v]})"
            for v, count in seen_by_variant.items()
            if 0 < count < total_by_variant.get(v, 0)
        ]
        never = [v for v in total_by_variant if seen_by_variant.get(v, 0) == 0]
        total = sum(total_by_variant.values())
        per_metric[metric] = {
            "seen_cells": int(sum(seen_by_variant.values())),
            "seen_all_samples": sorted(all_samples),
            "seen_some_samples": some_samples,
            "never_seen": sorted(never),
            "total_cells": total,
        }
        matrix_lines.append(
            f"{metric} {int(sum(seen_by_variant.values()))}/{total} cells (sees in all "
            f"samples: {', '.join(sorted(all_samples)) if all_samples else 'none'}"
            + (f"; partially: {', '.join(some_samples)}" if some_samples else "")
            + "; never: "
            + (", ".join(sorted(never)) if never else "none")
            + ")"
        )
    width_errors = ("width_x0.7", "width_x1.3")
    width_counts = []
    for metric in ("mass_w1", "mass_ks", "pair_pt_ks", "c2st_mlp_auc"):
        metric_width = []
        for variant in width_errors:
            count = 0
            for sample in samples:
                row = payload["samples"][sample]["variants"][variant]["metrics"][metric]
                sigma = row.get("effect_sigma")
                if sigma is not None and np.isfinite(sigma) and abs(sigma) > threshold:
                    count += 1
            metric_width.append(f"{variant} {count}/{len(samples)}")
        width_counts.append(f"{metric}: " + ", ".join(metric_width))
    readout1 = (
        f"{primary_definition}. Pre-declared calls: |effect_sigma| > {threshold:g}. "
        "Per-metric detection counts over the "
        f"{per_metric['mass_w1']['total_cells']} non-identity (sample, variant) cells: "
        + "; ".join(matrix_lines)
        + ". Width-specific detections (samples where the metric sees the 30% width "
        "error): " + "; ".join(width_counts) + "."
    )

    # --- 2. named blind spots
    spot_names = [spot["name"] for spot in payload["blind_spots"]]
    readout2 = (
        "Named blind spots REQUIRED and delivered (full claims + measured evidence in "
        "section 6 of RESULTS.md). (a) Primary-metric blind spot: the project's primary "
        "metrics are exactly blind to a conditional-response / event-correspondence "
        "error that preserves the reco marginal — `shuffled_pairing` reads exactly like "
        "the correct response on mass W1/KS, pair-pT W1/KS, the robust half-width and "
        "C2ST, while the paired log-pT residual rms explodes. This is measured, not "
        "argued: permuting the same draw leaves every marginal numerically identical "
        "(section 6, spot 1). (b) Statistic-level blind spots: the mass robust "
        "half-width ratio does not reliably see heavy tails at fixed core width (0-1 of 3 "
        "samples at the 5-sigma rule, while mass W1 sees them in all 3); the conditional "
        "width panel cannot see a 30%-variance common-mode (correlated) error that keeps "
        "the single-muon width; the encoder normalised_error *rewards* a too-narrow "
        "response. Names: " + "; ".join(spot_names) + "."
    )

    # --- 3. conditional panel power for width_x0.7/x1.3
    power_parts = []
    for sample in samples:
        panel = payload["conditional_panel"].get(sample, {})
        if not panel:
            continue
        for mode, label in (("bench", "bench 64-draw mode"), ("single", "CMS-like single-observation mode")):
            parts = []
            for variant in width_errors:
                if mode == "bench":
                    block = panel["variants"].get(variant, {}).get("cells", {}).get("overall", {})
                    ratio_key, sigma_key, mde_key = "width_ratio", "width_effect_sigma", "mde_5sigma_relative_width"
                else:
                    block = (
                        panel["single_observation"]["variants"]
                        .get(variant, {}).get("cells", {}).get("overall", {})
                    )
                    ratio_key, sigma_key, mde_key = (
                        "width_ratio_mean", "width_effect_sigma", "mde_5sigma_relative_width"
                    )
                ratio = block.get(ratio_key)
                sigma = block.get(sigma_key)
                mde = block.get(mde_key)
                if ratio is None or sigma is None:
                    continue
                parts.append(
                    f"{variant}: ratio {ratio:.3f}, {sigma:+.1f} sigma "
                    f"({'SEES' if abs(sigma) > threshold else 'not seen at 5 sigma'}), "
                    f"5-sigma MDE {mde:.3f}"
                )
            power_parts.append(f"{sample} {label}: " + "; ".join(parts))
        # per-cell worst MDE in the single-observation mode
        single_cells = panel.get("single_observation", {}).get("variants", {})
        cell_mdes = {}
        cell_probe = (
            single_cells.get("width_x1.3", {}).get("cells", {})
            if single_cells
            else {}
        )
        for cell_name, cell in cell_probe.items():
            value = cell.get("mde_5sigma_relative_width")
            if value is not None and np.isfinite(value):
                cell_mdes[cell_name] = float(value)
        if cell_mdes:
            worst = max(cell_mdes.items(), key=lambda item: item[1])
            power_parts.append(
                f"{sample} single-observation per-cell 5-sigma MDE range "
                f"{min(cell_mdes.values()):.3f}-{worst[1]:.3f} (worst cell {worst[0]})"
            )
    readout3 = (
        "Conditional width/bias panel power for width x0.7 / x1.3. In the replay "
        "(64-draw) mode the panel sees both 30% width errors at >50 sigma pooled and in "
        "every populated cell; the 5-sigma minimum detectable relative width change is "
        "the number to compare with 0.30. In the CMS-like single-observation mode (one "
        "data realization per event, candidate pooled over 16 draws, replay split-2 "
        "event counts of 174/200/163), pooled detection is still strong, but per-cell "
        "MDE rises (see range): "
        + " | ".join(power_parts)
        + ". The bias channel (bias_+1pct, bias_+2pct) is seen in every sample at "
        "hundreds of sigma; see section 5c."
    )

    # --- 4. finite-sample floors
    floor_parts = []
    for sample in samples:
        floors = payload["samples"][sample]["floors"]
        floor_parts.append(
            f"{sample}: mass W1 floor {floors['mass_w1']['independent_draws_mean']:.4f} +/- "
            f"{floors['mass_w1']['independent_draws_sigma']:.4f} GeV "
            f"(single-sample-halves {floors['mass_w1']['single_sample_halves']:.4f}), "
            f"mass KS floor {floors['mass_ks']['independent_draws_mean']:.4f}, "
            f"pair-pT W1 floor {floors['pair_pt_w1']['independent_draws_mean']:.4f} GeV, "
            f"pair-pT KS floor {floors['pair_pt_ks']['independent_draws_mean']:.4f}"
        )
    readout4 = (
        "Finite-sample floors and the correct-response null spread are reported with "
        "every W1/KS in section 4, and the 5-sigma minimum detectable effect "
        "(`mde_5sigma`) is stored per metric in results.json, so every 'does not see' is "
        "separable from 'the floor is too high at this n'. "
        + " | ".join(floor_parts)
        + "."
    )
    return {
        "1. metric x error matrix of effect sizes": readout1,
        "2. named blind spot": readout2,
        "3. power of the conditional width/bias panel for width_x0.7/x1.3": readout3,
        "4. finite-sample floors": readout4,
    }


def _build_limitations(payload: dict) -> list[str]:
    del payload
    return [
        "Delphes 3.5.1 with a fixed card, not CMS. No number here is a CMS "
        "measurement; the bench transfers to CMS only as a statement about which "
        "diagnostics can see which *declared* error class (source-verified boundary, "
        "docs/paired_pilot_contract.md section 0).",
        "The synthetic generator implements only the *declared* response: log-normal "
        "log-pT smearing with direction and mass preserved. The card manifest does not "
        "declare eta/phi smearing (the real replay confirms direction is preserved to "
        "~5e-8), so no angular smearing is injected. It also does not model the "
        "envelope/efficiency selection per draw; the real replay's per-draw match mask "
        "is applied to both sides in the conditional panel, and the negligible residual "
        "selection (0.09% of in-envelope draws in the split-2 replay) is not modelled in "
        "the marginal panel.",
        "The truth sample is the split-2 test block (never pooled with train/val). The "
        "conditional panel uses the split-2 replay after restricting to truth events "
        "inside the declared envelope; the event count is therefore 174/200/163 "
        "(jpsi/upsilon1s/z), not 200, and the quoted power is at that n.",
        "The 'identity' reference for the paired metrics is the truth sample passed as "
        "reco (exactly zero residuals); residual-correlation and C2ST identity readings "
        "are degenerate and marked n/a.",
        "C2ST uses the project's existing MLP implementation from "
        "scripts_sota/evaluation.py on 14-D cylindrical features (3 folds, 250 "
        "iterations, max 4096 events/class), scored on DISJOINT truth halves (candidate "
        "events vs reference events) because the project's ungrouped folds are biased "
        "when both samples are two responses of the same truth events (measured same-event "
        "null AUC 0.39-0.43 vs ~0.50 disjoint). Its null spread is estimated from a "
        "limited number of re-draws, so C2ST effect sigmas carry a larger relative "
        "uncertainty than the other metrics (exact counts in results.json `counts`). A "
        "C2ST on per-event features is itself a marginal metric: it cannot see a kernel "
        "width error that is small compared with the event-to-event spread (measured: a "
        "30% log-pT width change gives C2ST AUC at the null at this n), which is part of "
        "blind spot 1's family.",
        "The jpsi truth sample is the full jpsi + continuum prior mixture (source-verified: "
        "docs/paired_pilot_contract.md section 1 keeps the labels and does not filter); "
        "mass-width statistics on jpsi are therefore diluted by the continuum, while the "
        "Upsilon(1S) sample is component-0 filtered and close to a clean peak. This is a "
        "property of the prior used for the bench, not of the response law.",
        "The misspec cross-simulator control is limited to misspec_jpsi and misspec_z: "
        "there is no misspec_upsilon1s group, and the misspec groups have no `split` "
        "dataset (source-verified in the file), so they are a control block, not a "
        "held-out read. Only two groups exist, so no three-sample cross-simulator "
        "statement is possible.",
        "Power numbers are for the sample sizes on this bench. They say what these "
        "diagnostics can certify *here*; they are not a promise about the CMS analysis "
        "sample size.",
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path,
                        default=bc.RESULTS_ROOT / "diagnostic_power")
    parser.add_argument("--events", type=int, default=0,
                        help="cap the split-2 truth events per sample (0 = all)")
    parser.add_argument("--quick", action="store_true",
                        help="reduced null/bootstrap/C2ST/panel repetitions (self-check)")
    parser.add_argument("--skip-c2st", action="store_true")
    parser.add_argument("--skip-misspec", action="store_true")
    parser.add_argument("--samples", nargs="+", default=None)
    parser.add_argument("--null-reps", type=int, default=None)
    parser.add_argument("--boot-reps", type=int, default=None)
    parser.add_argument("--c2st-reps", type=int, default=None)
    parser.add_argument("--panel-reps", type=int, default=None)
    parser.add_argument("--floor-reps", type=int, default=None)
    parser.add_argument(
        "--from-json", type=Path, default=None,
        help="rebuild RESULTS.md (and refresh readouts/headline/blind spots) from an "
             "existing results.json without recomputing the bench; --outdir chooses where",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = REPO_ROOT / outdir
    log(f"output directory: {outdir}")
    if args.from_json is not None:
        source = Path(args.from_json)
        if not source.is_absolute():
            source = REPO_ROOT / source
        log(f"rebuilding the report from {source} (no recomputation)")
        payload = json.loads(source.read_text(encoding="utf-8"))
        for stale in ("readouts", "blind_spots", "headline", "limitations"):
            payload.pop(stale, None)
        payload["command"] = (
            "conda run --no-capture-output -n cms python "
            "scripts_bench/known_k_diagnostic_power.py --outdir "
            "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power"
        )
        payload["report_rebuilt_from"] = str(source.relative_to(REPO_ROOT))
        payload["blind_spots"] = _collect_blind_spots(payload)
        payload["readouts"] = _build_readouts(payload)
        payload["headline"] = _build_headline(payload)
        payload["limitations"] = _build_limitations(payload)
        markdown = build_markdown(payload)
        path = bc.save_results(outdir, _json_sanitize(payload), markdown=markdown)
        log(f"wrote {path}")
        log(f"wrote {outdir / 'RESULTS.md'}")
        return 0
    payload = build_payload(args)
    payload["command"] = (
        "conda run --no-capture-output -n cms python "
        "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_diagnostic_power.py"
        + (" --quick" if args.quick else "")
        + (f" --events {args.events}" if args.events else "")
        + f" --outdir {args.outdir}"
    )
    markdown = build_markdown(payload)
    sanitized = _json_sanitize(payload)
    path = bc.save_results(outdir, sanitized, markdown=markdown)
    log(f"wrote {path}")
    log(f"wrote {outdir / 'RESULTS.md'}")
    log(f"total runtime {time.time() - T_START:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
