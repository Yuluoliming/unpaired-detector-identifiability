#!/usr/bin/env python
"""Single source of truth for the 2026-10-17 known-K Delphes bench programme.

Contract, pre-declared reads and file ownership:
``docs/known_k_information_plan_2026-10-17.md``.

Everything that three workstreams must agree on lives here and only here:

* loading the P1a paired Delphes pilot and its grouped splits/replays;
* the 8-coordinate truth/reco convention;
* the project's existing encoder metric (``normalised_error``), copied exactly from
  ``scripts_joint/encoder_inversion_test.py`` so numbers are comparable;
* the reference panel (IDENTITY / GLOBAL SHIFT / MEAN PREDICTOR), with the shift fitted
  on the train split unless a caller explicitly asks for the test-fitted variant;
* the canonical invariant mass (``scripts/physics.py:invariant_mass_np`` with the
  physical muon mass) and the pair observables;
* finite-sample floors and the ``(model - floor) / (identity - floor)`` gauge required by
  ``CLAUDE.md`` section 4;
* the declared-response law of the pilot card (``CARD_AB``), used as the known answer;
* a small JSON/quoting helper and a results-directory schema.

Bench boundary (``docs/paired_pilot_contract.md`` section 0): this is **Delphes 3.5.1**
with a fixed card. It is a known simulator, not CMS. Nothing measured here is a CMS
measurement, and a model agreeing with it is evidence about the simulator only.

Truth convention (file attributes of the pilot): post-FSR bare muons, mu- first,
mu+ second, ``(px, py, pz, E)`` in GeV, ``float32``. Event selection used throughout is
``match_status == 0`` (both muons matched into ``|eta| <= 2.4`` and ``pT >= 2 GeV``); the
truth marginal is therefore the *accepted* prior, not the full prior.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from physics import invariant_mass_np  # noqa: E402

BENCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
SAMPLES = ("jpsi", "upsilon1s", "z")
REPLAY_SAMPLES = ("replay_jpsi", "replay_upsilon1s", "replay_z")
REPLAY_PARENT = {
    "replay_jpsi": "jpsi",
    "replay_upsilon1s": "upsilon1s",
    "replay_z": "z",
}
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = 0, 1, 2
SPLIT_NAMES = {SPLIT_TRAIN: "train", SPLIT_VAL: "val", SPLIT_TEST: "test"}
MATCHED = 0
MUON_MASS_GEV = 0.1056583745
MUON_MASSES = (MUON_MASS_GEV, MUON_MASS_GEV)

# Declared card response: log(pT_reco/pT_true) ~ N(-s^2/2, s^2),
# s^2 = log(1 + r^2), r = sqrt(a^2 + (b pT)^2), per |eta| bin.
# Source: docs/paired_pilot_contract.md section 2 (card manifest in cards/delphes).
CARD_AB: tuple[tuple[float, float, float, float], ...] = (
    # eta_low, eta_high, a, b
    (0.0, 0.5, 0.010, 1.0e-4),
    (0.5, 1.5, 0.015, 1.5e-4),
    (1.5, 2.5, 0.025, 3.5e-4),
)

RESULTS_ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "bench_information"


# --------------------------------------------------------------------------- loading
def load_block(sample: str, split: int | None = None) -> dict[str, Any]:
    """Matched (truth, reco) pairs of one sample, optionally one split.

    Returns a dict with ``truth`` (n, 8), ``reco`` (n, 8), ``row_index`` (n,),
    ``component_id`` (n,), ``split`` (n,) and ``sample``. Rows are the intersection of
    ``match_status == 0`` and finite coordinates. Raises on group leakage at load time
    (a ``row_index`` appearing in two splits) because every downstream read assumes it.
    """
    if sample not in SAMPLES:
        raise KeyError(f"unknown sample {sample!r}; expected one of {SAMPLES}")
    if split is not None and split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}")
    with h5py.File(BENCH, "r") as handle:
        group = handle[sample]
        truth = np.asarray(group["truth"][:], dtype=np.float64).reshape(-1, 8)
        reco = np.asarray(group["reco"][:], dtype=np.float64).reshape(-1, 8)
        status = np.asarray(group["match_status"][:])
        splits = np.asarray(group["split"][:])
        row_index = np.asarray(group["row_index"][:], dtype=np.int64)
        component = (
            np.asarray(group["component_id"][:])
            if "component_id" in group
            else np.full(len(splits), -1, dtype=np.int16)
        )
    _assert_no_group_leakage(sample, row_index, splits)
    keep = (status == MATCHED) & np.isfinite(reco).all(axis=1) & np.isfinite(truth).all(axis=1)
    if split is not None:
        keep &= splits == split
    return {
        "sample": sample,
        "split": split,
        "split_name": SPLIT_NAMES.get(split) if split is not None else "all",
        "truth": truth[keep],
        "reco": reco[keep],
        "row_index": row_index[keep],
        "component_id": component[keep],
        "n": int(keep.sum()),
        "n_total_rows": int(len(splits)),
    }


def _assert_no_group_leakage(sample: str, row_index: np.ndarray, splits: np.ndarray) -> None:
    seen: dict[int, int] = {}
    for row, split in zip(row_index.tolist(), splits.tolist()):
        previous = seen.setdefault(int(row), int(split))
        if previous != int(split):
            raise RuntimeError(
                f"group leakage in {sample}: row_index {row} appears in splits "
                f"{previous} and {split}"
            )


def load_splits(sample: str) -> dict[str, dict[str, Any]]:
    """The three disjoint split blocks of one sample, keyed by split name."""
    blocks = {name: load_block(sample, split) for split, name in SPLIT_NAMES.items()}
    _assert_disjoint_rows(blocks)
    return blocks


def _assert_disjoint_rows(blocks: dict[str, dict[str, Any]]) -> None:
    sets = {name: set(block["row_index"].tolist()) for name, block in blocks.items()}
    for left in sets:
        for right in sets:
            if left >= right:
                continue
            overlap = sets[left] & sets[right]
            if overlap:
                raise RuntimeError(f"row_index overlap between {left} and {right}: {len(overlap)}")


def load_replay(sample: str, split: int = SPLIT_TEST) -> dict[str, Any]:
    """Fixed-truth replay: ``reco`` is (draws, n, 8) and ``status`` (draws, n).

    Elements are kept in the raw wide form; call ``replay_matched_mask`` to select
    detector draws that matched on both muons and ``replay_observable`` for a per-draw
    1-D observable.
    """
    key = f"replay_{sample}" if sample in SAMPLES else sample
    if key not in REPLAY_SAMPLES:
        raise KeyError(f"unknown replay group {key!r}")
    with h5py.File(BENCH, "r") as handle:
        group = handle[key]
        truth = np.asarray(group["truth"][:], dtype=np.float64).reshape(-1, 8)
        raw_reco = np.asarray(group["reco"][:], dtype=np.float64)
        reco = raw_reco.reshape(raw_reco.shape[0], raw_reco.shape[1], 8)
        status = np.asarray(group["match_status"][:])
        row_index = np.asarray(group["row_index"][:], dtype=np.int64)
        splits = np.asarray(group["split"][:])
    keep_events = splits == split if split is not None else np.ones(len(splits), bool)
    return {
        "sample": key,
        "parent": REPLAY_PARENT[key],
        "truth": truth[keep_events],
        "reco": reco[:, keep_events, :],
        "status": status[:, keep_events],
        "row_index": row_index[keep_events],
        "n_draws": int(reco.shape[0]),
    }


def replay_matched_mask(replay: dict[str, Any]) -> np.ndarray:
    """(draws, n) mask: matched on both muons AND finite reco coordinates."""
    status = np.asarray(replay["status"])
    finite = np.isfinite(replay["reco"]).all(axis=2)
    return (status == MATCHED) & finite


# ------------------------------------------------------------------------ coordinates
@dataclass(frozen=True)
class Standardizer:
    """Per-coordinate affine standardisation fitted on a single array."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        values = np.asarray(values, dtype=np.float64)
        scale = values.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return cls(mean=values.mean(axis=0), scale=scale)

    @classmethod
    def fit_pooled(cls, *arrays: np.ndarray) -> "Standardizer":
        return cls.fit(np.concatenate([np.asarray(a, dtype=np.float64) for a in arrays], axis=0))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.scale

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.scale + self.mean


def truth_scale(truth: np.ndarray) -> np.ndarray:
    """Per-coordinate truth spread used by the project's normalised error (ddof=0)."""
    values = np.asarray(truth, dtype=np.float64)
    scale = values.std(axis=0)
    return np.where(scale > 1e-12, scale, 1.0)


def normalised_error(prediction: np.ndarray, target: np.ndarray, scale: np.ndarray) -> float:
    """Per-coordinate difference RMS divided by the target sample's own spread.

    Bit-for-bit the definition in ``scripts_joint/encoder_inversion_test.py``:
    1.0 means "no better than predicting the truth sample's mean".
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    return float(np.sqrt(np.mean(((prediction - target) / scale) ** 2)))


def reference_panel(train: dict[str, Any], test: dict[str, Any]) -> dict[str, Any]:
    """IDENTITY / GLOBAL SHIFT / MEAN PREDICTOR normalised errors on a test block.

    ``scale`` is the **test block's own truth spread**, matching
    ``scripts_joint/encoder_inversion_test.py`` exactly (the committed numbers are quoted
    in that convention). ``global_shift`` is fitted on the TRAIN block (the honest
    baseline); the test-fitted variant is returned as ``global_shift_test_fit`` only so
    that legacy numbers can be compared on their own convention.
    """
    truth = test["truth"]
    reco = test["reco"]
    scale = truth_scale(truth)
    identity = normalised_error(reco, truth, scale)
    shift = (train["truth"] - train["reco"]).mean(axis=0)
    shift_train = normalised_error(reco + shift, truth, scale)
    shift_test = (test["truth"] - test["reco"]).mean(axis=0)
    shift_test_fit = normalised_error(reco + shift_test, truth, scale)
    mean_pred = np.broadcast_to(train["truth"].mean(axis=0), truth.shape)
    mean_predictor = normalised_error(mean_pred, truth, scale)
    return {
        "n_test": int(len(truth)),
        "scale": scale.tolist(),
        "identity": identity,
        "global_shift": shift_train,
        "global_shift_test_fit": shift_test_fit,
        "global_shift_vector": shift.tolist(),
        "mean_predictor": mean_predictor,
    }


# ------------------------------------------------------------------- observables
def mass_of(events: np.ndarray) -> np.ndarray:
    """Pair invariant mass [GeV] of [N, 8] ``[p4-, p4+]`` arrays, physical muons.

    Uses the project's single canonical implementation
    (``scripts/physics.py:invariant_mass_np``, stable decomposition). The stable form
    ignores the stored energy columns and is cancellation-free; that is the project's
    documented convention for the muon channel.
    """
    values = np.asarray(events, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 8:
        raise ValueError(f"mass_of expects [N, 8], got {values.shape}")
    if len(values) == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(invariant_mass_np(values, daughter_masses=MUON_MASSES), dtype=np.float64)


def pair_pt(events: np.ndarray) -> np.ndarray:
    """Transverse momentum [GeV] of the dimuon system, ``|pT(mu-)+pT(mu+)|``."""
    values = np.asarray(events, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 8:
        raise ValueError(f"pair_pt expects [N, 8], got {values.shape}")
    px = values[:, 0] + values[:, 4]
    py = values[:, 1] + values[:, 5]
    return np.hypot(px, py)


def muon_pt(events: np.ndarray) -> np.ndarray:
    """(N, 2) muon transverse momenta, mu- then mu+."""
    values = np.asarray(events, dtype=np.float64)
    return np.stack(
        [np.hypot(values[:, 0], values[:, 1]), np.hypot(values[:, 4], values[:, 5])],
        axis=1,
    )


def muon_eta(events: np.ndarray) -> np.ndarray:
    """(N, 2) muon pseudorapidities, mu- then mu+ (massless convention)."""
    values = np.asarray(events, dtype=np.float64)
    pz = np.stack([values[:, 2], values[:, 6]], axis=1)
    pt = muon_pt(events)
    safe = np.where(pt > 0.0, pt, np.nan)
    return np.arcsinh(pz / safe)


def per_muon_logpt_residual(truth: np.ndarray, reco: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) ``log(pT_reco / pT_truth)`` and (N, 2) truth |eta|, one column per muon."""
    truth_pt = muon_pt(truth)
    reco_pt = muon_pt(reco)
    with np.errstate(divide="ignore", invalid="ignore"):
        residual = np.log(reco_pt / truth_pt)
    return residual, np.abs(muon_eta(truth))


def card_sigma_logpt(eta: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """Declared per-muon log-pT resolution of the pilot card at ``(|eta|, pT)``.

    ``s = sqrt(log(1 + r^2))`` with ``r = sqrt(a^2 + (b pT)^2)`` and ``(a, b)`` per
    |eta| bin (``CARD_AB``). This is the KNOWN ANSWER of the simulator.
    """
    eta = np.abs(np.asarray(eta, dtype=np.float64))
    pt = np.asarray(pt, dtype=np.float64)
    out = np.full(np.broadcast(eta, pt).shape, np.nan, dtype=np.float64)
    for low, high, a, b in CARD_AB:
        mask = (eta > low) & (eta <= high)
        radius = np.sqrt(a * a + (b * pt) ** 2)
        out[mask] = np.sqrt(np.log1p(radius[mask] ** 2))
    return out


# ------------------------------------------------------------------------- metrics
def w1_1d(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """One-dimensional Wasserstein-1 distance (empirical CDF integral).

    Uses the average of the empirical quantile functions at ``n_a + n_b`` evenly spaced
    probabilities, which is exact for the empirical measure and handles unequal counts.
    """
    a = np.sort(np.asarray(sample_a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(sample_b, dtype=np.float64).ravel())
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    n = len(a) + len(b)
    grid = (np.arange(n) + 0.5) / n
    return float(np.mean(np.abs(np.quantile(a, grid) - np.quantile(b, grid))))


def ks_1d(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (maximum CDF gap)."""
    a = np.sort(np.asarray(sample_a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(sample_b, dtype=np.float64).ravel())
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.unique(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def robust_half_width(values: np.ndarray) -> float:
    """``(q84 - q16) / 2`` of a 1-D sample; of a collection, over its last axis."""
    array = np.asarray(values, dtype=np.float64)
    q16, q84 = np.quantile(array, [0.16, 0.84], axis=-1)
    return (q84 - q16) / 2.0


def finite_sample_floor(values: np.ndarray, seed: int = 0) -> float:
    """W1 between two disjoint random halves of one sample: the same-distribution floor."""
    array = np.asarray(values, dtype=np.float64).ravel()
    array = array[np.isfinite(array)]
    if len(array) < 4:
        return float("nan")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(array))
    half = len(array) // 2
    return w1_1d(array[order[:half]], array[order[half:2 * half]])


def gauge(model: float, identity: float, floor: float) -> float:
    """``(model - floor) / (identity - floor)``; 1.0 = no better than the input."""
    denominator = identity - floor
    if not np.isfinite(denominator) or abs(denominator) < 1e-15:
        return float("nan")
    return float((model - floor) / denominator)


def mass_w1_gauges(
    truth_events: np.ndarray,
    model_events: np.ndarray,
    seed: int = 0,
) -> dict[str, float]:
    """Mass W1 of ``model`` against truth, with its identity and floor gauges.

    identity = ``mass(truth)`` against ``mass(truth)`` is zero by construction, so the
    informative comparison here is ``truth vs identity(reco)``. This helper takes the
    *truth-side reference* explicitly: pass ``truth_events`` and the candidate; call it
    once with the unmodified reco for the identity value.
    """
    truth_mass = mass_of(truth_events)
    model_mass = mass_of(model_events)
    model_w1 = w1_1d(model_mass, truth_mass)
    floor = finite_sample_floor(truth_mass, seed=seed)
    return {
        "mass_w1": float(model_w1),
        "mass_w1_floor": float(floor),
        "mass_ks": ks_1d(model_mass, truth_mass),
        "model_mass_mean": float(np.nanmean(model_mass)),
        "model_mass_robust_half_width": float(robust_half_width(model_mass)),
        "truth_mass_robust_half_width": float(robust_half_width(truth_mass)),
    }


def bootstrap_ci(
    values: np.ndarray,
    statistic,
    n_boot: int = 400,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, float]:
    """Bootstrap confidence interval of ``statistic(values)`` (percentile method)."""
    array = np.asarray(values)
    if len(array) == 0:
        return {"estimate": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        index = rng.integers(0, len(array), size=len(array))
        try:
            draws.append(float(statistic(array[index])))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue
    if not draws:
        return {"estimate": float(statistic(array)), "low": float("nan"), "high": float("nan")}
    tail = (1.0 - level) / 2.0
    return {
        "estimate": float(statistic(array)),
        "low": float(np.quantile(draws, tail)),
        "high": float(np.quantile(draws, 1.0 - tail)),
    }


def effect_sigma(value: float, floor: float, spread: float) -> float:
    """How many finite-sample sigmas a W1 effect is above the same-distribution floor."""
    if not np.isfinite(spread) or spread <= 0.0:
        return float("nan")
    return float((value - floor) / spread)


# -------------------------------------------------------------------------- output
def markdown_header(title: str, extra: Iterable[str] = ()) -> str:
    stamp = datetime.now(timezone.utc).isoformat()
    lines = [
        f"# {title}",
        "",
        f"*created {stamp}. Bench: `pilot_delphes/paired/delphes_pilot_pairs.h5` "
        "(Delphes 3.5.1, fixed card). Contract: "
        "`docs/known_k_information_plan_2026-10-17.md`.*",
        "",
        "Benches are **Delphes, not CMS**; no number here is a CMS measurement.",
        "",
    ]
    lines.extend(f"* {line}" for line in extra)
    if extra:
        lines.append("")
    return "\n".join(lines)


def save_results(
    output_dir: str | Path,
    payload: dict[str, Any],
    markdown: str | None = None,
    results_name: str = "results.json",
    markdown_name: str = "RESULTS.md",
) -> Path:
    """Write ``results.json`` (and optionally ``RESULTS.md``) into ``output_dir``."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
    body.setdefault("bench", str(BENCH.relative_to(REPO_ROOT)))
    body.setdefault(
        "labels",
        "artifact-measured on the known-K Delphes bench; not a CMS measurement",
    )
    path = directory / results_name
    path.write_text(json.dumps(body, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8")
    if markdown is not None:
        (directory / markdown_name).write_text(markdown, encoding="utf-8")
    return path


def subsample(*arrays: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, ...]:
    """Deterministically take ``n`` rows (without replacement) from each array."""
    if not arrays:
        return ()
    length = len(np.asarray(arrays[0]))
    n = min(int(n), length)
    index = np.random.default_rng(seed).choice(length, size=n, replace=False)
    return tuple(np.asarray(a)[index] for a in arrays)


def as_jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays, Paths and tuples to JSON types."""
    if isinstance(value, dict):
        return {str(key): as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def describe() -> dict[str, Any]:
    """Small provenance block every track should embed in its payload."""
    return {
        "bench": str(BENCH.relative_to(REPO_ROOT)),
        "bench_is_delphes_not_cms": True,
        "samples": list(SAMPLES),
        "splits": SPLIT_NAMES,
        "match_status_required": MATCHED,
        "coordinate_order": "mu- px,py,pz,E; mu+ px,py,pz,E (post-FSR bare muons)",
        "mass": "scripts/physics.py:invariant_mass_np(daughter_masses=muon)",
        "muon_mass_gev": MUON_MASS_GEV,
        "normalised_error": "sqrt(mean(((pred-target)/scale)^2)), scale = evaluation truth std",
    }
