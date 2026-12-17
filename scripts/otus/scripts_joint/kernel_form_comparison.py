#!/usr/bin/env python
"""Can the knee be dropped in favour of the card's own two-parameter law?

The proposal (user, 2026-10-14). The mean-map work established the pattern: when
a free structure is unidentifiable, replacing it with a physical form is what
works. The knee is exactly such a structure - `offset + slope*max(0, pT-knee)`
has a degenerate (knee, slope) pair because every low-mass muon sits BELOW the
knee, so only the Z sample constrains the slope and it does so at a single
effective pT. Selecting the knee by a grid that was still falling at its
boundary (memory section 1.53) is the symptom.

The alternative is the detector's own published form
`sqrt(a^2 + (b pT)^2)`, two parameters per |eta| bin, six in total, no piecewise
term and no knee. It is the standard multiple-scattering-plus-curvature
decomposition, and unlike the knee law it is non-degenerate: at one pT a and b
are still correlated, but across the 4.6 / 7.2 / 39.7 GeV the three samples
populate, the pair separates.

What is compared, all fitted to the SAME measurement (the paired Delphes bench,
per-muon log-pT scatter in (|eta|, pT) bins):

    card    sqrt(a^2 + (b pT)^2)            6 free numbers
    knee    offset + slope*max(0, pT - knee)  13 free numbers (12 + knee)
    base    the shipped kernel, frozen        0 free numbers

with AIC and BIC so the parameter count is priced in.

Run::

    python scripts_joint/kernel_form_comparison.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
                  Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from paired_pilot_audit import kinematics  # noqa: E402

PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
SAMPLES = ("jpsi", "z", "upsilon1s")
# Fine enough to resolve the pT dependence inside each sample, coarse enough to
# keep every bin populated across three samples.
ETA_EDGES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.4]
PT_EDGES = [2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 15.0, 25.0, 45.0]


def measured_table() -> dict:
    """Per-(|eta|, pT) measured per-muon scatter, from the paired bench."""
    rows = []
    with h5py.File(PAIRS, "r") as handle:
        for sample in SAMPLES:
            if sample not in handle:
                continue
            keep = np.flatnonzero(handle[sample]["match_status"][:] == 0)
            truth = handle[sample]["truth"][:][keep].astype(np.float64)
            reco = handle[sample]["reco"][:][keep].astype(np.float64)
            pt, eta = kinematics(truth)
            abs_eta = np.abs(eta)
            residual = np.log(np.hypot(reco[..., 0], reco[..., 1])
                              / np.hypot(truth[..., 0], truth[..., 1])).ravel()
            pt_flat, eta_flat = pt.ravel(), abs_eta.ravel()
            for e_low, e_high in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
                for p_low, p_high in zip(PT_EDGES[:-1], PT_EDGES[1:]):
                    mask = ((eta_flat >= e_low) & (eta_flat < e_high)
                            & (pt_flat >= p_low) & (pt_flat < p_high))
                    if mask.sum() < 200:
                        continue
                    rows.append({
                        "sample": sample,
                        "eta_low": e_low, "eta_high": e_high,
                        "pt_low": p_low, "pt_high": p_high,
                        "pt": float(np.median(pt_flat[mask])),
                        "eta": float(np.median(eta_flat[mask])),
                        "measured": float(np.std(residual[mask])),
                        "n": int(mask.sum()),
                    })
    return rows


def card_model(params: np.ndarray, pt: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """sqrt(a^2 + (b pT)^2), piecewise-constant (a, b) in |eta|."""
    n_bins = len(ETA_EDGES) - 1
    a, b = params[:n_bins], params[n_bins:]
    index = np.clip(np.searchsorted(ETA_EDGES, eta, side="right") - 1, 0, n_bins - 1)
    return np.sqrt(a[index] ** 2 + (b[index] * pt) ** 2)


def knee_model(params: np.ndarray, pt: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """offset + slope*max(0, pT - knee), the shipped form, knee free."""
    n_bins = len(ETA_EDGES) - 1
    offset, slope = params[:n_bins], params[n_bins:2 * n_bins]
    knee = float(params[-1])
    index = np.clip(np.searchsorted(ETA_EDGES, eta, side="right") - 1, 0, n_bins - 1)
    return np.maximum(offset[index] + slope[index] * np.clip(pt - knee, 0.0, None), 1e-6)


def fit(model, initial: np.ndarray, pt, eta, measured, *, bounds=None,
        restarts: int = 12, seed: int = 0) -> tuple[np.ndarray, float]:
    """Plain coordinate descent with random restarts; no scipy dependency."""
    rng = np.random.default_rng(seed)

    def cost(candidate):
        if bounds is not None:
            low, high = bounds
            if np.any(candidate < low) or np.any(candidate > high):
                return np.inf
        predicted = model(candidate, pt, eta)
        return float(np.sum((np.log(predicted) - np.log(measured)) ** 2))

    best_params, best_cost = None, np.inf
    for restart in range(restarts):
        params = initial.copy() if restart == 0 else initial * np.exp(
            rng.normal(0.0, 0.35, initial.shape))
        value = cost(params)
        steps = np.maximum(np.abs(params) * 0.15, 1e-4)
        for _ in range(400):
            improved = False
            for index in range(len(params)):
                for direction in (+1.0, -1.0):
                    trial = params.copy()
                    trial[index] += direction * steps[index]
                    candidate = cost(trial)
                    if candidate < value - 1e-12:
                        params, value = trial, candidate
                        improved = True
            if not improved:
                steps = steps * 0.5
                if steps.max() < 1e-7:
                    break
        if value < best_cost:
            best_params, best_cost = params, value
    return best_params, best_cost


def information_criteria(cost: float, n_points: int, n_params: int) -> dict:
    """AIC/BIC from a Gaussian log-likelihood with the residual variance fitted."""
    # cost is a sum of squared LOG residuals; treat it as chi^2/2 * 2
    chi2 = cost
    dof = max(n_points - n_params, 1)
    sigma2 = chi2 / n_points
    log_likelihood = -0.5 * n_points * (np.log(2 * np.pi * sigma2) + 1.0)
    return {"chi2": float(chi2), "chi2_per_dof": float(chi2 / dof),
            "aic": float(2 * n_params - 2 * log_likelihood),
            "bic": float(n_params * np.log(n_points) - 2 * log_likelihood)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "kernel_form_comparison")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = measured_table()
    pt = np.array([r["pt"] for r in rows])
    eta = np.array([r["eta"] for r in rows])
    measured = np.array([r["measured"] for r in rows])
    print(f"measured table: {len(rows)} (|eta|, pT) cells across {len(SAMPLES)} samples")
    print("  pT coverage: %.2f - %.2f GeV" % (pt.min(), pt.max()))
    for sample in SAMPLES:
        mask = np.array([r["sample"] == sample for r in rows])
        if mask.any():
            print("   %-10s %2d cells, pT %.2f-%.2f GeV, median %.2f GeV" % (
                sample, mask.sum(), pt[mask].min(), pt[mask].max(), np.median(pt[mask])))

    n_bins = len(ETA_EDGES) - 1
    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "n_cells": len(rows), "eta_edges": ETA_EDGES, "pt_edges": PT_EDGES,
                    "pt_range_gev": [float(pt.min()), float(pt.max())],
                    "models": {}, "table": rows}

    # ---- shipped kernel, frozen (0 free numbers)
    spec = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdMEANOFF"
                       / "config.resolved.json").read_text(encoding="utf-8"))
    floor = (spec["model"]["decoder_noise_overrides"]["core_sigma_floor_spec"])
    kernel_eta = np.asarray(floor["eta_bins"], dtype=float)
    index = np.clip(np.searchsorted(kernel_eta, eta, side="right") - 1,
                    0, len(floor["linear_offset"]) - 1)
    shipped = (np.asarray(floor["linear_offset"])[index]
               + np.asarray(floor["linear_slope"])[index]
               * np.clip(pt - float(floor["knee_pt_gev"]), 0.0, None))
    shipped = np.maximum(shipped, 1e-6)
    cost_shipped = float(np.sum((np.log(shipped) - np.log(measured)) ** 2))
    report["models"]["shipped_kernel_frozen"] = {
        "n_params": 0, "knee_gev": float(floor["knee_pt_gev"]),
        **information_criteria(cost_shipped, len(rows), 0),
        "predicted": shipped.tolist(),
    }
    print(f"\nshipped kernel (frozen, 0 params): log-rms {np.sqrt(cost_shipped/len(rows)):.4f}")

    # ---- card form: 2 numbers per |eta| bin
    initial_card = np.concatenate([np.full(n_bins, 0.012), np.full(n_bins, 5e-4)])
    bounds_card = (np.full(2 * n_bins, 1e-6), np.full(2 * n_bins, 0.5))
    card_params, card_cost = fit(card_model, initial_card, pt, eta, measured,
                                 bounds=bounds_card)
    report["models"]["card_sqrt_ab"] = {
        "n_params": 2 * n_bins,
        "a": card_params[:n_bins].tolist(),
        "b": card_params[n_bins:].tolist(),
        **information_criteria(card_cost, len(rows), 2 * n_bins),
        "predicted": card_model(card_params, pt, eta).tolist(),
    }
    print(f"card sqrt(a^2+(b pT)^2) ({2*n_bins} params): log-rms "
          f"{np.sqrt(card_cost/len(rows)):.4f}  chi2/dof "
          f"{report['models']['card_sqrt_ab']['chi2_per_dof']:.2f}")

    # ---- knee form: 12 numbers plus the knee
    initial_knee = np.concatenate([np.full(n_bins, 0.008), np.full(n_bins, 1.5e-3),
                                   [20.0]])
    bounds_knee = (np.concatenate([np.full(2 * n_bins, 1e-6), [0.0]]),
                   np.concatenate([np.full(2 * n_bins, 0.5), [60.0]]))
    knee_params, knee_cost = fit(knee_model, initial_knee, pt, eta, measured,
                                 bounds=bounds_knee)
    report["models"]["knee_offset_slope"] = {
        "n_params": 2 * n_bins + 1,
        "offset": knee_params[:n_bins].tolist(),
        "slope": knee_params[n_bins:2 * n_bins].tolist(),
        "knee_gev": float(knee_params[-1]),
        **information_criteria(knee_cost, len(rows), 2 * n_bins + 1),
        "predicted": knee_model(knee_params, pt, eta).tolist(),
    }
    print(f"knee offset+slope (free knee, {2*n_bins+1} params): log-rms "
          f"{np.sqrt(knee_cost/len(rows)):.4f}  chi2/dof "
          f"{report['models']['knee_offset_slope']['chi2_per_dof']:.2f}  "
          f"fitted knee {knee_params[-1]:.2f} GeV")

    # ---- the verdict
    card, knee = report["models"]["card_sqrt_ab"], report["models"]["knee_offset_slope"]
    verdict = {
        "card_beats_knee_on_aic": bool(card["aic"] < knee["aic"]),
        "card_beats_knee_on_bic": bool(card["bic"] < knee["bic"]),
        "aic_difference": float(knee["aic"] - card["aic"]),
        "bic_difference": float(knee["bic"] - card["bic"]),
        "free_knee_value_gev": float(knee_params[-1]),
        "knee_selected_by_grid_gev": float(floor["knee_pt_gev"]),
    }
    report["verdict"] = verdict
    print("\n== verdict (positive = the card form is preferred)")
    print(f"   AIC difference {verdict['aic_difference']:+.2f}")
    print(f"   BIC difference {verdict['bic_difference']:+.2f}")
    print(f"   the fit's own knee preference: {verdict['free_knee_value_gev']:.2f} GeV "
          f"(the shipped grid chose {verdict['knee_selected_by_grid_gev']:.0f})")

    # ---- held-out test: which form predicts an UNSEEN cell better?
    # Leave-one-pT-band-out. Both forms are as flexible as their parameter count
    # allows, so only out-of-sample error can separate them.
    print("\n== held-out test: leave one pT band out")
    held: dict = {"card": [], "knee": [], "by_band": {}}
    for band_low, band_high in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        train = (pt < band_low) | (pt >= band_high)
        test = ~train
        if train.sum() < 2 * n_bins or test.sum() < 3:
            continue
        card_fit, _ = fit(card_model, initial_card, pt[train], eta[train], measured[train],
                          bounds=bounds_card, restarts=6, seed=1)
        knee_fit, _ = fit(knee_model, initial_knee, pt[train], eta[train], measured[train],
                          bounds=bounds_knee, restarts=6, seed=1)
        card_err = float(np.sqrt(np.mean(
            (np.log(card_model(card_fit, pt[test], eta[test])) - np.log(measured[test])) ** 2)))
        knee_err = float(np.sqrt(np.mean(
            (np.log(knee_model(knee_fit, pt[test], eta[test])) - np.log(measured[test])) ** 2)))
        held["card"].append(card_err)
        held["knee"].append(knee_err)
        held["by_band"][f"{band_low:.1f}-{band_high:.1f}"] = {
            "n_test_cells": int(test.sum()),
            "card_log_rms": card_err,
            "knee_log_rms": knee_err,
            "knee_fitted_gev": float(knee_fit[-1]),
        }
        print(f"   pT {band_low:5.1f}-{band_high:4.1f} (n={test.sum():2d}): "
              f"card {card_err:.4f} | knee {knee_err:.4f} | knee fitted "
              f"{knee_fit[-1]:6.2f} GeV")
    if held["card"]:
        held["card_mean"] = float(np.mean(held["card"]))
        held["knee_mean"] = float(np.mean(held["knee"]))
        held["card_wins"] = bool(held["card_mean"] < held["knee_mean"])
        print(f"   mean out-of-sample log-rms: card {held['card_mean']:.4f} | "
              f"knee {held['knee_mean']:.4f} -> "
              f"{'CARD' if held['card_wins'] else 'KNEE'} generalises better")
    report["held_out"] = held

    (output_dir / "form_comparison.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
