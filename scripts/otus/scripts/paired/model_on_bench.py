#!/usr/bin/env python
"""Put a trained OTUS decoder on the P1a paired bench and score its conditional response.

Reference (the bench): the Delphes low-mass card's response, already validated in
``deliverables/delphes_pilot_audit_2026-10-07.md`` - the per-event declared
resolution ``s(pT, eta)`` and the measured response agree to <= 0.7 sigma, so the
reference is a *known* kernel.

Candidates scored against it, on the same truth events
------------------------------------------------------
* ``model`` - the trained OTUS decoder (`--checkpoint`), decoded with its native
  noise multipliers, ``--draws`` independent noise draws per truth event.
* ``supervised`` - the cheap paired reference the research programme's comparison
  matrix calls "simple kinematic smearing": per (|eta|, pT) bin the mean and width
  of log(pT_reco/pT_true) are *fitted on the paired train split* and applied to the
  test split. It uses pairing; the model does not.
* ``identity`` - no response at all (the floor).

Axes (the pre-declared engineering tolerances of FASTSIM road-map section 7):

1. conditional bias   |<log ratio>_cand - <log ratio>_ref| / sigma_ref   <= 0.10
2. conditional width  sigma_cand / sigma_ref                            in 0.90-1.10
3. mean/noise split   within-event noise sigma vs the card's declared s
4. pair-mass response sigma(log m) ratio against the reference
5. coverage           the reference realization inside the candidate's 68%/95%
                      predictive interval (this is what a usable surrogate needs)
6. factorisation      corr of the two muons' within-event deviations

Writes a JSON summary and a markdown report; nothing is trained.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402
from paired_pilot_audit import EFFICIENCY_BINS, PT_BINS, card_r, kinematics, mass_of  # noqa: E402

SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}
PT_GROUPS = [(2.0, 5.0), (5.0, 10.0), (10.0, 1e9)]
BIAS_TOLERANCE = 0.10
WIDTH_BAND = (0.90, 1.10)
MIN_CELL = 200


def log_ratio(pair: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """log(pT_pair/pT_truth) with matching (..., 2) shapes on both sides."""
    pt_pair, _ = kinematics(pair)
    pt_truth, _ = kinematics(truth)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(pt_pair / pt_truth)


def stacked_mass(stack: np.ndarray) -> np.ndarray:
    """Invariant mass of the pair for a (..., 2, 4) array."""
    total = stack[..., 0, :] + stack[..., 1, :]
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


def stacked_mass_log_ratio(stack: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.log(stacked_mass(stack) / stacked_mass(truth))


def decode_draws(model, truth: np.ndarray, *, draws: int, device, batch_size: int, seed: int,
                 core: float, tail: float) -> np.ndarray:
    """Decode the same truth ``draws`` times; returns (draws, N, 2, 4)."""
    model.decoder.set_noise_multipliers(core, tail)
    flat = truth.reshape(len(truth), 8).astype(np.float32)
    out = np.empty((draws, len(truth), 8), dtype=np.float64)
    with torch.no_grad():
        for draw in range(draws):
            torch.manual_seed(int(seed + draw))
            for start in range(0, len(flat), batch_size):
                block = flat[start:start + batch_size]
                values = torch.as_tensor(np.ascontiguousarray(block), dtype=torch.float32, device=device)
                decoded = model.decode(values)
                out[draw, start:start + len(block)] = decoded.detach().cpu().numpy()
    return out.reshape(draws, len(truth), 2, 4)


def cell_mask(abs_eta: np.ndarray, pt: np.ndarray, eta_bin, pt_bin) -> np.ndarray:
    """Boolean mask with the same (N, 2) per-muon shape as ``abs_eta`` / ``pt``."""
    low, high, _a, _b = eta_bin
    pt_low, pt_high = pt_bin
    return (abs_eta >= low) & (abs_eta < high) & (pt >= pt_low) & (pt < pt_high)


def score(candidate_log: np.ndarray, reference_log: np.ndarray, s_card: np.ndarray,
          mask: np.ndarray) -> dict:
    """Compare a candidate's per-muon log ratio against the reference in one cell.

    ``candidate_log`` is (draws, N, 2) for a stochastic candidate or (N, 2) for a
    deterministic one; ``reference_log`` and ``s_card`` are (N, 2); ``mask`` is
    (N, 2). The per-event average drives the conditional-bias axis, the
    within-event spread drives the noise axis.
    """
    reference = reference_log[mask]
    if reference.size < 2:
        return {}
    sigma_ref = float(np.std(reference, ddof=1))
    mean_ref = float(np.mean(reference))
    out = {"n_muons": int(reference.size), "sigma_ref": sigma_ref, "mean_ref": mean_ref}
    if candidate_log.ndim == 3:
        candidate = candidate_log[:, mask]                      # (draws, M)
        per_event_mean = candidate.mean(axis=0)
        within = candidate.std(axis=0, ddof=1) if candidate.shape[0] > 1 else np.zeros(candidate.shape[1])
        pooled = candidate.ravel()
        s_mean = float(np.mean(s_card[mask]))
        out.update(
            conditional_bias=(float(np.mean(per_event_mean)) - mean_ref),
            sigma_candidate=float(np.std(pooled, ddof=1)),
            within_event_noise=float(np.mean(within)),
            conditional_mean_spread=float(np.std(per_event_mean, ddof=1)),
            declared_s=s_mean,
            z_std=float(np.std((pooled + 0.5 * s_mean ** 2) / s_mean, ddof=1)),
        )
        out["mean_map_error_over_sigma_ref"] = (
            out["conditional_mean_spread"] / sigma_ref if sigma_ref > 0 else float("nan")
        )
    else:
        candidate = candidate_log[mask]
        out.update(
            conditional_bias=float(np.mean(candidate) - mean_ref),
            sigma_candidate=float(np.std(candidate, ddof=1)),
        )
    out["bias_over_sigma_ref"] = out["conditional_bias"] / sigma_ref if sigma_ref > 0 else float("nan")
    out["width_ratio"] = out["sigma_candidate"] / sigma_ref if sigma_ref > 0 else float("nan")
    out["bias_pass"] = bool(abs(out["bias_over_sigma_ref"]) <= BIAS_TOLERANCE)
    out["width_pass"] = bool(WIDTH_BAND[0] <= out["width_ratio"] <= WIDTH_BAND[1])
    return out


def coverage(candidate_log: np.ndarray, reference_log: np.ndarray, mask: np.ndarray) -> dict:
    """Fraction of reference realizations inside the candidate's predictive interval."""
    candidate = candidate_log[:, mask]
    reference = reference_log[mask]
    if candidate.shape[1] < 50:
        return {}
    out = {}
    for nominal, (lo_q, hi_q) in (("68", (16.0, 84.0)), ("95", (2.5, 97.5))):
        lo = np.percentile(candidate, lo_q, axis=0)
        hi = np.percentile(candidate, hi_q, axis=0)
        inside = float(np.mean((reference >= lo) & (reference <= hi)))
        n = reference.size
        error = math.sqrt(max(inside * (1 - inside), 1e-12) / n)
        out[f"coverage_{nominal}"] = inside
        out[f"coverage_{nominal}_error"] = error
        out[f"coverage_{nominal}_nominal"] = 0.68 if nominal == "68" else 0.95
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
                        / "best_RunHkneeStd_stage1_deterministic_warmup.pt")
    parser.add_argument("--package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--events", type=int, default=0, help="cap the number of truth events (0 = all)")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--json", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "model_on_bench.json")
    parser.add_argument("--report", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus\deliverables") / "delphes_bench_model_vs_reference_2026-10-07.md")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint_path = args.checkpoint.expanduser().resolve()
    model, checkpoint, config = load_frozen_model(checkpoint_path, device)
    multipliers = checkpoint.get("noise_multipliers") or {}
    core = float(multipliers.get("decoder_core", 1.0))
    tail = float(multipliers.get("decoder_tail", 1.0))
    print(f"checkpoint {checkpoint_path.name} epoch {checkpoint.get('global_epoch')} "
          f"decoder noise ({core}, {tail}) device {device}")

    results: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("global_epoch"),
        "decoder_noise_multipliers": {"core": core, "tail": tail},
        "draws": args.draws,
        "tolerances": {"conditional_bias": BIAS_TOLERANCE, "conditional_width": list(WIDTH_BAND),
                       "minimum_cell": MIN_CELL},
        "model_priors": {
            region: config["regions"][region]["paths"]["theory_prior_file"]
            for region in ("jpsi", "z") if region in config.get("regions", {})
        },
        "samples": {},
    }
    figure_payload: dict = {}

    with h5py.File(args.package.expanduser().resolve(), "r") as data:
        for sample in SAMPLES:
            if sample not in data:
                continue
            truth_all = data[sample]["truth"][:].astype(np.float64)
            reco_all = data[sample]["reco"][:].astype(np.float64)
            status = data[sample]["match_status"][:]
            split = data[sample]["split"][:] if "split" in data[sample] else None
            keep = status == 0
            if args.events:
                keep = keep & (np.arange(len(keep)) < args.events)
            truth = truth_all[keep]
            reference = reco_all[keep]
            split_keep = split[keep] if split is not None else None
            n_events = len(truth)
            print(f"== {sample}: {n_events} accepted pairs")

            model_draws = decode_draws(model, truth, draws=args.draws, device=device,
                                       batch_size=args.batch_size, seed=args.seed, core=core, tail=tail)
            model_log = log_ratio(model_draws, truth[None, ...])          # (draws, N, 2)
            reference_log = log_ratio(reference, truth)                   # (N, 2)
            pt_true, eta_true = kinematics(truth)                         # (N, 2)
            abs_eta, pt = np.abs(eta_true), pt_true
            s_card = np.sqrt(np.log1p(card_r(pt, abs_eta) ** 2))

            # model factorisation, computed on the full accepted set
            deviations = model_log - model_log.mean(axis=0, keepdims=True)
            flat_dev = deviations.reshape(-1, 2)
            factorisation = None
            if flat_dev[:, 0].std() > 0 and flat_dev[:, 1].std() > 0:
                correlation = float(np.corrcoef(flat_dev[:, 0], flat_dev[:, 1])[0, 1])
                error = 1.0 / math.sqrt(max(len(flat_dev) - 1, 1))
                conditional_means = model_log.mean(axis=0)          # (N, 2)
                mean_correlation = float(np.corrcoef(conditional_means[:, 0],
                                                     conditional_means[:, 1])[0, 1])
                factorisation = {
                    "noise_correlation_two_muons": correlation,
                    "noise_correlation_error": error,
                    "noise_compatible_with_independent": bool(abs(correlation) < 3.0 * error),
                    "conditional_mean_correlation": mean_correlation,
                    "conditional_mean_correlation_error": 1.0 / math.sqrt(max(len(truth) - 1, 1)),
                }

            # pair-level transverse momentum response (invariant under a coherent boost)
            def pair_pt(pair: np.ndarray) -> np.ndarray:
                return np.hypot(pair[..., 0, 0] + pair[..., 1, 0], pair[..., 0, 1] + pair[..., 1, 1])

            reference_pair_pt = np.log(pair_pt(reference) / pair_pt(truth))
            model_pair_pt = np.log(pair_pt(model_draws) / pair_pt(truth)[None, ...])
            pair_pt_block = {
                "reference_mean": float(np.mean(reference_pair_pt)),
                "reference_sigma": float(np.std(reference_pair_pt, ddof=1)),
                "model_mean": float(np.mean(model_pair_pt)),
                "model_sigma": float(np.std(model_pair_pt, ddof=1)),
                "model_conditional_mean_sigma": float(np.std(model_pair_pt.mean(axis=0), ddof=1)),
            }

            # ---- supervised reference: per-bin lognormal fitted on the train split
            supervised_log = None
            blocks: dict = {"n_pairs": int(n_events), "cells": {}, "by_eta": {}, "overall": {}}
            if split_keep is not None:
                train = split_keep == 0
                test = split_keep == 2
                if train.sum() > 100 and test.sum() > 100:
                    train_log = log_ratio(reference[train], truth[train])
                    train_abs_eta, train_pt = np.abs(kinematics(truth[train])[1]), kinematics(truth[train])[0]
                    test_truth = truth[test]
                    test_abs_eta, test_pt = np.abs(kinematics(test_truth)[1]), kinematics(test_truth)[0]
                    mean_map = np.zeros_like(test_abs_eta)
                    sigma_map = np.zeros_like(test_abs_eta)
                    filled = np.zeros_like(test_abs_eta, dtype=bool)
                    for eta_bin in EFFICIENCY_BINS:
                        for pt_bin in PT_BINS + [(10.0, 1e9)]:
                            m_train = cell_mask(train_abs_eta, train_pt, eta_bin, pt_bin)
                            m_test = cell_mask(test_abs_eta, test_pt, eta_bin, pt_bin)
                            if m_train.sum() < 50 or m_test.sum() == 0:
                                continue
                            mean_map[m_test] = float(np.mean(train_log[m_train]))
                            sigma_map[m_test] = max(float(np.std(train_log[m_train], ddof=1)), 1e-9)
                            filled[m_test] = True
                    rng = np.random.default_rng(args.seed + 7)
                    noise = rng.normal(loc=mean_map, scale=np.where(filled, sigma_map, 1e-9),
                                       size=(args.draws,) + mean_map.shape)
                    factor = np.exp(noise)
                    supervised_four = np.repeat(test_truth[None, ...], args.draws, axis=0)
                    supervised_four[..., 0] = test_truth[None, ..., 0] * factor
                    supervised_four[..., 1] = test_truth[None, ..., 1] * factor
                    supervised_four[..., 3] = np.sqrt(
                        supervised_four[..., 0] ** 2 + supervised_four[..., 1] ** 2
                        + test_truth[None, ..., 2] ** 2 + 0.105658 ** 2
                    )
                    sup_s = np.sqrt(np.log1p(card_r(test_pt, test_abs_eta) ** 2))
                    blocks["supervised"] = {
                        "n_pairs": int(test.sum()),
                        "coverage_of_fitted_cells": float(filled.mean()),
                        "overall": score(log_ratio(supervised_four, test_truth[None, ...]),
                                         log_ratio(reference[test], test_truth), sup_s,
                                         np.ones_like(test_abs_eta, dtype=bool)),
                        "by_eta": {},
                    }
                    blocks["supervised"]["overall"].update(coverage(
                        log_ratio(supervised_four, test_truth[None, ...]),
                        log_ratio(reference[test], test_truth),
                        np.ones_like(test_abs_eta, dtype=bool)))
                    for eta_bin in EFFICIENCY_BINS:
                        mask = (test_abs_eta >= eta_bin[0]) & (test_abs_eta < eta_bin[1])
                        if mask.sum() < MIN_CELL:
                            continue
                        blocks["supervised"]["by_eta"][f"{eta_bin[0]:.1f}-{eta_bin[1]:.1f}"] = score(
                            log_ratio(supervised_four, test_truth[None, ...]),
                            log_ratio(reference[test], test_truth), sup_s, mask)

            for eta_bin in EFFICIENCY_BINS:
                name_eta = f"{eta_bin[0]:.1f}-{eta_bin[1]:.1f}"
                eta_mask = (abs_eta >= eta_bin[0]) & (abs_eta < eta_bin[1])
                if eta_mask.sum() >= MIN_CELL:
                    blocks["by_eta"][name_eta] = {
                        "model": score(model_log, reference_log, s_card, eta_mask),
                        "identity": score(np.zeros_like(reference_log), reference_log, s_card, eta_mask),
                    }
                    blocks["by_eta"][name_eta]["model"].update(
                        coverage(model_log, reference_log, eta_mask))
                for pt_bin in PT_GROUPS:
                    mask = cell_mask(abs_eta, pt, eta_bin, pt_bin)
                    if mask.sum() < MIN_CELL:
                        continue
                    name = f"eta{name_eta}_pt{pt_bin[0]:g}-{pt_bin[1]:g}"
                    blocks["cells"][name] = {"model": score(model_log, reference_log, s_card, mask)}
                    blocks["cells"][name]["model"].update(coverage(model_log, reference_log, mask))
            all_mask = np.ones_like(abs_eta, dtype=bool)
            blocks["overall"]["model"] = score(model_log, reference_log, s_card, all_mask)
            blocks["overall"]["model"].update(coverage(model_log, reference_log, all_mask))
            blocks["overall"]["identity"] = score(np.zeros_like(reference_log), reference_log, s_card, all_mask)

            # pair-mass response
            reference_mass_log = np.log(mass_of(reference) / mass_of(truth))
            model_draw_mass_log = stacked_mass_log_ratio(model_draws, truth)
            blocks["pair_mass"] = {
                "reference_sigma_log_mass": float(np.std(reference_mass_log, ddof=1)),
                "model_total_sigma_log_mass": float(np.std(model_draw_mass_log.ravel(), ddof=1)),
                "model_conditional_mean_sigma_log_mass": float(np.std(model_draw_mass_log.mean(axis=0), ddof=1)),
                "model_within_event_sigma_log_mass": float(np.mean(model_draw_mass_log.std(axis=0, ddof=1))),
                "reference_mass_rms_gev": float(np.sqrt(np.mean((mass_of(reference) - mass_of(truth)) ** 2))),
                "model_mass_bias_gev": float(np.mean(stacked_mass(model_draws) - mass_of(truth)[None, :])),
            }
            blocks["pair_mass"]["total_ratio"] = (
                blocks["pair_mass"]["model_total_sigma_log_mass"] / blocks["pair_mass"]["reference_sigma_log_mass"]
            )
            blocks["factorisation"] = factorisation or {}
            blocks["pair_pt"] = pair_pt_block

            if supervised_log is not None:
                sup_candidate, sup_reference, sup_truth = supervised_log
                sup_eta = np.abs(kinematics(sup_truth)[1]).ravel()
                sup_pt = kinematics(sup_truth)[0].ravel()
                sup_s = np.sqrt(np.log1p(card_r(sup_pt, sup_eta) ** 2))
                blocks["supervised"] = {
                    "n_pairs": int(len(sup_truth)),
                    "overall": score(sup_candidate, sup_reference, sup_s,
                                     np.ones_like(sup_eta, dtype=bool)),
                    "by_eta": {},
                }
                blocks["supervised"]["overall"].update(
                    coverage(sup_candidate, sup_reference, np.ones_like(sup_eta, dtype=bool)))
                for eta_bin in EFFICIENCY_BINS:
                    mask = (sup_eta >= eta_bin[0]) & (sup_eta < eta_bin[1])
                    if mask.sum() < MIN_CELL:
                        continue
                    blocks["supervised"]["by_eta"][f"{eta_bin[0]:.1f}-{eta_bin[1]:.1f}"] = score(
                        sup_candidate, sup_reference, sup_s, mask)

            results["samples"][sample] = blocks
            figure_payload[sample] = {
                "reference_sigma": blocks["overall"]["model"]["sigma_ref"],
                "model_total": blocks["overall"]["model"]["sigma_candidate"],
                "model_within": blocks["overall"]["model"].get("within_event_noise"),
                "model_mean_spread": blocks["overall"]["model"].get("conditional_mean_spread"),
                "card_s": blocks["overall"]["model"].get("declared_s"),
                "supervised_sigma": (blocks.get("supervised", {}).get("overall") or {}).get("sigma_candidate"),
                "conditional_means": model_log.mean(axis=0),
                "pair_pt_reference": np.log(
                    np.hypot(reference[:, 0, 0] + reference[:, 1, 0], reference[:, 0, 1] + reference[:, 1, 1])
                    / np.hypot(truth[:, 0, 0] + truth[:, 1, 0], truth[:, 0, 1] + truth[:, 1, 1])
                ),
                "pair_pt_model": model_pair_pt.mean(axis=0),
            }
            print(f"   model : bias/sigma_ref {blocks['overall']['model']['bias_over_sigma_ref']:+.4f} "
                  f"width ratio {blocks['overall']['model']['width_ratio']:.4f} "
                  f"within-event noise {blocks['overall']['model']['within_event_noise']:.5f} "
                  f"(card s {blocks['overall']['model']['declared_s']:.5f})")
            if "supervised" in blocks:
                sup = blocks["supervised"]["overall"]
                print(f"   superv: bias/sigma_ref {sup['bias_over_sigma_ref']:+.4f} "
                      f"width ratio {sup['width_ratio']:.4f} "
                      f"({blocks['supervised']['n_pairs']} test pairs, "
                      f"cells {blocks['supervised']['coverage_of_fitted_cells']:.3f})")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.report, results)
    if figure_payload:
        plot_figure(figure_payload, results, Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "figures"
                    / "fig6_model_vs_reference.png")
    print(f"json  : {args.json}")
    print(f"report: {args.report}")
    return 0


def plot_figure(payload: dict, results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = [s for s in ("jpsi", "z", "upsilon1s") if s in payload]
    labels = [LABELS.get(s, s) for s in samples]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    positions = np.arange(len(samples))
    width = 0.2
    series = [
        ("reference (Delphes)", [payload[s]["reference_sigma"] for s in samples], "tab:blue"),
        ("paired fit (Y)", [payload[s]["supervised_sigma"] for s in samples], "tab:green"),
        ("model total", [payload[s]["model_total"] for s in samples], "tab:red"),
        ("model within-event", [payload[s]["model_within"] for s in samples], "tab:orange"),
    ]
    for index, (label, values, color) in enumerate(series):
        axes[0].bar(positions + (index - 1.5) * width, values, width, label=label, color=color, alpha=0.85)
    axes[0].set_yscale("log")
    values_all = [v for _label, values, _c in series for v in values if v]
    axes[0].set_ylim(0.5 * min(values_all), 2.0 * max(values_all))
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel(r"$\sigma(\log p_T^{reco}/p_T^{truth})$ per muon")
    axes[0].set_title("conditional spread: reference, paired fit, model")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25, axis="y")

    # anti-correlation of the conditional means (mass-preserving pT redistribution)
    sample = "jpsi" if "jpsi" in payload else samples[0]
    means = payload[sample]["conditional_means"]
    limit = float(np.percentile(np.abs(means), 99))
    axes[1].hist2d(means[:, 0], means[:, 1], bins=80, range=[[-limit, limit], [-limit, limit]],
                   cmap="viridis", norm=matplotlib.colors.LogNorm())
    axes[1].plot([-limit, limit], [limit, -limit], color="white", ls=":", lw=1.2)
    correlation = float(np.corrcoef(means[:, 0], means[:, 1])[0, 1])
    axes[1].set_xlabel(r"conditional mean of $\log p_T$ for $\mu^-$")
    axes[1].set_ylabel(r"conditional mean of $\log p_T$ for $\mu^+$")
    axes[1].set_title(f"{labels[samples.index(sample)]}: mean-map trade-off, corr = {correlation:.3f}")
    axes[1].grid(alpha=0.2)

    for index, sample in enumerate(samples):
        for values, color, label in (
            (payload[sample]["pair_pt_reference"], "tab:blue", "reference"),
            (payload[sample]["pair_pt_model"], "tab:red", "model"),
        ):
            axes[2].hist(values, bins=np.linspace(-1.0, 1.0, 121), density=True, histtype="step",
                         lw=1.5, color=color, alpha=0.9 if label == "model" else 1.0,
                         label=f"{labels[index]} {label}"
                         if label == "reference" or index == 0 else None)
    axes[2].set_yscale("log")
    axes[2].set_xlabel(r"$\log(\mathrm{pair}\,p_T^{reco} / \mathrm{pair}\,p_T^{truth})$")
    axes[2].set_ylabel("density")
    axes[2].set_title("pair transverse momentum: the mass-invisible channel")
    axes[2].legend(frameon=False, fontsize=7)
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"figure: {path}")


def write_report(path: Path, results: dict) -> None:
    def f(value, digits=4):
        if value is None:
            return "n/a"
        try:
            value = float(value)
        except (TypeError, ValueError):
            return str(value)
        if not math.isfinite(value):
            return "inf"
        return f"{value:.{digits}g}"

    tolerance = results["tolerances"]
    lines = [
        "# OTUS 模型 vs P1a 配对基准：条件响应实测（X）与监督参照（Y）",
        "",
        f"*{results['created_utc']}。检查点 `{Path(results['checkpoint']).name}` "
        f"(epoch {results['checkpoint_epoch']})，decoder 噪声乘子 "
        f"{results['decoder_noise_multipliers']}，每个真值事例 {results['draws']} 次独立抽样。*",
        "",
        "参考系是 P1a 已验证的 Delphes 低质量卡响应（声明分辨与实际一致到 ≤0.7σ），"
        "因此这是**已知 K** 下的条件响应测量。判据（FASTSIM §7 预注册工程容差）："
        f"条件偏差 |bias|/σ_ref ≤ {tolerance['conditional_bias']}，"
        f"条件宽度比 ∈ [{tolerance['conditional_width'][0]}, {tolerance['conditional_width'][1]}]。",
        "",
        "**边界**：参考系是 Delphes，不是 CMS。模型与它不符只说明「该代理不是这个模拟器的忠实代理」，"
        "不说明模型对 CMS 数据错了；反过来说，对上它也不等于对上了 CMS。",
        "",
        "## 1. 总结：X（无配对模型） vs Y（配对拟合参照）",
        "",
        "| 样本 | 候选 | 条件偏差/σ_ref | 判据 | 宽度比 | 判据 | **within-event 噪声** | **条件均值散布** | 卡声明 s | mean-map 误差/σ_ref |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sample, blocks in results["samples"].items():
        model = blocks["overall"]["model"]
        lines.append(
            f"| {LABELS.get(sample, sample)} | OTUS 模型 | {f(model['bias_over_sigma_ref'], 4)} | "
            f"{'PASS' if model['bias_pass'] else 'FAIL'} | {f(model['width_ratio'], 4)} | "
            f"{'PASS' if model['width_pass'] else 'FAIL'} | {f(model.get('within_event_noise'))} | "
            f"{f(model.get('conditional_mean_spread'))} | "
            f"{f(model.get('declared_s'))} | {f(model.get('mean_map_error_over_sigma_ref'), 3)} |"
        )
        if "supervised" in blocks:
            sup = blocks["supervised"]["overall"]
            lines.append(
                f"| {LABELS.get(sample, sample)} | 配对拟合参照 | {f(sup['bias_over_sigma_ref'], 4)} | "
                f"{'PASS' if sup['bias_pass'] else 'FAIL'} | {f(sup['width_ratio'], 4)} | "
                f"{'PASS' if sup['width_pass'] else 'FAIL'} | {f(sup.get('within_event_noise'))} | "
                f"{f(sup.get('conditional_mean_spread'))} | "
                f"{f(sup.get('declared_s'))} | {f(sup.get('mean_map_error_over_sigma_ref'), 3)} |"
            )
        identity = blocks["overall"].get("identity")
        if identity:
            lines.append(
                f"| {LABELS.get(sample, sample)} | identity（地板） | {f(identity['bias_over_sigma_ref'], 4)} | "
                f"FAIL | {f(identity['width_ratio'], 4)} | FAIL | 0 | 0 | "
                f"{f(identity.get('declared_s'))} | 0 |"
            )
    lines += [
        "",
        "## 2. 逐 |η| 分箱（模型 vs 参考）",
        "",
        "| 样本 | \\|η\\| | N mu | 偏差/σ_ref | 宽度比 | 覆盖率 68% (名义 0.68) | 覆盖率 95% (名义 0.95) | 两 muon 相关 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sample, blocks in results["samples"].items():
        for name, cell in blocks["by_eta"].items():
            model = cell["model"]
            lines.append(
                f"| {LABELS.get(sample, sample)} | {name} | {model['n_muons']} | "
                f"{f(model['bias_over_sigma_ref'], 4)} | {f(model['width_ratio'], 4)} | "
                f"{f(model.get('coverage_68'))} +/- {f(model.get('coverage_68_error'), 2)} | "
                f"{f(model.get('coverage_95'))} +/- {f(model.get('coverage_95_error'), 2)} | "
                f"{f(blocks.get('factorisation', {}).get('correlation_two_muons'), 3)} |"
            )
    lines += [
        "",
        "## 3. 因子化（模型，两个 muon 的 within-event 偏差相关）",
        "",
        "| 样本 | corr | 误差 | 与独立相容 |",
        "|---|---|---|---|",
    ]
    for sample, blocks in results["samples"].items():
        factor = blocks.get("factorisation") or {}
        if not factor:
            continue
        lines.append(
            f"| {LABELS.get(sample, sample)} | {f(factor.get('correlation_two_muons'), 3)} | "
            f"{f(factor.get('error'), 3)} | {factor.get('compatible_with_independent')} |"
        )
    lines += [
        "",
        "## 3. 因子化与配对级机制（模型）",
        "",
        "| 样本 | 噪声相关（within-event） | 条件均值相关 | 参考 pair-pT 均值/宽度 | 模型 pair-pT 均值/宽度 | 模型 pair-pT 条件均值散布 |",
        "|---|---|---|---|---|---|",
    ]
    for sample, blocks in results["samples"].items():
        factor = blocks.get("factorisation") or {}
        pp = blocks.get("pair_pt") or {}
        if not factor:
            continue
        lines.append(
            f"| {LABELS.get(sample, sample)} | {f(factor.get('noise_correlation_two_muons'), 3)} "
            f"+/- {f(factor.get('noise_correlation_error'), 2)} | "
            f"{f(factor.get('conditional_mean_correlation'), 4)} | "
            f"{f(pp.get('reference_mean'), 3)} / {f(pp.get('reference_sigma'), 3)} | "
            f"{f(pp.get('model_mean'), 3)} / {f(pp.get('model_sigma'), 3)} | "
            f"{f(pp.get('model_conditional_mean_sigma'), 3)} |"
        )
    lines += [
        "",
        "`条件均值相关` 接近 1 表示模型的误差是**整对同向平移**（pair 级 boost 型误差）——"
        "这种误差不改变不变质量，因此边际质量闭合会掩盖它。",
        "",
        "## 4. 配对质量响应",
        "",
        "| 样本 | 参考 σ(log m) | 模型总 σ | 模型条件均值散布 | 模型 within-event σ | 总比值 | 质量偏差 [GeV] |",
        "|---|---|---|---|---|---|---|",
    ]
    for sample, blocks in results["samples"].items():
        pm = blocks["pair_mass"]
        lines.append(
            f"| {LABELS.get(sample, sample)} | {f(pm['reference_sigma_log_mass'])} | "
            f"{f(pm['model_total_sigma_log_mass'])} | {f(pm['model_conditional_mean_sigma_log_mass'])} | "
            f"{f(pm['model_within_event_sigma_log_mass'])} | {f(pm['total_ratio'], 4)} | "
            f"{f(pm['model_mass_bias_gev'], 3)} |"
        )
    lines += [
        "",
        "**读法**：`within-event 噪声` = 模型的随机通道（真值固定时的散布），应与卡声明 s 比较；"
        "`条件均值散布` = mean map 随事例的变化，是**偏差结构**而不是噪声。宽度比之所以能到 3–21×，"
        "主要来自后者。",
        "",
        "## 5. 逐 (|η|, pT) 格",
        "",
        "| 样本 | 格 | N mu | 偏差/σ_ref | 宽度比 |",
        "|---|---|---|---|---|",
    ]
    for sample, blocks in results["samples"].items():
        for name, cell in blocks["cells"].items():
            model = cell["model"]
            lines.append(
                f"| {LABELS.get(sample, sample)} | {name} | {model['n_muons']} | "
                f"{f(model['bias_over_sigma_ref'], 4)} | {f(model['width_ratio'], 4)} |"
            )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
