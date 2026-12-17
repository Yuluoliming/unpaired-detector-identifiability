#!/usr/bin/env python
"""Aggregate the five seed readouts into the pre-declared Q4 result.

Reads (never writes) the artifacts produced by:

  * seed_readout.py          -> seed_readout_runs.json, readout_Run_H_kneeAmpTrain_s*.json
  * response_scorecard.py    -> scorecards/seed_s*/scorecard.json
  * scripts_bench/seed_robustness.ps1 -> logs/launch_log.jsonl (GPU peaks, exit codes)

and writes results.json plus the machine-readable table the human RESULTS.md is
composed from.

The pre-declared rule is at docs/known_k_information_plan_2026-10-17.md section 3
Q4 (fixed BEFORE any seed ran):

    SUCCESS (robust negative) = all five component-resolved Upsilon 1S peak / CMS
    ratios are < 0.85.
    FAILURE (single-seed claim not robust) = any ratio is >= 0.95.

Nothing here adds or extrapolates a number: a seed without a readout is reported
as unfinished, never filled in.

Run::

    python finalize_results.py
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE
RUNS_ROOT = HERE.parents[1]  # outputs/cms_Joint
PRIMARY_PRIOR = "continuumReweighted"
SECONDARY_PRIOR = "ckkwl_independent"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def std(values):
    if len(values) < 2:
        return float("nan")
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def extract_scorecard(run_name: str) -> dict:
    path = BENCH / "scorecards" / run_name.replace("Run_H_kneeAmpTrain_s", "seed_s") / "scorecard.json"
    if not path.exists():
        return {"available": False, "path": str(path)}
    payload = read_json(path)
    checkpoints = payload.get("checkpoints", {})
    entry = {"available": True, "path": str(path), "checkpoints": {}}
    for label, block in checkpoints.items():
        axis_r = block.get("R", {})
        entry["checkpoints"][label] = {
            region: {
                "within_robust_over_required": axis_r.get(region, {}).get(
                    "within_robust_over_required"
                ),
                "within_std_over_required": axis_r.get(region, {}).get(
                    "within_std_over_required"
                ),
                "required_robust_gev": axis_r.get(region, {}).get("required_robust_gev"),
                "within_robust_median_gev": axis_r.get(region, {}).get(
                    "within_robust_median_gev"
                ),
                "within_std_median_gev": axis_r.get(region, {}).get("within_std_median_gev"),
                "native_ensemble_std_gev": axis_r.get(region, {}).get(
                    "native_ensemble_std_gev"
                ),
            }
            for region in ("jpsi", "z")
            if region in axis_r
        }
        entry["checkpoints"][label]["global_epoch"] = block.get("global_epoch")
        entry["checkpoints"][label]["stage_name"] = block.get("stage_name")
    return entry


def extract_training_history(run_name: str, checkpoint_epoch: int | None) -> dict:
    """Per-seed epoch wall times from the run's own history.json (artifact-measured)."""
    path = RUNS_ROOT / run_name / "history.json"
    if not path.exists():
        return {"available": False, "path": str(path)}
    history = read_json(path)
    seconds = [float(epoch.get("seconds", float("nan"))) for epoch in history]
    epochs = [int(epoch.get("global_epoch", -1)) for epoch in history]
    entry = {
        "available": True,
        "path": str(path),
        "n_epochs": len(history),
        "epoch_seconds": seconds,
        "mean_epoch_seconds": mean(seconds),
        "median_epoch_seconds": sorted(seconds)[len(seconds) // 2] if seconds else None,
        "min_epoch_seconds": min(seconds) if seconds else None,
        "max_epoch_seconds": max(seconds) if seconds else None,
        "total_train_seconds": sum(seconds) if seconds else None,
    }
    if checkpoint_epoch in epochs:
        index = epochs.index(checkpoint_epoch)
        entry["checkpoint_epoch_wall_seconds"] = seconds[index]
    return entry


def main() -> int:
    combined_path = BENCH / "seed_readout_runs.json"
    if not combined_path.exists():
        raise SystemExit(f"missing {combined_path}; run seed_readout.py first")
    combined = read_json(combined_path)
    runs = combined.get("runs", {})

    seeds = [1, 2, 3, 4, 5]
    per_seed: list[dict] = []
    unfinished: list[int] = []
    for seed in seeds:
        run_name = f"Run_H_kneeAmpTrain_s{seed}"
        entry = runs.get(run_name)
        if not entry:
            unfinished.append(seed)
            continue
        priors = entry.get("priors", {})
        primary = priors.get(PRIMARY_PRIOR, {})
        secondary = priors.get(SECONDARY_PRIOR, {})
        amplitude = entry.get("amplitude", {})
        per_seed.append(
            {
                "seed": seed,
                "run_name": run_name,
                "config_seed": entry.get("config_seed"),
                "checkpoint": entry.get("checkpoint"),
                "checkpoint_sha256": entry.get("checkpoint_sha256"),
                "checkpoint_global_epoch": entry.get("global_epoch"),
                "checkpoint_stage": entry.get("stage"),
                "n_events": primary.get("n_events"),
                "window_events": primary.get("window_events"),
                "n_signal_events": primary.get("n_signal_events"),
                "fitted_1S_sigma_mev": primary.get("signal_sigma_mev"),
                "ratio_1S_over_cms": primary.get("signal_sigma_over_cms_mev"),
                "cms_sigma_reference_mev": primary.get("cms_sigma_reference_mev"),
                "median_minus_cms_fit_mev": primary.get("signal_median_minus_cms_fit_mev"),
                "purity_shift": primary.get("purity_shift"),
                "retention": primary.get("signal_window_retention"),
                "ckkwl_ratio_1S_over_cms": secondary.get("signal_sigma_over_cms_mev"),
                "ckkwl_fitted_1S_sigma_mev": secondary.get("signal_sigma_mev"),
                "amplitude": {
                    "total_injected": amplitude.get("total_injected"),
                    "per_step_rms": amplitude.get("per_step_rms"),
                    "implied_scale_vs_shipped": amplitude.get("implied_scale_vs_shipped"),
                    "implied_scale_vs_hand1p10": amplitude.get("implied_scale_vs_hand1.10"),
                    "factor_mean": amplitude.get("factor_mean"),
                    "factor_median": amplitude.get("factor_median"),
                    "factor_p16": amplitude.get("factor_p16"),
                    "factor_p84": amplitude.get("factor_p84"),
                    "on_lower_clamp_fraction": amplitude.get("on_lower_clamp_fraction"),
                    "n_signal_pairs": amplitude.get("n_signal_pairs"),
                },
                "scorecard": extract_scorecard(run_name),
            }
        )

    for row in per_seed:
        row["training"] = extract_training_history(
            row["run_name"], row["checkpoint_global_epoch"]
        )

    ratios = [row["ratio_1S_over_cms"] for row in per_seed if row["ratio_1S_over_cms"] is not None]
    stats = {
        "n_completed": len(ratios),
        "mean": mean(ratios),
        "min": min(ratios) if ratios else None,
        "max": max(ratios) if ratios else None,
        "spread_max_minus_min": (max(ratios) - min(ratios)) if ratios else None,
        "std_sample": std(ratios),
        "ratios": {row["run_name"]: row["ratio_1S_over_cms"] for row in per_seed},
    }
    success = len(ratios) == 5 and all(value < 0.85 for value in ratios)
    failure = any(value >= 0.95 for value in ratios)
    if success:
        verdict_label = "SUCCESS (robust negative): all five 1S/CMS ratios < 0.85"
    elif failure:
        verdict_label = "FAILURE (single-seed claim not robust): at least one 1S/CMS ratio >= 0.95"
    elif len(ratios) < 5:
        verdict_label = (
            "INCOMPLETE: pre-declared rule needs all five seeds; "
            f"{len(ratios)}/5 read out, seeds {unfinished} unfinished"
        )
    else:
        verdict_label = (
            "NEITHER pre-declared outcome fires: no ratio >= 0.95, but not all are < 0.85; "
            "report as an intermediate result, single-seed claim neither confirmed robust "
            "nor refuted by the declared rule"
        )

    # GPU peaks and training exit codes from the launcher log
    launcher_rows = []
    launch_jsonl = BENCH / "logs" / "launch_log.jsonl"
    if launch_jsonl.exists():
        for line in launch_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                launcher_rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    gpu_peak = {}
    train_exit = {}
    train_wall = {}
    for row in launcher_rows:
        seed = row.get("seed")
        if row.get("step") == "gpu_peak":
            gpu_peak[str(seed)] = {
                "peak_cuda_allocated_gb": row.get("peak_allocated_gb"),
                "peak_cuda_reserved_gb": row.get("peak_reserved_gb"),
                "last_global_epoch": row.get("last_global_epoch"),
            }
        if row.get("step") == "train":
            train_exit[str(seed)] = row.get("exit_code", row.get("status"))
            if row.get("elapsed_min") is not None:
                train_wall[str(seed)] = row.get("elapsed_min")
    for row in per_seed:
        row["training"]["training_wall_minutes_from_launcher"] = train_wall.get(str(row["seed"]))
        row["gpu_peak_memory"] = gpu_peak.get(str(row["seed"]))
        row["training_exit_code"] = train_exit.get(str(row["seed"]))

    reference = None
    recorded_ratio = 0.782  # memory 1.49/1.69; outputs/cms_Joint/upsilon_component_response/REPORT.md
    ref_path = BENCH / "readout_Run_H_kneeAmpTrain.json"
    if ref_path.exists():
        ref = read_json(ref_path)
        primary = ref.get("priors", {}).get(PRIMARY_PRIOR, {})
        reference = {
            "run_name": "Run_H_kneeAmpTrain",
            "config_seed": ref.get("config_seed"),
            "checkpoint": ref.get("checkpoint"),
            "checkpoint_global_epoch": ref.get("global_epoch"),
            "n_events": primary.get("n_events"),
            "fitted_1S_sigma_mev": primary.get("signal_sigma_mev"),
            "ratio_1S_over_cms": primary.get("signal_sigma_over_cms_mev"),
            "recorded_ratio_artifact": recorded_ratio,
            "reproduction_delta_vs_recorded": (
                primary.get("signal_sigma_over_cms_mev") - recorded_ratio
                if primary.get("signal_sigma_over_cms_mev") is not None
                else None
            ),
            "recorded_ratio_source": "memory 1.49/1.69; "
            "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/upsilon_component_response/REPORT.md (fitted 1S sigma 66.00 MeV "
            "= 0.782 x the 84.416 MeV CMS fit, continuumReweighted prior, whole-prior decode, "
            "component selected after decoding)",
            "source": "re-measured here with seed_readout.py under the fixed convention",
        }

    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": "task-4 / docs/known_k_information_plan_2026-10-17.md section 3 Q4",
        "question": "Is the single-seed CMS result (marginal objective drives the decoder "
        "amplitude down; component-resolved Upsilon 1S peak at 0.782x CMS) seed-robust?",
        "convention": combined.get("convention"),
        "estimator": combined.get("estimator"),
        "amplitude_estimator": combined.get("amplitude_readout"),
        "decode_seed": combined.get("decode_seed"),
        "cms_fit_reference": combined.get("cms_fit_reference"),
        "cms_same_estimator_fit": combined.get("cms_same_estimator_fit"),
        "predeclared_rule": {
            "success": "all five seed ratios < 0.85 (robust negative)",
            "failure": "any seed ratio >= 0.95 (single-seed claim not robust)",
            "quantities": "component-resolved Upsilon 1S fitted peak sigma / CMS 84.42 MeV, "
            "at each arm's stage-1 best checkpoint, whole-prior decode, 1S selected after "
            "decoding, continuum-reweighted prior (memory section 1.69)",
        },
        "seed_values": [1, 2, 3, 4, 5],
        "parent_config_seed": 1701,
        "reference_single_seed_run": reference,
        "per_seed": per_seed,
        "stats": stats,
        "verdict": {
            "success_robust_negative": success,
            "failure_any_ratio_ge_0p95": failure,
            "label": verdict_label,
            "unfinished_seeds": unfinished,
        },
        "training_exit_codes": train_exit,
        "gpu_peak_memory": gpu_peak,
    }
    out_json = BENCH / "results.json"
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Q4 seed replication - machine table",
        "",
        f"generated {payload['created_utc']}",
        "",
        "| seed | run | ckpt epoch | 1S fit sigma [MeV] | ratio / CMS 84.42 | ckkwl ratio | mean epoch [s] | train wall [min] | peak alloc [GiB] | amplitude total injected | implied scale vs shipped |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in per_seed:
        training = row.get("training", {})
        peak = (row.get("gpu_peak_memory") or {}).get("peak_cuda_allocated_gb")
        lines.append(
            f"| {row['seed']} | {row['run_name']} | {row['checkpoint_global_epoch']} | "
            f"{row['fitted_1S_sigma_mev']:.2f} | "
            f"{row['ratio_1S_over_cms']:.3f} | {row['ckkwl_ratio_1S_over_cms']:.3f} | "
            f"{training.get('mean_epoch_seconds'):.1f} | "
            f"{training.get('training_wall_minutes_from_launcher')} | {peak} | "
            f"{row['amplitude']['total_injected']:.5f} | "
            f"{row['amplitude']['implied_scale_vs_shipped']:.3f} |"
        )
    lines += [
        "",
        f"mean {stats['mean']:.4f}, min {stats['min']:.4f}, max {stats['max']:.4f}, "
        f"spread {stats['spread_max_minus_min']:.4f}, sample std {stats['std_sample']:.4f}",
        "",
        f"**verdict: {verdict_label}**",
    ]
    (BENCH / "RESULTS_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
