#!/usr/bin/env python
"""Seed-replication readout for Run_H_kneeAmpTrain (Q4, known-K plan 2026-10-17).

This is a THIN DRIVER. It does not implement a new estimator: it imports and
calls the existing functions of

  * scripts_joint/upsilon_component_response_test.py  - the memory section 1.69
    convention: whole-prior decode, component selected AFTER decoding, binned
    least-squares Gaussian+linear fit of the 1S component, ratio to the project's
    CMS fitted sigma 84.42 MeV, continuum-reweighted prior;
  * scripts_joint/kernel_amplitude_learned_figure.py  - the memory section 1.49
    per-event amplitude readout: per-flow-step factor 1 + eps*tanh(head) and the
    total injected core scatter (both steps, quadrature) on the Upsilon 1S prior.

Both modules are imported, never modified. The only thing added here is a loop
over run checkpoints and a JSON block per run.

Readout convention (fixed before the seeds ran):
  checkpoint   = <run>/best_<run>_stage1_deterministic_warmup.pt  (stage-1 best;
                 for these 20-epoch stage-1-only arms it is the same epoch as
                 best_model.pt - verified for the seed-1701 reference)
  decode       = whole prior, native noise multipliers (1.0 core / 0.25 tail),
                 noise realization seeded identically for every arm
  component    = FDL/component_id == 0 (Upsilon 1S) selected AFTER decoding
  fit          = binned least squares, Gaussian + linear background, 20 MeV bins,
                 fit range 9.00-9.90 GeV
  primary      = fitted 1S sigma / 84.416 MeV (the project's CMS fit), on the
                 continuum-reweighted prior (memory 1.69)
  secondary    = same on the ckkwl-independent prior (the honest-composition one)

Run::

    python seed_readout.py --device cuda \
        --run Run_H_kneeAmpTrain --run Run_H_kneeAmpTrain_s1 ... \
        --output-dir outputs/cms_Joint/bench_information/seed_robustness
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for candidate in (HERE, *HERE.parents):
    if (candidate / "scripts_joint").is_dir() and (candidate / "data").is_dir():
        REPO_ROOT = candidate
        break
else:  # pragma: no cover
    raise RuntimeError("could not locate the OTUS repository root")
for directory in (
    REPO_ROOT,
    REPO_ROOT / "scripts",
    REPO_ROOT / "scripts_sota",
    REPO_ROOT / "scripts_joint",
    REPO_ROOT / "scripts_joint" / "upsilon",
    REPO_ROOT / "scripts_joint" / "upsilon",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402

import upsilon_component_response_test as component_test  # noqa: E402
from kernel_amplitude_learned_figure import capture as capture_amplitude  # noqa: E402

DECODE_SEED = 20261017
AMPLITUDE_PRIOR = REPO_ROOT / "data" / "upsilon_prior_continuumReweighted.hdf5"
# The shipped-kernel reference arms used for the implied-scale normalisation.
AMPLITUDE_REFERENCES = {
    "MEANOFF_shipped": REPO_ROOT / "outputs" / "cms_Joint" / "Run_H_kneeStdMEANOFF"
    / "best_model.pt",
    "kneeAmp_hand1.10": REPO_ROOT / "outputs" / "cms_Joint" / "Run_H_kneeAmp"
    / "best_model.pt",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_run_dir(run_name: str, runs_root: Path) -> Path:
    path = runs_root / run_name
    if not path.is_dir():
        raise FileNotFoundError(f"run directory not found: {path}")
    return path


def resolve_stage1_checkpoint(run_dir: Path, run_name: str) -> Path:
    """The arm's stage-1 best checkpoint (memory 1.69 primary rule)."""
    path = run_dir / f"best_{run_name}_stage1_deterministic_warmup.pt"
    if not path.exists():
        candidates = sorted(run_dir.glob("best_*stage1_deterministic_warmup.pt"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"stage-1 best checkpoint not found for {run_name}: {candidates}"
            )
        path = candidates[0]
    return path


def decode_prior_whole(model, prior_path: Path, device, events: int = 0) -> dict:
    """Whole-prior decode with the component selected AFTER decoding."""
    import h5py

    with h5py.File(prior_path, "r") as handle:
        data = handle["FDL/zData"][:].astype(np.float64)
        component = handle["FDL/component_id"][:]
    if events:
        data, component = data[:events], component[:events]
    data = data.reshape(-1, 2, 4)
    truth_mass = component_test.mass_of(data)
    window = (truth_mass >= component_test.WINDOW[0]) & (
        truth_mass <= component_test.WINDOW[1]
    )
    in_signal = component == 0
    truth_purity = float(np.mean(in_signal[window])) if window.any() else float("nan")
    torch.manual_seed(DECODE_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(DECODE_SEED)
    decoded = component_test.decode(model, data, device)
    decoded_mass = component_test.mass_of(decoded)
    return {
        "decoded_mass": decoded_mass,
        "component": component,
        "in_signal": in_signal,
        "n_events": int(len(data)),
        "window_events": int(window.sum()),
        "truth_purity_in_window": truth_purity,
        "truth_1S_robust_width_mev": float(
            component_test.robust_half_width(truth_mass[in_signal]) * 1000.0
        ),
    }


def component_peak_block(sample: dict, edges: np.ndarray) -> dict:
    """Fit the decoded 1S component exactly as upsilon_component_response_test does."""
    decoded_mass = sample["decoded_mass"]
    in_signal = sample["in_signal"]
    component = sample["component"]
    sig = decoded_mass[in_signal]
    sig_counts, _ = np.histogram(sig, bins=edges)
    fit = component_test.fit_gaussian_plus_line(sig_counts, edges)
    decoded_window = (decoded_mass >= component_test.WINDOW[0]) & (
        decoded_mass <= component_test.WINDOW[1]
    )
    purity = float(np.mean(in_signal[decoded_window])) if decoded_window.any() else float("nan")
    retention = float(np.mean(decoded_window[in_signal]))
    cms_sigma = component_test.CMS_FIT["1S"]["sigma"]
    return {
        "signal_component_fit": fit,
        "signal_sigma_over_cms_mev": fit["sigma_gev"] / cms_sigma,
        "signal_sigma_mev": fit["sigma_gev"] * 1000.0,
        "cms_sigma_reference_mev": cms_sigma * 1000.0,
        "decoded_signal_robust_width_mev": float(
            component_test.robust_half_width(sig) * 1000.0
        ),
        "decoded_signal_median_gev": float(np.median(sig)),
        "signal_median_minus_cms_fit_mev": (
            float(np.median(sig)) - component_test.CMS_FIT["1S"]["mass"]
        ) * 1000.0,
        "decoded_purity_in_window": purity,
        "purity_shift": purity - sample["truth_purity_in_window"],
        "signal_window_retention": retention,
        "n_signal_events": int(in_signal.sum()),
        "n_events": sample["n_events"],
        "window_events": sample["window_events"],
        "truth_purity_in_window": sample["truth_purity_in_window"],
        "continuum_events": int((component == 3).sum()),
    }


def amplitude_block(model, device, prior_path: Path, events: int = 0) -> dict:
    """Memory 1.49 per-event amplitude readout, reused from the existing module."""
    import h5py

    with h5py.File(prior_path, "r") as handle:
        data = handle["FDL/zData"][:].astype(np.float64)
        component = handle["FDL/component_id"][:]
    if events:
        data, component = data[:events], component[:events]
    data = data.reshape(-1, 2, 4)
    sample = data[component == 0]
    flat = torch.as_tensor(
        np.ascontiguousarray(sample.reshape(len(sample), 8)), dtype=torch.float32, device=device
    )
    torch.manual_seed(DECODE_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(DECODE_SEED)
    captured = capture_amplitude(model, flat, device)
    per_step = []
    total_variance = 0.0
    for _, slot in sorted(captured.items()):
        rms = float(np.sqrt(np.mean(slot["sigma"][:, 0] ** 2)))
        per_step.append(rms)
        total_variance += rms**2
    total = float(np.sqrt(total_variance))
    factors = np.concatenate([slot["factor"][:, 0] for slot in captured.values()])
    per_step_factor = {
        str(index): {
            "median": float(np.median(slot["factor"][:, 0])),
            "mean": float(slot["factor"][:, 0].mean()),
            "p16": float(np.percentile(slot["factor"][:, 0], 16)),
            "p84": float(np.percentile(slot["factor"][:, 0], 84)),
        }
        for index, slot in sorted(captured.items())
    }
    hist_counts, hist_edges = np.histogram(factors, bins=np.linspace(0.45, 1.35, 60))
    return {
        "prior": str(prior_path),
        "n_signal_pairs": int(len(sample)),
        "per_step_rms": per_step,
        "total_injected": total,
        "factor_per_step": per_step_factor,
        "factor_mean": float(factors.mean()),
        "factor_median": float(np.median(factors)),
        "factor_p16": float(np.percentile(factors, 16)),
        "factor_p84": float(np.percentile(factors, 84)),
        "on_lower_clamp_fraction": float(np.mean(factors < 0.55)),
        "factor_histogram": {"counts": hist_counts.tolist(), "edges": hist_edges.tolist()},
    }


def measure_arm(
    arm_path: Path,
    run_name: str,
    device,
    priors: dict[str, Path],
    edges: np.ndarray,
    *,
    skip_amplitude: bool,
    prior_events: int,
) -> dict:
    model, checkpoint, config = load_frozen_model(arm_path, device)
    model.set_noise_multipliers(1.0, 0.25)  # native
    entry: dict = {
        "run_name": run_name,
        "arm_label": arm_path.parent.name,
        "checkpoint": str(arm_path),
        "checkpoint_sha256": sha256(arm_path),
        "global_epoch": checkpoint.get("global_epoch"),
        "stage": (checkpoint.get("stage") or {}).get("name"),
        "stage_epoch": checkpoint.get("stage_epoch"),
        "config_seed": config.get("seed"),
        "native_noise_multipliers": {"core": 1.0, "tail": 0.25},
        "decode_seed": DECODE_SEED,
        "component_selected_after_decode": True,
        "priors": {},
    }
    for prior_name, prior_path in priors.items():
        sample = decode_prior_whole(model, prior_path, device, events=prior_events)
        block = component_peak_block(sample, edges)
        block["prior_path"] = str(prior_path)
        entry["priors"][prior_name] = block
        print(
            f"  [{run_name}] {prior_name}: 1S sigma {block['signal_sigma_mev']:.2f} MeV "
            f"= {block['signal_sigma_over_cms_mev']:.3f} x CMS  "
            f"median-CMS {block['signal_median_minus_cms_fit_mev']:+.1f} MeV  "
            f"purity shift {block['purity_shift']:+.4f}  retention {block['signal_window_retention']:.4f}"
        )
    if not skip_amplitude:
        amplitude = amplitude_block(model, device, AMPLITUDE_PRIOR, events=prior_events)
        entry["amplitude"] = amplitude
        print(
            f"  [{run_name}] amplitude: total injected {amplitude['total_injected']:.5f} "
            f"(step rms {amplitude['per_step_rms'][0]:.5f}/{amplitude['per_step_rms'][1]:.5f})  "
            f"factor mean {amplitude['factor_mean']:.3f} median {amplitude['factor_median']:.3f}  "
            f"on lower clamp {amplitude['on_lower_clamp_fraction']:.3f}"
        )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="run_name to read out, repeatable (e.g. Run_H_kneeAmpTrain_s1)",
    )
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "outputs" / "cms_Joint")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "cms_Joint" / "bench_information" / "seed_robustness",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--prior-events",
        type=int,
        default=0,
        help="cap prior rows (0 = all); 0 is the memory-1.69 convention",
    )
    parser.add_argument("--skip-amplitude", action="store_true")
    parser.add_argument(
        "--prior",
        action="append",
        default=None,
        help="prior name from upsilon_component_response_test.PRIORS; repeatable "
        "(default: both, continuumReweighted is primary)",
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.prior:
        unknown = [name for name in args.prior if name not in component_test.PRIORS]
        if unknown:
            raise SystemExit(f"unknown prior(s) {unknown}; choices {list(component_test.PRIORS)}")
        priors = {name: component_test.PRIORS[name] for name in args.prior}
    else:
        priors = dict(component_test.PRIORS)
    edges = np.arange(9.00, 9.90 + 1e-9, 0.020)
    print(f"readout device: {device}; priors: {list(priors)}; events cap: {args.prior_events or 'all'}")

    # CMS side, same estimator (reported so the ratio's denominator is auditable).
    cms_mass = component_test.load_cms(component_test.CMS_CSV)
    cms_counts, _ = np.histogram(cms_mass, bins=edges)
    cms_fit = component_test.fit_gaussian_plus_line(cms_counts, edges)
    print(
        f"CMS: {len(cms_mass)} events; project fit sigma "
        f"{component_test.CMS_FIT['1S']['sigma']*1000:.2f} MeV; same-estimator refit "
        f"mu {cms_fit['mu_gev']:.4f} GeV sigma {cms_fit['sigma_gev']*1000:.2f} MeV"
    )

    payload: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "convention": "memory 1.69: stage-1 best checkpoint, whole-prior decode, component "
        "selected after decode, continuum-reweighted prior, Gaussian-equivalent fitted 1S peak "
        "/ CMS 84.42 MeV",
        "estimator": "scripts_joint/upsilon_component_response_test.py (imported, unmodified)",
        "amplitude_readout": "scripts_joint/kernel_amplitude_learned_figure.py:capture (imported, unmodified)",
        "device": str(device),
        "decode_seed": DECODE_SEED,
        "fit_range_gev": [9.00, 9.90],
        "bin_mev": 20.0,
        "cms_fit_reference": component_test.CMS_FIT,
        "cms_same_estimator_fit": cms_fit,
        "cms_events": int(len(cms_mass)),
        "primaries_prior": "continuumReweighted",
        "runs": {},
        "amplitude_references": {},
    }
    # Shipped-kernel reference arms, measured by the same amplitude code, so the
    # implied scale of each seed has a matched denominator.
    if not args.skip_amplitude:
        for label, path in AMPLITUDE_REFERENCES.items():
            if not path.exists():
                print(f"missing amplitude reference {label}: {path}")
                continue
            model, _checkpoint, _config = load_frozen_model(path, device)
            model.set_noise_multipliers(1.0, 0.25)
            payload["amplitude_references"][label] = {
                "checkpoint": str(path),
                **amplitude_block(model, device, AMPLITUDE_PRIOR, events=args.prior_events),
            }
            print(
                f"  [reference {label}] total injected "
                f"{payload['amplitude_references'][label]['total_injected']:.5f}"
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for run_name in args.run:
        run_dir = resolve_run_dir(run_name, args.runs_root)
        checkpoint = resolve_stage1_checkpoint(run_dir, run_name)
        print(f"\n== {run_name}: {checkpoint}")
        entry = measure_arm(
            checkpoint,
            run_name,
            device,
            priors,
            edges,
            skip_amplitude=args.skip_amplitude,
            prior_events=args.prior_events,
        )
        payload["runs"][run_name] = entry
        run_json = output_dir / f"readout_{run_name}.json"
        run_json.write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"  wrote {run_json}")

    # implied scale vs the shipped reference, where both are measured here
    shipped = payload["amplitude_references"].get("MEANOFF_shipped", {}).get("total_injected")
    hand = payload["amplitude_references"].get("kneeAmp_hand1.10", {}).get("total_injected")
    for entry in payload["runs"].values():
        amplitude = entry.get("amplitude")
        if amplitude and shipped:
            amplitude["implied_scale_vs_shipped"] = amplitude["total_injected"] / shipped
        if amplitude and hand and shipped:
            amplitude["implied_scale_vs_hand1.10"] = amplitude["total_injected"] / hand

    combined = output_dir / "seed_readout_runs.json"
    if combined.exists():
        previous = read_json(combined)
        previous_runs = previous.get("runs", {})
        previous_runs.update(payload["runs"])
        payload["runs"] = previous_runs
        if not payload["amplitude_references"]:
            payload["amplitude_references"] = previous.get("amplitude_references", {})
    combined.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nwrote {combined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
