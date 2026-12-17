#!/usr/bin/env python
"""Does the mean map carry the mass width? A mean-map ablation on the paired bench.

Companion to ``mean_map_flatness_probe.py``. For each decoder configuration
(trained / mean map switched off / shrunk) it reports, per sample:

* the dimuon invariant-mass width of the decoded events and of the truth input,
* the per-muon log-pT spread,
* the CMS data mass width in the same window, read from the project's own
  selection on the Run2012BC DoubleMuParked file (artifact, not re-derived here).

Read-only. Writes only the JSON named by ``--output``.

Run::

    python scripts_joint/mean_map_mass_width_probe.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402
from mean_map_flatness_probe import MeanMapPerturbation  # noqa: E402

DEFAULT_CHECKPOINT = (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt"
)
DEFAULT_PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
DEFAULT_MASS_CACHE = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "cms_masses_cache.npz"
SAMPLES = ("jpsi", "z", "upsilon1s")
WINDOWS = {"jpsi": (2.9, 3.3), "z": (80.0, 100.0), "upsilon1s": (9.2, 9.7)}


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


def pair_pt(stack: np.ndarray) -> np.ndarray:
    return np.hypot(stack[..., 0, 0] + stack[..., 1, 0], stack[..., 0, 1] + stack[..., 1, 1])


def robust_half_width(values: np.ndarray) -> float:
    q16, q84 = np.percentile(values, [16, 84])
    return float((q84 - q16) / 2.0)


def decode(model, truth: np.ndarray, *, draws: int, device, seed: int, batch_size: int = 4096) -> np.ndarray:
    flat = truth.reshape(len(truth), 8).astype(np.float32)
    out = np.empty((draws, len(truth), 2, 4), dtype=np.float64)
    with torch.no_grad():
        for draw in range(draws):
            torch.manual_seed(seed + draw)
            for start in range(0, len(flat), batch_size):
                block_np = flat[start:start + batch_size]
                block = torch.as_tensor(np.ascontiguousarray(block_np), dtype=torch.float32, device=device)
                decoded = model.decode(block).detach().cpu().numpy().reshape(len(block_np), 2, 4)
                out[draw, start:start + len(block_np)] = decoded
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--mass-cache", type=Path, default=DEFAULT_MASS_CACHE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=8000)
    parser.add_argument("--draws", type=int, default=6)
    parser.add_argument("--shrink", type=float, nargs="*", default=[0.9, 0.5])
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--output", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "mean_map_flatness"
                        / "mean_map_mass_width.json")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    model, checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    print(f"checkpoint {args.checkpoint.name} epoch {checkpoint.get('global_epoch')} on {device}")

    with h5py.File(args.pairs.expanduser().resolve(), "r") as data:
        truth_by_sample = {}
        reference_by_sample = {}
        for sample in SAMPLES:
            if sample not in data:
                continue
            keep = np.flatnonzero(data[sample]["match_status"][:] == 0)[: args.events]
            truth_by_sample[sample] = data[sample]["truth"][:][keep].astype(np.float64)
            reference_by_sample[sample] = data[sample]["reco"][:][keep].astype(np.float64)

    cms_masses = None
    mass_cache = args.mass_cache.expanduser().resolve()
    if mass_cache.exists():
        with np.load(mass_cache) as cache:
            cms_masses = cache[list(cache.keys())[0]]

    perturbation = MeanMapPerturbation(model)
    configurations = [("trained", "none", 0.0), ("mean_off", "zero", 1.0)]
    for shrink in args.shrink:
        configurations.append((f"shrink_{shrink:g}", "shrink", float(shrink)))

    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "checkpoint_epoch": checkpoint.get("global_epoch"),
        "events": int(args.events),
        "draws": int(args.draws),
        "samples": {},
        "cms_mass_cache": str(mass_cache) if cms_masses is not None else None,
    }

    for label, mode, shrink in configurations:
        perturbation.mode = mode
        perturbation.shrink = shrink
        for sample, truth in truth_by_sample.items():
            draws = decode(model, truth, draws=args.draws, device=device, seed=args.seed)
            mass_draws = mass_of(draws)                       # (draws, N)
            reference_mass = mass_of(reference_by_sample[sample])
            low, high = WINDOWS[sample]
            inside = (mass_draws >= low) & (mass_draws <= high)
            entry = {
                "truth_mass_median": float(np.median(mass_of(truth))),
                "reference_mass_median": float(np.median(reference_mass)),
                "decoded_mass_median": float(np.median(mass_draws)),
                "decoded_mass_std": float(np.std(mass_draws)),
                "decoded_mass_robust": robust_half_width(mass_draws.ravel()),
                "reference_mass_std": float(np.std(reference_mass)),
                "reference_mass_robust": robust_half_width(reference_mass),
                "window_retention": float(np.mean(inside)),
                "decoded_pair_pt_median": float(np.median(pair_pt(draws))),
                "reference_pair_pt_median": float(np.median(pair_pt(reference_by_sample[sample]))),
                "truth_pair_pt_median": float(np.median(pair_pt(truth))),
                "window": [low, high],
            }
            report["samples"].setdefault(sample, {})[label] = entry
        print(f"[{label}] done")

    if cms_masses is not None:
        report["cms_data"] = {}
        for sample in truth_by_sample:
            low, high = WINDOWS[sample]
            selected = cms_masses[(cms_masses >= low) & (cms_masses <= high)]
            if selected.size > 100:
                report["cms_data"][sample] = {
                    "n": int(selected.size),
                    "median": float(np.median(selected)),
                    "std": float(np.std(selected)),
                    "robust": robust_half_width(selected),
                    "window": [low, high],
                }

    perturbation.mode = "none"
    perturbation.shrink = 0.0
    perturbation.close()

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== decoded mass width per configuration ===")
    header = f"  {'sample':11s} " + " ".join(f"{label:>12s}" for label, _m, _s in configurations)
    print(header + f" {'reference':>12s} {'CMS data':>12s}")
    for sample, blocks in report["samples"].items():
        row = " ".join(f"{blocks[label]['decoded_mass_robust']:12.4f}" for label, _m, _s in configurations)
        reference = blocks["trained"]["reference_mass_robust"]
        cms = report.get("cms_data", {}).get(sample, {}).get("robust")
        cms_text = f"{cms:12.4f}" if cms is not None else f"{'n/a':>12s}"
        print(f"  {sample:11s} {row} {reference:12.4f} {cms_text}")
    print("\n(robust half-width = (q84 - q16) / 2 of the dimuon invariant mass in the window)")
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
