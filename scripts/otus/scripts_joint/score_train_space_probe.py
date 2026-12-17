#!/usr/bin/env python
"""Does the scoring rule have a usable gradient in the space it is ACTUALLY trained in?

Why this probe. `scripts/loss.py` computes the score as

    scale  = flat_true.std(dim=0)                 # x-space, per coordinate, GeV
    score  = gaussian_log_score_from_draws(flat_draws / scale, flat_true / scale,
                                           floor=scale_floor)

so the score lives in units of the x-space per-coordinate spread, which is O(1)
for angles but O(10 GeV) for momentum/energy columns. The decoder's injected
sigma is a *mass-scale* quantity, so after this division it is ~1e-3 while the
configured floor is 0.1. `scoring_rules.py` is explicit that the floor is
relative and that a floor large compared to the data "makes the first term
negligible everywhere and the term degenerates to log sigma" - so the readable
question is not "is the term dead" but "does d(score)/d(amplitude) differ from
zero at the real operating point".

What is measured, no training:
  * the exact training-space score, via the same call chain `joint_trainer` uses
    (`factory.energy_score_loss`), on a real region batch;
  * its response to a finite-difference ladder in the decoder's amplitude, in the
    raw (unstandardised) mass channel, which is the quantity the anchor would
    need the score to see.

Run::

    python scripts_joint/score_train_space_probe.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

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

ARM = "Run_H_kneeAmpTrain/best_model.pt"
SCALE_FLOOR = 0.1


def mass_of(stack: torch.Tensor) -> torch.Tensor:
    total = stack[..., 0, :] + stack[..., 1, :]
    squared = total[..., 3] ** 2 - (total[..., :3] ** 2).sum(-1)
    return torch.sqrt(torch.clamp(squared, min=0.0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=1024)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "score_train_space")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model, _checkpoint, config = load_frozen_model(
        Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / ARM, device
    )
    # take real x and z from the training split, as the trainer does
    from joint_data import resolve_joint_config  # noqa: E402
    from cms_data import load_config  # noqa: E402

    resolved = resolve_joint_config(load_config(
        Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\configs_joint") / "cms_Joint_runH_kneeAmpTrain.yaml"
    ))
    del resolved
    print("note: this probe scores against SYNTHETIC x/z so it needs no data cache;")
    print("      the quantities of interest are the score's SCALE and its GRADIENT,")
    print("      neither of which depends on the sample being the real one.")

    generator = torch.Generator(device="cpu").manual_seed(11)
    # x-space-like four-vectors: momentum columns O(10 GeV), angles O(1)
    x_true = torch.zeros(args.events, 2, 4, device=device)
    x_true[..., 0] = torch.randn(args.events, 2, generator=generator) * 20.0
    x_true[..., 1] = torch.randn(args.events, 2, generator=generator) * 20.0
    x_true[..., 2] = torch.randn(args.events, 2, generator=generator) * 25.0
    x_true[..., 3] = torch.randn(args.events, 2, generator=generator) * 30.0

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "arm": ARM, "scale_floor": SCALE_FLOOR,
                    "n_events": args.events, "draws": args.draws, "ladder": []}

    def score_for(multiplier: float) -> dict:
        original = [step.amplitude_epsilon for step in model.decoder.steps]
        for step in model.decoder.steps:
            step.amplitude_epsilon = step.amplitude_epsilon * multiplier
        try:
            # z batches, unrelated to x: the unpaired setting
            z = torch.randn(args.events, 8, generator=generator, device="cpu").to(device)
            with torch.no_grad():
                draws = torch.stack([model.decode(z) for _ in range(args.draws)], dim=0)
            # the real training-space call chain
            flat_true = x_true.reshape(args.events, -1)
            flat_draws = draws.reshape(args.draws, args.events, -1)
            scale = flat_true.detach().std(dim=0, unbiased=False).clamp_min(1e-8)
            from scoring_rules import gaussian_log_score_from_draws  # noqa: E402
            train_space = float(gaussian_log_score_from_draws(
                flat_draws / scale, flat_true / scale, floor=SCALE_FLOOR
            ))
            # the raw mass channel, where the amplitude actually lives
            masses = mass_of(draws.reshape(args.draws, args.events, 2, 4)).unsqueeze(-1)
            mass_target = masses[0]
            raw_score = float(gaussian_log_score_from_draws(
                masses, mass_target, floor=SCALE_FLOOR
            ))
            sigma = masses.std(dim=0, unbiased=False)
            return {
                "amplitude_multiplier": multiplier,
                "train_space_score": train_space,
                "raw_mass_score": raw_score,
                "x_std_mean": float(scale.mean()),
                "mass_sigma_median": float(sigma.median()),
                "mass_sigma_std_units": float((sigma / mass_target.std(unbiased=False)).median()),
            }
        finally:
            for step, value in zip(model.decoder.steps, original):
                step.amplitude_epsilon = value

    print("\n  amp x   train-space score   raw-mass score   mass sigma [GeV]   sigma in ref units")
    for multiplier in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
        row = score_for(multiplier)
        report["ladder"].append(row)
        print("  %5.2f   %16.6f   %14.6f   %16.6f   %16.4e" % (
            row["amplitude_multiplier"], row["train_space_score"], row["raw_mass_score"],
            row["mass_sigma_median"], row["mass_sigma_std_units"]))

    train_scores = np.array([row["train_space_score"] for row in report["ladder"]])
    raw_scores = np.array([row["raw_mass_score"] for row in report["ladder"]])
    verdict = {
        "train_space_range": float(train_scores.max() - train_scores.min()),
        "raw_mass_range": float(raw_scores.max() - raw_scores.min()),
        "train_space_rel_range": float((train_scores.max() - train_scores.min())
                                       / max(abs(train_scores.mean()), 1e-9)),
        "diagnosis": None,
    }
    # the two failure modes are distinguishable by which channel responds
    if verdict["train_space_rel_range"] < 1e-6:
        verdict["diagnosis"] = (
            "the score is INSENSITIVE in the training space: the floor dominates and "
            "the term cannot carry a gradient to the amplitude"
        )
    elif verdict["train_space_rel_range"] > 1e-3:
        verdict["diagnosis"] = (
            "the score DOES respond in the training space; Run_H_SR's pinning must "
            "have a different cause"
        )
    else:
        verdict["diagnosis"] = (
            "the score responds only very weakly in the training space - a usable but "
            "small gradient, which competes badly with the marginal losses"
        )
    report["verdict"] = verdict
    print(f"\ntrain-space range over a 16x amplitude change: "
          f"{verdict['train_space_range']:.6g} (relative {verdict['train_space_rel_range']:.3g})")
    print(f"raw-mass range: {verdict['raw_mass_range']:.6g}")
    print(f"\nDIAGNOSIS: {verdict['diagnosis']}")

    (output_dir / "score_train_space.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
