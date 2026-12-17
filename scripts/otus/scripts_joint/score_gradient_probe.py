#!/usr/bin/env python
"""Is the scoring rule's gradient actually zero at the model's operating point?

Why this probe exists. Run_H_SR (180 epochs) reported the Gaussian log score
"pinned at 91.5 from epoch 1 to 180", and round 1 of this goal reproduced the
same number (93.69) on a different parameterisation. Both were read as "the term
sits on its floor and carries no gradient". That reading has never been checked
directly, and it decides whether the scoring-rule path is closed or merely
mis-scaled.

`scripts_joint/scoring_rules.py` is explicit that its `floor` is RELATIVE, the
score is scale-free, and "an absolute floor cannot work here ... callers must
standardise their coordinates so that a relative floor is meaningful". So the
question is whether `scripts/loss.py` in fact standardises, and whether at the
resulting operating point the `clamp_min(minimum)` is active.

What is measured, with no training:
  * the target sample's per-coordinate standard deviation (`reference`);
  * the per-event draw standard deviation (`scale`) at the model's own noise;
  * the implied floor `scale_floor * reference` and whether `scale` is clamped;
  * the derivative of the score with respect to the amplitude factor, obtained
    by finite difference on a multiplicative rescale of the injected sigma.
That last number is the verdict: if d(score)/d(amplitude) is not identically
zero, the term has a usable gradient and Run_H_SR failed for a different reason.

Run::

    python scripts_joint/score_gradient_probe.py --device cuda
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


try:
    from noise_layout import sigma_offset as noise_sigma_offset
except ImportError:  # scripts_joint/ added directly to sys.path
    from noise_layout import sigma_offset as noise_sigma_offset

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
from scoring_rules import gaussian_log_score_from_draws  # noqa: E402

ARMS = {
    "kneeAmpTrain (bounded mult.)": "Run_H_kneeAmpTrain/best_model.pt",
    "kneeAmp (frozen 1.10)": "Run_H_kneeAmp/best_model.pt",
}
PRIOR = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
# The scale floor actually configured in cms_Joint_runH_kneeAmpScore.yaml.
SCALE_FLOOR = 0.1


def injected_sigma(model, flat: torch.Tensor) -> list[torch.Tensor]:
    """The sigma each flow step actually injects, captured via a forward hook."""
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for index, step in enumerate(model.decoder.steps):
        def make(idx, module):
            def hook(_m, inputs, _o):
                coordinates, condition = inputs[0], inputs[1]
                with torch.no_grad():
                    floor = module._sigma_floor(coordinates)
                    mode = str(getattr(module, "noise_amplitude_mode", ""))
                    if mode == "kernel_trainable":
                        _sig_off = noise_sigma_offset(module.head)
                        raw = module.head(module.backbone(condition))[:, _sig_off:_sig_off + 6]
                        sigma = floor * (1.0 + float(module.amplitude_epsilon)
                                         * torch.tanh(raw))
                    else:
                        sigma = floor
                captured[idx] = sigma
            return hook
        handles.append(step.register_forward_hook(make(index, step)))
    with torch.no_grad():
        model.decode(flat)
    for handle in handles:
        handle.remove()
    return [captured[i] for i in sorted(captured)]


def score_at(model, flat: torch.Tensor, *, scale_multiplier: float, draws: int,
             floor: float) -> tuple[float, dict]:
    """Gaussian log score with the injected sigma scaled by `scale_multiplier`."""
    original = []
    for step in model.decoder.steps:
        original.append(float(step.amplitude_epsilon))
        step.amplitude_epsilon = float(step.amplitude_epsilon) * scale_multiplier
    try:
        with torch.no_grad():
            decoded = torch.stack(
                [model.decode(flat) for _ in range(draws)], dim=0
            )                                    # (m, n, 8)
            # pair mass per draw, kept as a (m, n, 1) column so the score's
            # `_stack_draws` sees the (draws, events, dimension) layout it wants
            total = decoded.reshape(draws, flat.shape[0], 2, 4).sum(dim=2)
            squared = total[..., 3] ** 2 - (total[..., :3] ** 2).sum(-1)
            masses = torch.sqrt(torch.clamp(squared, min=0.0)).unsqueeze(-1)
        target = masses[0]
        value = gaussian_log_score_from_draws(masses, target, floor=floor)
        scale = masses.std(dim=0, unbiased=False)
        reference = target.detach().std(unbiased=False)
        detail = {
            "reference_gev": float(reference),
            "minimum_gev": float(floor * reference),
            "scale_median_gev": float(scale.median()),
            "scale_q10_gev": float(scale.quantile(0.10)),
            "clamped_fraction": float((scale <= floor * reference).float().mean()),
            "score": float(value),
        }
        return float(value), detail
    finally:
        for step, value in zip(model.decoder.steps, original):
            step.amplitude_epsilon = value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=2048)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "score_gradient")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(PRIOR, "r") as handle:
        data = handle["FDL/zData"][: args.events].astype(np.float64).reshape(-1, 2, 4)
        component = handle["FDL/component_id"][: args.events]
    sample = data[component == 0]
    flat = torch.as_tensor(np.ascontiguousarray(sample.reshape(len(sample), 8)),
                           dtype=torch.float32, device=device)
    print(f"sample: Upsilon 1S, {len(sample)} pairs, {args.draws} draws, "
          f"scale_floor = {SCALE_FLOOR}")

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "n_events": int(len(sample)), "draws": args.draws,
                    "scale_floor": SCALE_FLOOR, "arms": {}}
    for name, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            print(f"missing {name}")
            continue
        model, _checkpoint, _config = load_frozen_model(path, device)

        # what the steps actually inject, for the record
        sigmas = injected_sigma(model, flat)
        injected_rms = [float(torch.sqrt((s[:, 0] ** 2).mean())) for s in sigmas]

        baseline, detail = score_at(model, flat, scale_multiplier=1.0,
                                    draws=args.draws, floor=SCALE_FLOOR)
        # finite difference in the amplitude; the injected sigma is proportional
        # to (1 + eps*tanh), so rescaling amplitude_epsilon rescales the
        # correction while leaving the kernel floor in place
        ladder = []
        for multiplier in (0.5, 0.8, 0.95, 1.05, 1.2, 1.6, 2.5):
            value, step_detail = score_at(model, flat, scale_multiplier=multiplier,
                                          draws=args.draws, floor=SCALE_FLOOR)
            ladder.append({"amplitude_multiplier": multiplier, "score": value,
                           "scale_median_gev": step_detail["scale_median_gev"],
                           "clamped_fraction": step_detail["clamped_fraction"]})
            print(f"   {name:30s} amp x{multiplier:4.2f} -> score {value:9.4f} | "
                  f"scale median {step_detail['scale_median_gev']*1000:7.3f} MeV | "
                  f"clamped {step_detail['clamped_fraction']*100:5.1f}%")
        scores = np.array([row["score"] for row in ladder])
        entry = {
            "injected_sigma_rms_per_step": injected_rms,
            "baseline": detail,
            "ladder": ladder,
            "score_range_over_amplitude": float(scores.max() - scores.min()),
            "score_monotone": bool(np.all(np.diff(scores) > 0)
                                   or np.all(np.diff(scores) < 0)),
            "clamped_fraction_baseline": detail["clamped_fraction"],
        }
        # a usable instrument moves as the amplitude moves
        entry["gradient_is_nonzero"] = bool(entry["score_range_over_amplitude"] > 1e-3)
        report["arms"][name] = entry
        print(f"   -> score range over a 5x amplitude change: "
              f"{entry['score_range_over_amplitude']:.4f} | clamped at baseline "
              f"{detail['clamped_fraction']*100:.1f}%")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (output_dir / "score_gradient.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
