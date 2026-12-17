#!/usr/bin/env python
"""Measure the noise the decoder ACTUALLY injects, to settle section 1.39's contradiction.

The contradiction. `kernel_gap_decomposition.py` evaluates the kernel amplitude
analytically from the run's offset/slope tables and reports it as ~0.48x the
measured per-muon response at the Upsilon scale, while the decoded 1S PEAK fits at
0.906-0.936x the CMS resolution. A 2x-narrow law should give a 2x-narrow peak.
Exactly one of the two is wrong.

Three independent readings of the same quantity:

1. **injected** - a forward hook on each flow step recomputes exactly what the
   step's own code path produces: `_sigma_floor(coordinates)` x the step's live
   noise multiplier, plus whether `freeze_noise_amplitude` is on and which mean
   mode is active. Nothing is inferred;
2. **empirical** - decode the same muons twice with the RNG pinned to the same
   seed. The deterministic mean map is identical across the two draws, so
   `log(pT_a/pT_b)` is the injected noise realisation itself, with no assumption
   about its shape;
3. **analytic** - the config-level law that the other script used.

If (2) != (1), the amplitude is not the only channel reaching the output. If
(1) != (3), the analytic law is mis-derived.

Run::

    python scripts_joint/decoder_noise_hook_probe.py --device cuda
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
from paired_pilot_audit import card_r, kinematics  # noqa: E402

ARMS = {
    "no map (MEANOFF)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdMEANOFF"
    / "best_model.pt",
    "learned-3 (LEARNED3)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdLEARNED3"
    / "best_model.pt",
    "free MLP (kneeStd)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt",
    "kernel refit (kneeShape)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeShape"
    / "best_model.pt",
}
PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
SAMPLE = "upsilon1s"
CORE_MULT, TAIL_MULT = 1.0, 0.25


def pt_of(stack: np.ndarray) -> np.ndarray:
    return np.hypot(stack[..., 0], stack[..., 1])


def analytic_kernel_sigma(pt: np.ndarray, abs_eta: np.ndarray, model) -> np.ndarray:
    """The config-level law, evaluated the way `kernel_gap_decomposition.py` does."""
    spec = model.decoder.steps[0].sigma_floor_spec
    offset = np.asarray(spec["linear_offset"], dtype=np.float64)
    slope = np.asarray(spec["linear_slope"], dtype=np.float64)
    edges = np.asarray(spec["eta_bins"], dtype=np.float64)
    knee = float(spec.get("knee_pt_gev", 0.0))
    raw_floor = getattr(model.decoder.steps[0], "core_sigma_floors", [0.001])
    if torch.is_tensor(raw_floor):
        raw_floor = raw_floor.detach().cpu().numpy()
    floor = float(np.atleast_1d(np.asarray(raw_floor))[0])
    index = np.clip(np.searchsorted(edges, abs_eta, side="right") - 1, 0, len(offset) - 1)
    return np.maximum(offset[index] + slope[index] * np.clip(pt - knee, 0.0, None), floor)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "decoder_noise_hook")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(PAIRS, "r") as handle:
        keep = np.flatnonzero(handle[SAMPLE]["match_status"][:] == 0)
        truth = handle[SAMPLE]["truth"][:][keep][: args.events].astype(np.float64)
        reco = handle[SAMPLE]["reco"][:][keep][: args.events].astype(np.float64)
    pt, eta = kinematics(truth)
    abs_eta = np.abs(eta)
    measured = float(np.std(np.log(pt_of(reco) / pt_of(truth))))
    declared = float(np.sqrt(np.mean(card_r(pt, abs_eta) ** 2)))
    print(f"target ({SAMPLE}): Delphes measured {measured:.5f} per muon, "
          f"declared {declared:.5f}; median pT {np.median(pt):.2f} GeV, "
          f"median |eta| {np.median(abs_eta):.2f}")

    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample": SAMPLE, "n_pairs": int(len(truth)),
        "delphes_measured": measured, "delphes_declared": declared,
        "median_pt_gev": float(np.median(pt)), "median_abs_eta": float(np.median(abs_eta)),
        "noise_multipliers_set": {"core": CORE_MULT, "tail": TAIL_MULT},
        "arms": {},
    }
    flat = torch.as_tensor(np.ascontiguousarray(truth.reshape(len(truth), 8)),
                           dtype=torch.float32, device=device)

    for name, path in ARMS.items():
        if not path.exists():
            print(f"missing {name}")
            continue
        model, checkpoint, _config = load_frozen_model(path, device)
        model.set_noise_multipliers(CORE_MULT, TAIL_MULT)

        # ---- (1) what the steps' own code path produces, captured by a hook
        captured: dict[int, dict] = {}
        handles = []
        for index, step in enumerate(model.decoder.steps):
            def make(step_index, step_module):
                def hook(_module, inputs, _output):
                    coordinates, condition = inputs[0], inputs[1]
                    with torch.no_grad():
                        response = step_module.head(step_module.backbone(condition))
                        _mean_raw, _core_raw, _tail_raw = response.split(6, dim=1)
                        spec = getattr(step_module, "sigma_floor_spec", None)
                        if spec:
                            core_sigma = step_module._sigma_floor(coordinates)
                            tail_sigma = core_sigma * float(spec.get("tail_ratio", 0.0))
                        else:
                            core_sigma = torch.zeros_like(coordinates)
                            tail_sigma = torch.zeros_like(coordinates)
                        captured[step_index] = {
                            "core_sigma": core_sigma.detach().cpu().numpy().copy(),
                            "tail_sigma": tail_sigma.detach().cpu().numpy().copy(),
                            "core_mult": float(step_module.core_noise_multiplier),
                            "tail_mult": float(step_module.tail_noise_multiplier),
                            "freeze": bool(getattr(
                                step_module, "freeze_noise_amplitude", False)),
                            "mean_mode": str(step_module.mean_mode),
                        }
                return hook
            handles.append(step.register_forward_hook(make(index, step)))

        with torch.no_grad():
            model.decode(flat)
        for handle in handles:
            handle.remove()

        # ---- (2) the noise realisation itself, captured as it is generated.
        # Two pinned draws of the whole decode turned out to be an unreliable way
        # to isolate the noise (measured: under `torch.no_grad()` the two draws
        # come back bit-identical, outside it they differ), so instead the exact
        # tensors that enter the output are recorded: `randn_like` for the core
        # channel and the Gamma-formed heavy noise for the tail.
        injected: dict[int, dict] = {}
        real_randn = torch.randn_like
        real_gamma = torch.distributions.Gamma.rsample
        counter = {"step": -1}

        def spy_randn(tensor, **kwargs):
            value = real_randn(tensor, **kwargs)
            injected.setdefault(counter["step"], {})["core_noise"] = value.detach().cpu().numpy()
            return value

        def spy_gamma(self, sample_shape=torch.Size()):
            value = real_gamma(self, sample_shape)
            injected.setdefault(counter["step"], {})["inverse_scale"] = value.detach().cpu().numpy()
            return value

        torch.randn_like = spy_randn
        torch.distributions.Gamma.rsample = spy_gamma
        handles = []
        for index, step in enumerate(model.decoder.steps):
            def make_start(step_index):
                def hook(_module, _inputs):
                    counter["step"] = step_index
                return hook
            handles.append(step.register_forward_pre_hook(make_start(index)))
        try:
            with torch.no_grad():
                model.decode(flat)
        finally:
            torch.randn_like = real_randn
            torch.distributions.Gamma.rsample = real_gamma
            for handle in handles:
                handle.remove()

        # ---- (3) analytic
        analytic = analytic_kernel_sigma(pt, abs_eta, model)

        entry: dict = {
            "checkpoint_epoch": checkpoint.get("global_epoch"),
            "steps": {},
            "analytic_sigma": float(np.sqrt(np.mean(analytic ** 2))),
            "analytic_over_measured": float(np.sqrt(np.mean(analytic ** 2)) / measured),
        }
        for index, row in sorted(captured.items()):
            core = row["core_sigma"][:, 0]
            effective = core * row["core_mult"]
            noise = injected.get(index, {}).get("core_noise")
            empirical_step = None
            if noise is not None:
                drawn = noise[:, 0] if noise.ndim == 2 else noise
                empirical_step = float(np.std(effective * drawn))
            entry["steps"][str(index)] = {
                "core_sigma_rms_logpt": float(np.sqrt(np.mean(core ** 2))),
                "core_sigma_median_logpt": float(np.median(core)),
                "core_multiplier_at_forward": row["core_mult"],
                "tail_multiplier_at_forward": row["tail_mult"],
                "freeze_noise_amplitude": row["freeze"],
                "mean_mode": row["mean_mode"],
                "effective_core_rms_logpt": float(np.sqrt(np.mean(effective ** 2))),
                "injected_core_std_logpt": empirical_step,
                "core_noise_draw_std": float(np.std(drawn)) if noise is not None else None,
            }
        entry["injected_core_total"] = float(np.sqrt(sum(
            step_entry["injected_core_std_logpt"] ** 2
            for step_entry in entry["steps"].values()
            if step_entry["injected_core_std_logpt"] is not None
        )))
        entry["injected_over_measured"] = entry["injected_core_total"] / measured
        report["arms"][name] = entry
        print(f"\n== {name} (epoch {entry['checkpoint_epoch']})")
        for index, step_entry in entry["steps"].items():
            print(f"   step {index}: core_sigma RMS {step_entry['core_sigma_rms_logpt']:.5f} "
                  f"x live mult {step_entry['core_multiplier_at_forward']:.2f} "
                  f"-> injected std {step_entry['injected_core_std_logpt']:.5f}   "
                  f"[freeze={step_entry['freeze_noise_amplitude']}, "
                  f"mean_mode={step_entry['mean_mode']}]")
        print(f"   (1) injected core, both steps in quadrature  "
              f"{entry['injected_core_total']:.5f} = {entry['injected_over_measured']:.3f} x measured")
        print(f"   (3) analytic config-level sigma              "
              f"{entry['analytic_sigma']:.5f} = {entry['analytic_over_measured']:.3f} x measured")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (output_dir / "decoder_noise_hook.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
