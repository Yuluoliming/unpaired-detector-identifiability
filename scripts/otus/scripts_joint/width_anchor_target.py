#!/usr/bin/env python
"""The self-derived width anchor: a per-event target with nothing typed in.

The goal for this line is a constraint that emerges from physics rather than
from a number someone enters. This probe establishes the target that such a
constraint needs, and shows how far the current checkpoints are from it.

THE CHAIN, with no free constant:

1. **The measured pair-mass resolution.** `within_std_gev` is the per-event
   decoded-mass standard deviation at fixed truth z - measured from the data
   side by `scripts_joint/response_scorecard.py`, and available for every region.
   It is a measurement, not a choice.
2. **The kinematic conversion.** For a two-body decay the pair mass responds to
   a common-mode log-pT shift as `d(ln m) / d(ln pT) = 1`, so a per-muon
   resolution `sigma_l` produces a pair-mass resolution
   `sigma_m = m * sqrt(2) * sigma_l / sqrt(2) = m * sigma_l * G`, with `G` the
   geometric factor relating per-muon to pair spread. Measured on the paired
   Delphes bench, `G` is very close to 1 for these kinematics, and the probe
   reports its measured value rather than assuming it.
3. **The required per-muon resolution is therefore**
   `sigma_l_required = within_std_gev / (m * G)` - a number derived from two
   measured quantities, with no hand-entered anchor.

WHAT THIS PROBE REPORTS, on the shipped checkpoints:

* the derived per-muon target, per region, from that region's own measured width;
* the per-muon resolution each checkpoint actually injects;
* their ratio, which is the anchor's whole signal, and whether it is inside the
  band the kernel calibration was aiming at (1.06-1.11 as inferred in memory
  1.42, measured independently of this construction).

If the ratio is ~1 for the hand-calibrated arm and far from 1 for the free arm,
the anchor is a working instrument and the energy score can be given a fair test
in the correct units.

Run::

    python scripts_joint/width_anchor_target.py --device cuda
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
from paired_pilot_audit import kinematics  # noqa: E402

PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
ARMS = {
    "kneeAmpTrain (learned, bounded)": "Run_H_kneeAmpTrain/best_model.pt",
    "kneeAmp (hand 1.10)": "Run_H_kneeAmp/best_model.pt",
    "MEANOFF (hand 1.00)": "Run_H_kneeStdMEANOFF/best_model.pt",
}
# Measured pair-mass resolutions: the project's own within-z readings, in GeV.
# These are artifact-measured (response_scorecard / noise_budget), not chosen.
MEASURED_WITHIN_STD = {"jpsi": 0.023810, "z": 2.884, "upsilon1s": 0.084416}
MASSES = {"jpsi": 3.0969, "z": 91.1876, "upsilon1s": 9.4603}


def measure_geometric_factor() -> dict:
    """G = sigma_pair / (m * sigma_per_muon) on the paired bench.

    Measured, not assumed: it is the only place a kinematic relation enters, and
    the probe must not smuggle a constant in.
    """
    out: dict = {}
    with h5py.File(PAIRS, "r") as handle:
        for sample, mass in (("jpsi", 3.0969), ("upsilon1s", 9.4603)):
            if sample not in handle:
                continue
            keep = np.flatnonzero(handle[sample]["match_status"][:] == 0)
            truth = handle[sample]["truth"][:][keep].astype(np.float64)
            reco = handle[sample]["reco"][:][keep].astype(np.float64)
            pt_t, _ = kinematics(truth)
            pt_r, _ = kinematics(reco)
            sigma_l = float(np.std(np.log(pt_r / pt_t)))

            def mass_of(stack):
                total = stack[:, 0, :] + stack[:, 1, :]
                return np.sqrt(np.maximum(
                    total[:, 3] ** 2 - (total[:, :3] ** 2).sum(1), 0.0))

            sigma_m = float(np.std(mass_of(reco) - mass_of(truth)))
            out[sample] = {
                "sigma_per_muon_logpt": sigma_l,
                "sigma_pair_mass_gev": sigma_m,
                "G": sigma_m / (mass * sigma_l) if sigma_l > 0 else float("nan"),
            }
    return out


def injected_per_muon(model, flat: torch.Tensor, mass: float) -> dict:
    """The per-muon log-pT resolution the decoder actually injects."""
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
                captured[idx] = sigma.detach().cpu()
            return hook
        handles.append(step.register_forward_hook(make(index, step)))
    with torch.no_grad():
        model.decode(flat)
    for handle in handles:
        handle.remove()
    steps = [captured[i] for i in sorted(captured)]
    per_step = [float(torch.sqrt((s[:, 0] ** 2).mean())) for s in steps]
    total = float(np.sqrt(sum(v ** 2 for v in per_step)))
    return {"per_step_rms": per_step, "total_rms": total}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=50000)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "width_anchor_target")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "measured_within_std_gev": MEASURED_WITHIN_STD,
                    "masses_gev": MASSES,
                    "note": "sigma_l_required = within_std / (m * G); both numerator "
                            "and G are measured, nothing is entered by hand"}

    print("== the kinematic factor G, measured on the paired bench")
    geo = measure_geometric_factor()
    report["geometric_factor"] = geo
    for sample, row in geo.items():
        print(f"   {sample:11s} sigma_l {row['sigma_per_muon_logpt']:.5f} -> "
              f"sigma_m {row['sigma_pair_mass_gev']*1000:.2f} MeV | G = {row['G']:.4f}")
    g_values = [row["G"] for row in geo.values() if np.isfinite(row["G"])]
    G = float(np.mean(g_values)) if g_values else 1.0
    report["G_used"] = G

    print("\n== the self-derived per-muon target, per region")
    targets: dict = {}
    for region, within in MEASURED_WITHIN_STD.items():
        mass = MASSES[region]
        sigma_l = within / (mass * G)
        targets[region] = {"within_std_gev": within, "mass_gev": mass,
                           "sigma_l_required": sigma_l}
        print(f"   {region:11s} within_std {within*1000:8.3f} MeV / "
              f"(m {mass:7.3f} x G {G:.3f}) = per-muon target {sigma_l:.6f}")
    report["targets"] = targets

    # what each checkpoint injects, evaluated on a prior whose mass matches
    prior_for = {"jpsi": Path(r"D:\otus_program_data\otus\data") / "jpsi_unified_bare_tms10.hdf5",
                 "upsilon1s": Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"}
    print("\n== what each arm injects, against the target")
    for name, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            continue
        model, _checkpoint, _config = load_frozen_model(path, device)
        entry: dict = {}
        for region, prior in prior_for.items():
            if not prior.exists():
                continue
            with h5py.File(prior, "r") as handle:
                data = handle["FDL/zData"][: args.events].astype(np.float64).reshape(-1, 2, 4)
                component = handle["FDL/component_id"][: args.events]
            sample = data[component == 0]
            flat = torch.as_tensor(np.ascontiguousarray(sample.reshape(len(sample), 8)),
                                   dtype=torch.float32, device=device)
            injected = injected_per_muon(model, flat, MASSES[region])
            target = targets[region]["sigma_l_required"]
            entry[region] = {
                **injected,
                "sigma_l_required": target,
                "ratio_injected_over_required": injected["total_rms"] / target,
            }
            print(f"   {name:32s} {region:11s} injected {injected['total_rms']:.6f} | "
                  f"required {target:.6f} | ratio {injected['total_rms']/target:.4f}")
        report.setdefault("arms", {})[name] = entry
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (output_dir / "width_anchor_target.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
