#!/usr/bin/env python
"""Plot what the trained decoder actually does on the P1a bench ("decode view").

For each region the script decodes the *same* truth events the Delphes bench uses
and draws four panels:

1. per-muon response: the distribution of log(pT_reco/pT_truth) for the model
   (all noise draws) against the measured Delphes reference;
2. pair transverse momentum: the same comparison for the dimuon system;
3. dimuon mass: truth input, Delphes reference, and the model;
4. fixed-truth examples: for a few truth events, the model's draws of
   (pT of mu- , pT of mu+) around the truth point - the mass-preserving
   redistribution is visible by eye.

Read-only: loads a checkpoint, decodes, writes PNGs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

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
from model_on_bench import decode_draws, log_ratio, stacked_mass  # noqa: E402
from paired_pilot_audit import kinematics, mass_of  # noqa: E402

SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}
MU = 0.105658


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
                        / "best_RunHkneeStd_stage1_deterministic_warmup.pt")
    parser.add_argument("--package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--events", type=int, default=1500)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--examples", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "figures")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    model, checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    multipliers = checkpoint.get("noise_multipliers") or {}
    core, tail = float(multipliers.get("decoder_core", 1.0)), float(multipliers.get("decoder_tail", 1.0))
    print(f"checkpoint {args.checkpoint.name} epoch {checkpoint.get('global_epoch')} "
          f"noise ({core}, {tail}) device {device}")

    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.package.expanduser().resolve(), "r") as data:
        for sample in SAMPLES:
            if sample not in data:
                continue
            status = data[sample]["match_status"][:]
            keep = status == 0
            truth_all = data[sample]["truth"][:].astype(np.float64)[keep]
            reference_all = data[sample]["reco"][:].astype(np.float64)[keep]
            if len(truth_all) > args.events:
                pick = rng.choice(len(truth_all), size=args.events, replace=False)
                truth, reference = truth_all[pick], reference_all[pick]
            else:
                truth, reference = truth_all, reference_all
                pick = np.arange(len(truth_all))

            draws = decode_draws(model, truth, draws=args.draws, device=device,
                                 batch_size=4096, seed=args.seed, core=core, tail=tail)
            model_log = log_ratio(draws, truth[None, ...]).ravel()
            reference_log = log_ratio(reference, truth).ravel()
            mass_truth = mass_of(truth)
            mass_reference = mass_of(reference)
            mass_model = stacked_mass(draws).ravel()
            pt_truth, _eta = kinematics(truth)
            pt_reference, _ = kinematics(reference)
            pt_model, _ = kinematics(draws)

            def pair_pt(pair: np.ndarray) -> np.ndarray:
                return np.hypot(pair[..., 0, 0] + pair[..., 1, 0], pair[..., 0, 1] + pair[..., 1, 1])

            pair_pt_truth = pair_pt(truth)
            pair_pt_reference = pair_pt(reference)
            pair_pt_model = pair_pt(draws).ravel()
            log_pair = np.log(pair_pt_model / np.repeat(pair_pt_truth, args.draws))
            log_pair_reference = np.log(pair_pt_reference / pair_pt_truth)

            fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
            label = LABELS.get(sample, sample)

            # 1. per-muon response
            bins = np.linspace(-0.55, 0.55, 121)
            axes[0, 0].hist(reference_log, bins=bins, density=True, histtype="step", lw=1.8,
                            color="tab:blue", label=f"Delphes reference (std {np.std(reference_log):.4f})")
            axes[0, 0].hist(model_log, bins=bins, density=True, histtype="step", lw=1.8,
                            color="tab:red", label=f"model draws (std {np.std(model_log):.4f})")
            axes[0, 0].set_yscale("log")
            axes[0, 0].set_xlabel(r"$\log(p_T^{reco}/p_T^{truth})$ per muon")
            axes[0, 0].set_ylabel("density")
            axes[0, 0].set_title(f"{label}: per-muon response ({args.events} truth events, {args.draws} draws)")
            axes[0, 0].legend(frameon=False, fontsize=8)
            axes[0, 0].grid(alpha=0.25)

            # 2. pair pT
            axes[0, 1].hist(log_pair_reference, bins=np.linspace(-0.6, 0.6, 121), density=True,
                            histtype="step", lw=1.8, color="tab:blue",
                            label=f"reference (mean {np.mean(log_pair_reference):+.4f})")
            axes[0, 1].hist(log_pair, bins=np.linspace(-0.6, 0.6, 121), density=True,
                            histtype="step", lw=1.8, color="tab:red",
                            label=f"model (mean {np.mean(log_pair):+.4f})")
            axes[0, 1].set_yscale("log")
            axes[0, 1].set_xlabel(r"$\log(\mathrm{pair}\,p_T^{reco}/\mathrm{pair}\,p_T^{truth})$")
            axes[0, 1].set_ylabel("density")
            axes[0, 1].set_title(f"{label}: dimuon transverse momentum")
            axes[0, 1].legend(frameon=False, fontsize=8)
            axes[0, 1].grid(alpha=0.25)

            # 3. mass
            window = np.linspace(np.percentile(mass_truth, 0.1), np.percentile(mass_truth, 99.9), 121)
            axes[1, 0].hist(mass_truth, bins=window, density=True, histtype="step", lw=1.8,
                            color="black", label="truth input")
            axes[1, 0].hist(mass_reference, bins=window, density=True, histtype="step", lw=1.8,
                            color="tab:blue", label="Delphes reference")
            axes[1, 0].hist(mass_model, bins=window, density=True, histtype="step", lw=1.8,
                            color="tab:red", label="model draws")
            axes[1, 0].set_yscale("log")
            axes[1, 0].set_xlabel("dimuon invariant mass [GeV]")
            axes[1, 0].set_ylabel("density")
            axes[1, 0].set_title(f"{label}: mass closure hides the per-muon error")
            axes[1, 0].legend(frameon=False, fontsize=8)
            axes[1, 0].grid(alpha=0.25)

            # 4. fixed-truth examples
            example_index = rng.choice(len(truth), size=min(args.examples, len(truth)), replace=False)
            colors = plt.cm.viridis(np.linspace(0, 0.85, len(example_index)))
            for colour, index in zip(colors, example_index):
                x = pt_model[:, index, 0]
                y = pt_model[:, index, 1]
                axes[1, 1].scatter(x, y, s=12, color=colour, alpha=0.75)
                axes[1, 1].scatter([pt_truth[index, 0]], [pt_truth[index, 1]], marker="*", s=140,
                                   color=colour, edgecolor="black", linewidth=0.5, zorder=5)
                axes[1, 1].scatter([pt_reference[index, 0]], [pt_reference[index, 1]], marker="s", s=45,
                                   facecolor="none", edgecolor=colour, linewidth=1.4, zorder=5)
            axes[1, 1].set_xlabel(r"$p_T$ of $\mu^-$ [GeV]")
            axes[1, 1].set_ylabel(r"$p_T$ of $\mu^+$ [GeV]")
            axes[1, 1].set_title(f"{label}: draws per truth event (star = truth, square = Delphes)")
            axes[1, 1].grid(alpha=0.25)
            fig.tight_layout()
            path = args.output_dir / f"fig8_decode_{sample}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"{path.name}: model std {np.std(model_log):.5f} vs reference {np.std(reference_log):.5f} | "
                  f"pair-pT mean {np.mean(log_pair):+.4f} vs {np.mean(log_pair_reference):+.4f} | "
                  f"mass std {np.std(mass_model):.3f} vs {np.std(mass_reference):.3f} GeV "
                  f"(truth {np.std(mass_truth):.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
