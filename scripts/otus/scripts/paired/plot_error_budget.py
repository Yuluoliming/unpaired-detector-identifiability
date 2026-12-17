#!/usr/bin/env python
"""Error budget for the reply email: where does the failure live?

Two panels, English labels:

A) the bench decomposition per mass scale - deterministic (mean-map error in
   units of the reference resolution) against stochastic (within-event width in
   units of the resolution the card declares). Read from the stored bench
   artifact, aggregated over |eta| bins with muon counts as weights.
B) the per-event anti-correlation that hides the error in the mass spectrum:
   the model's conditional-mean shift of mu- against that of mu+ for each event,
   with the Pearson correlation annotated.
"""

from __future__ import annotations

import argparse
import json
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
    REPO_ROOT, Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon", Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402
from model_on_bench import decode_draws  # noqa: E402

SAMPLES = ("jpsi", "upsilon1s", "z")
LABELS = {"jpsi": r"$J/\psi$", "upsilon1s": r"$\Upsilon(1S)$", "z": r"$Z$"}


def budget_from_artifact(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    budget = {}
    for sample, block in payload["samples"].items():
        weight = deterministic = stochastic = 0.0
        for entry in block.get("by_eta", {}).values():
            model = entry.get("model")
            if not model:
                continue
            n = float(model.get("n_muons", 0))
            weight += n
            deterministic += n * model["mean_map_error_over_sigma_ref"]
            stochastic += n * (model["within_event_noise"] / model["declared_s"])
        if weight:
            budget[sample] = {"deterministic": deterministic / weight,
                              "stochastic": stochastic / weight,
                              "n_muons": int(weight)}
    return budget


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "model_on_bench.json")
    parser.add_argument("--package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
                        / "best_RunHkneeStd_stage1_deterministic_warmup.pt")
    parser.add_argument("--events", type=int, default=4000)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--output", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "figures" / "fig15_error_budget.png")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args()

    budget = budget_from_artifact(args.bench.expanduser().resolve())
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    multipliers = checkpoint.get("noise_multipliers") or {}
    core = float(multipliers.get("decoder_core", 1.0))
    tail = float(multipliers.get("decoder_tail", 1.0))
    rng = np.random.default_rng(args.seed)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    # ---- panel A: deterministic vs stochastic
    axis = axes[0]
    order = [sample for sample in SAMPLES if sample in budget]
    positions = np.arange(len(order))
    deterministic = [budget[sample]["deterministic"] for sample in order]
    stochastic = [budget[sample]["stochastic"] for sample in order]
    axis.bar(positions - 0.19, deterministic, 0.38, color="tab:red",
             label="deterministic: mean-map error / $\\sigma_{ref}$")
    axis.bar(positions + 0.19, stochastic, 0.38, color="tab:blue",
             label="stochastic: within-event width / declared")
    axis.axhline(1.0, color="black", ls="--", lw=1.2)
    for position, value in zip(positions - 0.19, deterministic):
        axis.text(position, value * 1.08, f"{value:.1f}", ha="center", fontsize=8)
    for position, value in zip(positions + 0.19, stochastic):
        axis.text(position, value * 1.08, f"{value:.2f}", ha="center", fontsize=8)
    axis.set_yscale("log")
    axis.set_xticks(positions)
    axis.set_xticklabels([LABELS[s] for s in order])
    axis.set_ylabel("error (dimensionless)")
    axis.set_title("A. Where the failure lives\n"
                   "(dashed line: the value if the model were right)", fontsize=10)
    axis.grid(alpha=0.25, axis="y", which="both")
    axis.legend(frameon=False, fontsize=8)

    # ---- panel B: per-event anti-correlation of the two muons' shifts
    with h5py.File(args.package.expanduser().resolve(), "r") as package:
        for index, sample in enumerate(order):
            status = package[sample]["match_status"][:]
            keep = status == 0
            truth = package[sample]["truth"][:].astype(np.float64)[keep]
            if len(truth) > args.events:
                pick = rng.choice(len(truth), size=args.events, replace=False)
                truth = truth[pick]
            draws = decode_draws(model, truth, draws=args.draws, device=device, batch_size=4096,
                                 seed=args.seed, core=core, tail=tail)
            pt_truth = np.hypot(truth[..., 0], truth[..., 1])
            pt_draws = np.hypot(draws[..., 0], draws[..., 1])
            shift = np.log(pt_draws / pt_truth[None, ...])          # (draws, events, 2)
            mean_shift = shift.mean(axis=0)                          # (events, 2)
            correlation = float(np.corrcoef(mean_shift[:, 0], mean_shift[:, 1])[0, 1])
            axis = axes[1]
            span = float(np.percentile(np.abs(mean_shift), 99.5))
            limits = [(-span, span), (-span, span)]
            if index == 0:
                histogram = axis.hist2d(mean_shift[:, 0], mean_shift[:, 1], bins=90, range=limits,
                                        cmap="viridis", norm=matplotlib.colors.LogNorm())
                fig.colorbar(histogram[3], ax=axis, label="events per cell")
            else:
                axis.hist2d(mean_shift[:, 0], mean_shift[:, 1], bins=90, range=limits,
                            cmap="viridis", norm=matplotlib.colors.LogNorm(), alpha=0.55)
            axis.plot(limits[0], limits[1], color="white", ls=":", lw=1.0)
            axis.text(0.03, 0.95 - 0.07 * index,
                      f"{LABELS[sample]}: corr = {correlation:+.3f}",
                      transform=axis.transAxes, fontsize=9, color="black",
                      bbox=dict(facecolor="white", alpha=0.75, edgecolor="none"))
    axes[1].set_xlabel(r"model shift of $\mu^-$:  $\log(p_T^{reco}/p_T^{truth})$")
    axes[1].set_ylabel(r"model shift of $\mu^+$:  $\log(p_T^{reco}/p_T^{truth})$")
    axes[1].set_title("B. The two muons move against each other\n"
                      "(white dotted line: equal shifts, i.e. no redistribution)", fontsize=10)

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    for sample in order:
        print(f"{sample:10s} deterministic {budget[sample]['deterministic']:6.2f} sigma_ref | "
              f"stochastic {budget[sample]['stochastic']:5.3f} x declared | "
              f"n_muons {budget[sample]['n_muons']:,}")
    print(f"figure: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
