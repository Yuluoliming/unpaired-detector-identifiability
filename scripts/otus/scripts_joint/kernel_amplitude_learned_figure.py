#!/usr/bin/env python
"""What the trainable amplitude learned, and what it should have been.

The readout for `Run_H_kneeAmpTrain` (memory section 1.48). Three panels, all
read-only, all from the same decode:

1. **the learned factor against the requirement.** `1 + eps*tanh(head)` per event
   as a distribution, next to the three independently measured scales the kernel
   would need: 1.065 (J/psi within-z), 1.091 (Z within-z), 1.103 (Upsilon 1S peak
   against CMS). If the marginal objective identified the amplitude, the trained
   factor would sit on those. It does not.
2. **what the injected scatter actually became.** Total core scatter over both
   flow steps, for the shipped kernel, the hand-calibrated +10 % kernel, and the
   trained one - the comparison that shows the direction of travel.
3. **is the response still mass-blind?** The factor against |eta|, which is where
   the kernel's own |eta| dependence enters. A flat profile means the correction
   is a pure amplitude; structure means the trunk is using eta to reshape the
   response, and the mass-blind claim has to be withdrawn.

Run::

    python scripts_joint/kernel_amplitude_learned_figure.py --device cuda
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

ARMS = {
    "MEANOFF (kernel 1.00)": "Run_H_kneeStdMEANOFF/best_model.pt",
    "kneeAmp (kernel 1.10)": "Run_H_kneeAmp/best_model.pt",
    "kneeAmpTrain (learned)": "Run_H_kneeAmpTrain/best_model.pt",
}
PRIORS = {
    "jpsi": Path(r"D:\otus_program_data\otus\data") / "jpsi_unified_bare_tms10.hdf5",
    "upsilon1s": Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5",
}
REQUIRED_SCALES = {"jpsi within-z": 1.065, "Z within-z": 1.091,
                   "Upsilon 1S peak": 1.103}
COLORS = {"MEANOFF (kernel 1.00)": "tab:green", "kneeAmp (kernel 1.10)": "tab:blue",
          "kneeAmpTrain (learned)": "tab:purple"}


def capture(model, flat: torch.Tensor, device) -> dict:
    """Record the sigma each flow step actually injects, plus the factor."""
    captured: dict[int, dict[str, list]] = {}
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
                        factor = 1.0 + float(module.amplitude_epsilon) * torch.tanh(raw)
                    else:
                        factor = torch.ones_like(floor)
                    slot = captured.setdefault(idx, {"sigma": [], "factor": [], "eta": [],
                                                     "logpt": []})
                    slot["sigma"].append((floor * factor).detach().cpu())
                    slot["factor"].append(factor.detach().cpu())
                    slot["eta"].append(coordinates[:, 1].abs().detach().cpu())
                    slot["logpt"].append(coordinates[:, 0].detach().cpu())
            return hook
        handles.append(step.register_forward_hook(make(index, step)))
    with torch.no_grad():
        model.decode(flat)
    for handle in handles:
        handle.remove()
    for slot in captured.values():
        for key in slot:
            slot[key] = torch.cat(slot[key], dim=0).float().numpy()
    return captured


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=100000)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "kernel_amplitude_learned")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Upsilon 1S component as the reference sample: it is the scale the hand
    # calibration is anchored to, and it never entered training.
    with h5py.File(PRIORS["upsilon1s"], "r") as handle:
        data = handle["FDL/zData"][: args.events].astype(np.float64).reshape(-1, 2, 4)
        component = handle["FDL/component_id"][: args.events]
    sample = data[component == 0]
    flat = torch.as_tensor(np.ascontiguousarray(sample.reshape(len(sample), 8)),
                           dtype=torch.float32, device=device)
    print(f"reference sample: Upsilon 1S, {len(sample)} pairs")

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "sample": "upsilon1s", "n_pairs": int(len(sample)),
                    "required_scales": REQUIRED_SCALES, "arms": {}}
    for name, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            print(f"missing {name}")
            continue
        model, checkpoint, _config = load_frozen_model(path, device)
        model.set_noise_multipliers(1.0, 0.25)
        captured = capture(model, flat, device)
        per_step = []
        total_variance = 0.0
        for index, slot in sorted(captured.items()):
            rms = float(np.sqrt(np.mean(slot["sigma"][:, 0] ** 2)))
            per_step.append(rms)
            total_variance += rms ** 2
        total = float(np.sqrt(total_variance))
        factors = np.concatenate([slot["factor"][:, 0] for slot in captured.values()])
        # Per step, because the two flow steps compound: their VARIANCES add, so
        # a combined median is not "the" amplitude and quoting it alone misleads.
        per_step_factor = {
            str(index): {
                "median": float(np.median(slot["factor"][:, 0])),
                "p16": float(np.percentile(slot["factor"][:, 0], 16)),
                "p84": float(np.percentile(slot["factor"][:, 0], 84)),
            }
            for index, slot in sorted(captured.items())
        }
        entry = {
            "checkpoint_epoch": checkpoint.get("global_epoch"),
            "per_step_rms": per_step,
            "total_injected": total,
            "factor_per_step": per_step_factor,
            "factor_mean": float(factors.mean()),
            "factor_median": float(np.median(factors)),
            "factor_p16": float(np.percentile(factors, 16)),
            "factor_p84": float(np.percentile(factors, 84)),
            "factor_vs_eta": {},
        }
        ev = np.concatenate([slot["eta"] for slot in captured.values()])
        fv = factors
        for low, high in ((0.0, 0.4), (0.4, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4)):
            mask = (ev >= low) & (ev < high)
            if mask.sum() > 100:
                entry["factor_vs_eta"][f"{low:.1f}-{high:.1f}"] = {
                    "median": float(np.median(fv[mask])),
                    "mean": float(fv[mask].mean()),
                    "n": int(mask.sum()),
                }
        # The histogram, because the medians hide that the distribution is bimodal
        # and that ~58 % of events sit on the lower clamp.
        counts, edges = np.histogram(factors, bins=np.linspace(0.45, 1.35, 60))
        entry["factor_histogram"] = {"counts": counts.tolist(), "edges": edges.tolist(),
                                     "on_lower_clamp_fraction": float(
                                         np.mean(factors < 0.55))}
        report["arms"][name] = entry
        steps = " | ".join(f"step{s} {v['median']:.3f}" for s, v in per_step_factor.items())
        print(f"  {name:24s} total injected {total:.5f} | factor ({steps})")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # the implied scale each arm represents, relative to the shipped kernel
    shipped = report["arms"].get("MEANOFF (kernel 1.00)", {}).get("total_injected")
    if shipped:
        for entry in report["arms"].values():
            entry["implied_scale_vs_shipped"] = entry["total_injected"] / shipped

    (output_dir / "learned_amplitude.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    make_figure(report, output_dir)
    print(f"\nwrote {output_dir}")
    return 0


def make_figure(report: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(21.0, 5.0))
    grid = figure.add_gridspec(1, 4, width_ratios=[0.85, 0.9, 1.0, 1.1], wspace=0.32)

    # ---- panel 1: the factor distribution against the requirement
    axis = figure.add_subplot(grid[0, 0])
    for name, entry in report["arms"].items():
        per_step = entry.get("factor_per_step") or {}
        if not per_step:
            continue
        colour = COLORS.get(name, "grey")
        for index, values in per_step.items():
            axis.axvline(values["median"], color=colour, lw=2.0,
                         label=f"{name.split(' (')[0]} step{index} "
                               f"{values['median']:.3f}")
            axis.axvspan(values["p16"], values["p84"], color=colour, alpha=0.13)
    for label, value in report["required_scales"].items():
        axis.axvline(value, color="black", ls=":", lw=1.3)
        axis.text(value, 0.97, f" {label}\n {value:.3f}", rotation=90, va="top",
                  ha="left", fontsize=7, transform=axis.get_xaxis_transform())
    axis.set_xlim(0.35, 1.25)
    axis.set_yticks([])
    axis.set_xlabel(r"effective factor  $1 + \epsilon\tanh(\mathrm{head})$ per flow step")
    axis.set_title("(1) what was learned vs what is required\n"
                   "(bands = p16-p84; the two steps compound)", fontsize=10)
    axis.legend(frameon=False, fontsize=6.5, loc="upper left")
    axis.grid(alpha=0.25, axis="x")

    # ---- panel 2: the injected scatter, i.e. the direction of travel
    axis = figure.add_subplot(grid[0, 1])
    names = list(report["arms"])
    totals = [report["arms"][n]["total_injected"] for n in names]
    positions = np.arange(len(names))
    axis.bar(positions, totals, color=[COLORS.get(n, "grey") for n in names], alpha=0.9)
    for position, name, total in zip(positions, names, totals):
        scale = report["arms"][name].get("implied_scale_vs_shipped")
        text = f"{total:.5f}" + (f"\n= {scale:.3f}x shipped" if scale else "\n(reference)")
        axis.text(position, total * 1.01, text, ha="center", va="bottom", fontsize=8)
    axis.set_xticks(positions)
    axis.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7.5)
    axis.set_ylabel("total injected core scatter\n(both flow steps, quadrature)")
    axis.set_ylim(0, max(totals) * 1.22)
    axis.set_title("(2) the trained arm went the WRONG WAY\n"
                   "(the within-z targets need 1.065 and 1.091)", fontsize=10)
    axis.grid(alpha=0.25, axis="y")

    # ---- panel 3: is it still mass-blind? the factor against |eta|
    axis = figure.add_subplot(grid[0, 2])
    for name, entry in report["arms"].items():
        profile = entry.get("factor_vs_eta") or {}
        if not profile:
            continue
        colour = COLORS.get(name, "grey")
        centres = [float(k.split("-")[0]) + 0.2 for k in profile]
        medians = [v["median"] for v in profile.values()]
        means = [v["mean"] for v in profile.values()]
        axis.plot(centres, medians, marker="o", lw=1.8, color=colour, label=f"{name} (median)")
        axis.plot(centres, means, marker="^", lw=1.4, ls="--", alpha=0.75, color=colour,
                  label=f"{name} (mean)")
    axis.axhline(1.0, color="black", ls="--", lw=1.2, label="no correction")
    axis.set_xlabel(r"$|\eta|$")
    axis.set_ylabel("effective factor per flow step")
    axis.set_ylim(0.4, 1.15)
    axis.set_title("(3) is the response still mass-blind?\n"
                   "median looks flat; the MEAN is not - that is the |eta| trend",
                   fontsize=10)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=6.5, loc="lower left")

    # ---- panel 4: the histogram the medians hide
    axis = figure.add_subplot(grid[0, 3])
    for name, entry in report["arms"].items():
        histogram = entry.get("factor_histogram")
        if not histogram:
            continue
        edges = np.asarray(histogram["edges"])
        counts = np.asarray(histogram["counts"], dtype=float)
        centres = 0.5 * (edges[:-1] + edges[1:])
        axis.step(centres, counts / counts.sum(), where="mid", lw=1.8,
                  color=COLORS.get(name, "grey"), label=name)
    axis.axvline(0.5, color="black", ls=":", lw=1.4, label=r"clamp $1-\epsilon$")
    axis.set_xlabel(r"effective factor")
    axis.set_ylabel("fraction of events")
    axis.set_yscale("log")
    axis.set_title("(4) the factor is BIMODAL\n"
                   "(~58 % of events sit on the lower clamp)", fontsize=10)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=7)

    figure.savefig(output_dir / "fig_learned_amplitude.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    print("figure: fig_learned_amplitude.png")


if __name__ == "__main__":
    raise SystemExit(main())
