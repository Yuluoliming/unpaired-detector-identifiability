#!/usr/bin/env python
"""Which channel makes the decoded Upsilon(1S) tail: the mean map or the kernel?

The 1S-only readout (`upsilon_1s_only_test.py`, 2026-10-06) found that 30-47% of
decoded 1S events sit more than 150 MeV from the peak, against 5.6% in the truth
1S component and 21.7% in the CMS window. Its *core* width is fine (84-110 MeV).

This script attributes that tail. For one checkpoint it decodes the same fixed 1S
sample at four noise-multiplier settings and reports the same statistics:

    zero        (0, 0)          deterministic mean map alone
    core_only   (core, 0)       Gaussian core channel alone
    tail_only   (0, tail)       Student-t tail channel alone
    native      (core, tail)    the checkpoint's operating point

If `zero` already shows the tail, the mean map produces it and no kernel-shape
change can remove it; if only the channel settings show it, the kernel's shape is
the binding object. Read-only: the checkpoint is loaded read-only, the prior is
read, outputs go to a new --output-dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
                   Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from decode_prior import load_frozen_model  # noqa: E402
from fixed_z_noise_budget import decode_mass_matrix, load_fixed_z, mass8  # noqa: E402

TAIL_HALF_WIDTH_GEV = 0.15
WINDOW_GEV = (9.20, 9.70)


def robust(values: np.ndarray) -> float:
    return float((np.quantile(values, 0.84) - np.quantile(values, 0.16)) / 2.0)


def gauss_plus_line(x, area, mean, sigma, c0, c1):
    return (area * np.exp(-0.5 * ((x - mean) / sigma) ** 2)
            / (np.sqrt(2.0 * np.pi) * sigma) + c0 + c1 * (x - 9.445066420298902))


def peak_statistics(masses: np.ndarray, label: str) -> dict:
    from scipy.optimize import curve_fit

    median = float(np.median(masses))
    edges = np.arange(WINDOW_GEV[0], WINDOW_GEV[1] + 0.005, 0.005)
    counts, _ = np.histogram(masses, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    density = counts / 0.005
    uncertainty = np.sqrt(np.maximum(counts, 1.0)) / 0.005
    core_sigma = None
    fit_mean = None
    try:
        popt, _ = curve_fit(
            gauss_plus_line, centers, density,
            p0=[max(density.max() - np.percentile(density, 20), 1.0) * 0.085 * np.sqrt(2 * np.pi),
                median, 0.085, float(np.percentile(density, 20)), 0.0],
            sigma=uncertainty,
            bounds=([0.0, WINDOW_GEV[0], 0.01, 0.0, -1e6], [np.inf, WINDOW_GEV[1], 0.5, np.inf, 1e6]),
            maxfev=40000,
        )
        core_sigma = float(popt[2] * 1000.0)
        fit_mean = float(popt[1])
    except Exception:  # noqa: BLE001 - reported as None
        pass
    return {
        "setting": label,
        "n": int(masses.size),
        "median_gev": median,
        "mean_gev": float(np.mean(masses)),
        "std_mev": float(np.std(masses) * 1000.0),
        "robust_mev": robust(masses) * 1000.0,
        "core_sigma_mev": core_sigma,
        "fit_mean_gev": fit_mean,
        "tail_fraction_150mev": float(np.mean(np.abs(masses - median) > TAIL_HALF_WIDTH_GEV)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_D3b" / "best_model.pt")
    parser.add_argument("--prior", type=Path,
                        default=Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "upsilon_1s_tail_channel")
    parser.add_argument("--events", type=int, default=80000)
    parser.add_argument("--core", type=float, default=1.0, help="native decoder core multiplier")
    parser.add_argument("--tail", type=float, default=0.5, help="native decoder tail multiplier")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--seed", type=int, default=20261006)
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    z, info = load_fixed_z(args.prior.expanduser().resolve(), events=args.events,
                           seed=args.seed, component_id=0)
    truth = mass8(z)
    model, checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    model.eval()

    settings = [
        ("zero", 0.0, 0.0),
        ("core_only", args.core, 0.0),
        ("tail_only", 0.0, args.tail),
        ("native", args.core, args.tail),
    ]
    rows = [peak_statistics(truth, "truth (1S prior)")]
    distributions = {"truth (1S prior)": truth}
    for name, core, tail in settings:
        matrix, _ = decode_mass_matrix(model, z, batch_size=8192, device=device,
                                       core=core, tail=tail, draws=1, seed=args.seed + 7)
        masses = matrix[:, 0]
        rows.append(peak_statistics(masses, name))
        distributions[name] = masses
        row = rows[-1]
        core_txt = f"{row['core_sigma_mev']:.0f}" if row["core_sigma_mev"] else "n/a"
        print(f"{name:10s} core {core:.1f}/tail {tail:.1f}: median {row['median_gev']:.4f} "
              f"std {row['std_mev']:6.1f}  core sigma {core_txt:>4s}  "
              f"tail>150MeV {row['tail_fraction_150mev']:.4f}")

    payload = {
        "schema_version": 1,
        "diagnostic": "Upsilon(1S) tail channel attribution (mean map vs kernel)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_global_epoch": checkpoint.get("global_epoch"),
        "prior": str(args.prior),
        "component": 0,
        "device": str(device),
        "events": int(len(z)),
        "native_multipliers": {"core": args.core, "tail": args.tail},
        "rows": rows,
        "caveats": [
            "One draw per event; the noise contribution is the kernel's, not a sampled ensemble.",
            "Multipliers are supplied on the command line: use the checkpoint's own recorded "
            "values (see the decode provenance of the matching transfer directory).",
            "1S component only; no composition input.",
        ],
    }
    (output_dir / "upsilon_1s_tail_channel.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    fig.suptitle(f"Upsilon(1S) tail attribution - {Path(str(args.checkpoint)).parent.name}"
                 f" / {Path(str(args.checkpoint)).name}", fontsize=12, fontweight="bold")
    labels = [row["setting"] for row in rows]
    tails = [row["tail_fraction_150mev"] for row in rows]
    cores = [row["core_sigma_mev"] if row["core_sigma_mev"] else np.nan for row in rows]
    ax = axes[0]
    colors = ["k"] + ["tab:blue", "tab:green", "tab:orange", "tab:red"]
    ax.bar(labels, tails, color=colors, alpha=0.85)
    ax.axhline(0.0564, color="k", ls=":", lw=1.2)
    ax.text(len(labels) - 0.6, 0.062, "truth 1S 0.056", ha="right", fontsize=8)
    ax.set_ylabel("fraction |m - median| > 150 MeV")
    ax.set_title("(1) where the tail comes from")
    ax.tick_params(axis="x", labelsize=8, rotation=15)
    for index, value in enumerate(tails):
        ax.text(index, value + 0.008, f"{value:.3f}", ha="center", fontsize=8)
    ax = axes[1]
    ax.bar(labels, cores, color=colors, alpha=0.85)
    ax.set_ylabel("Gaussian core sigma in the 1S window [MeV]")
    ax.set_title("(2) core width per setting")
    ax.tick_params(axis="x", labelsize=8, rotation=15)
    for index, value in enumerate(cores):
        if np.isfinite(value):
            ax.text(index, value + 1.5, f"{value:.0f}", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output_dir / "upsilon_1s_tail_channel.png")
    plt.close(fig)

    print(f"\n[ok] {output_dir / 'upsilon_1s_tail_channel.json'}")
    print(f"[ok] {output_dir / 'upsilon_1s_tail_channel.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
