#!/usr/bin/env python
"""Where do the thrown-away Upsilon(1S) events live in pair-pT?

Context (2026-10-06). With the noise channel switched off entirely, 24.3% of
decoded 1S events still land more than 150 MeV from the peak (the truth 1S
component has 5.6%), and the deterministic core is narrow (sigma ~35 MeV): the
mean map is narrow-cored and tail-heavy in the untrained kinematic region. I6
already showed the *local residual std* rising from 27.5 MeV at low pair-pT to
372.7 MeV in the top sextile.

This script asks the decision question for the fix: if the thrown-away events
concentrate at high truth pair-pT, the repair is a pT-binned cap on the map's
local spread (a P3 term with an external reference); if they are spread evenly,
the problem is regularity/capacity rather than a pT-specific extrapolation.

Per checkpoint it decodes a fixed 1S sample (component 0) at zero and at native
noise multipliers, bins by truth pair-pT quantiles, and reports per bin:

  * residual mean / std / robust width (decoded - truth),
  * tail fraction |Delta m| > 150 MeV (event-level, threshold-free in the sense
    that it does not use a sample median),
  * decoded width, truth width, and the local map spread.

Read-only: checkpoints are read, nothing is written outside --output-dir.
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
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
                   Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from decode_prior import load_frozen_model  # noqa: E402
from fixed_z_noise_budget import decode_mass_matrix, load_fixed_z, mass8  # noqa: E402

TAIL_THRESHOLDS_MEV = (150.0, 300.0)

DEFAULT_CHECKPOINTS = [
    ("Run_H_D3b/best_model.pt", 1.0, 0.5, "D3b best (ep180)"),
    ("Run_H_D3b/best_RunHD3b_stage1_deterministic_warmup.pt", 1.0, 0.5,
     "D3b stage-1 warmup"),
    ("Run_H_A2frozen/best_RunHA2frozen_stage3_stochastic_tail.pt", 1.0, 0.5,
     "A2frozen stage-3 best"),
]


def pair_pt(z: np.ndarray) -> np.ndarray:
    values = np.asarray(z, dtype=np.float64)
    return np.hypot(values[:, 0] + values[:, 4], values[:, 1] + values[:, 5])


def muon_pt(z: np.ndarray) -> np.ndarray:
    values = np.asarray(z, dtype=np.float64)
    pt_minus = np.hypot(values[:, 0], values[:, 1])
    pt_plus = np.hypot(values[:, 4], values[:, 5])
    return 0.5 * (pt_minus + pt_plus)


def robust(values: np.ndarray) -> float:
    return float((np.quantile(values, 0.84) - np.quantile(values, 0.16)) / 2.0)


def bin_statistics(truth_mass, decoded_mass, pt, edges, thresholds):
    residual = decoded_mass - truth_mass
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (pt >= low) & (pt < high)
        if mask.sum() < 100:
            continue
        local = residual[mask]
        absolute = np.abs(local)
        row = {
            "pair_pt_low_gev": float(low),
            "pair_pt_high_gev": float(high),
            "n": int(mask.sum()),
            "median_muon_pt_gev": float(np.median(pt[mask])),
            "residual_mean_mev": float(np.mean(local) * 1000.0),
            "residual_std_mev": float(np.std(local) * 1000.0),
            "residual_robust_mev": robust(local) * 1000.0,
            "decoded_std_mev": float(np.std(decoded_mass[mask]) * 1000.0),
            "truth_std_mev": float(np.std(truth_mass[mask]) * 1000.0),
            "tail_fraction": {f"{t:.0f}mev": float(np.mean(absolute > t / 1000.0))
                              for t in thresholds},
        }
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prior", type=Path,
                        default=Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "upsilon_1s_tail_pt")
    parser.add_argument("--events", type=int, default=80000)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--seed", type=int, default=20261006)
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    z, _info = load_fixed_z(args.prior.expanduser().resolve(), events=args.events,
                            seed=args.seed, component_id=0)
    truth_mass = mass8(z)
    pt = pair_pt(z)
    muon_pts = muon_pt(z)
    edges = np.quantile(pt, np.linspace(0.0, 1.0, args.bins + 1))
    edges[-1] += 1e-9

    payload = {
        "schema_version": 1,
        "diagnostic": "Upsilon(1S) tail vs truth pair-pT (mean map vs kernel)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prior": str(args.prior),
        "component": 0,
        "component_label": "upsilon1s",
        "device": str(device),
        "events": int(len(z)),
        "bins": int(args.bins),
        "bin_edges_gev": [float(value) for value in edges],
        "tail_thresholds_mev": list(TAIL_THRESHOLDS_MEV),
        "truth": {
            "median_mass_gev": float(np.median(truth_mass)),
            "std_mev": float(np.std(truth_mass) * 1000.0),
            "robust_mev": robust(truth_mass) * 1000.0,
            "tail_fraction": {f"{t:.0f}mev": float(np.mean(np.abs(truth_mass - np.median(truth_mass)) > t / 1000.0))
                              for t in TAIL_THRESHOLDS_MEV},
            "median_pair_pt_gev": float(np.median(pt)),
            "median_muon_pt_gev": float(np.median(muon_pts)),
        },
        "checkpoints": {},
    }

    figure_rows: dict[str, dict] = {}
    for relative, core, tail, short_label in DEFAULT_CHECKPOINTS:
        checkpoint_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not checkpoint_path.exists():
            print(f"[skip] {relative} not found")
            continue
        model, checkpoint, _config = load_frozen_model(checkpoint_path, device)
        model.eval()
        entry = {
            "checkpoint": str(checkpoint_path),
            "global_epoch": checkpoint.get("global_epoch"),
            "native_multipliers": {"core": core, "tail": tail},
            "decodes": {},
        }
        for name, core_mult, tail_mult in (("zero", 0.0, 0.0), ("native", core, tail)):
            matrix, _ = decode_mass_matrix(model, z, batch_size=8192, device=device,
                                           core=core_mult, tail=tail_mult, draws=1,
                                           seed=args.seed + 11)
            decoded = matrix[:, 0]
            rows = bin_statistics(truth_mass, decoded, pt, edges, TAIL_THRESHOLDS_MEV)
            entry["decodes"][name] = {
                "core_multiplier": core_mult,
                "tail_multiplier": tail_mult,
                "rows": rows,
                "overall_tail_fraction": {
                    f"{t:.0f}mev": float(np.mean(np.abs(decoded - truth_mass) > t / 1000.0))
                    for t in TAIL_THRESHOLDS_MEV},
                "overall_residual_std_mev": float(np.std(decoded - truth_mass) * 1000.0),
                "spearman_pair_pt_vs_abs_residual": float(
                    spearmanr(pt, np.abs(decoded - truth_mass)).statistic),
            }
            figure_rows.setdefault(name, {})[short_label] = rows
            print(f"{relative} [{name}] overall |dm|>150 MeV = "
                  f"{entry['decodes'][name]['overall_tail_fraction']['150mev']:.4f}")
            for row in rows:
                print(f"    pair-pT {row['pair_pt_low_gev']:6.2f}-{row['pair_pt_high_gev']:6.2f} "
                      f"n={row['n']:>5d} res std {row['residual_std_mev']:7.1f} "
                      f"mean {row['residual_mean_mev']:7.1f} "
                      f"tail150 {row['tail_fraction']['150mev']:.3f} "
                      f"tail300 {row['tail_fraction']['300mev']:.3f}")
        payload["checkpoints"][relative] = entry

    # correlation between truth pair-pT and |Delta m| at zero noise (event level)
    for relative, entry in payload["checkpoints"].items():
        corr = entry["decodes"]["zero"]["spearman_pair_pt_vs_abs_residual"]
        print(f"[corr] {relative}: Spearman(pair-pT, |dm|) at zero noise = {corr:+.3f}")

    (output_dir / "upsilon_1s_tail_pt.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # ---------------- figures ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    fig.suptitle("Upsilon(1S): where the thrown-away events live in pair-pT "
                 "(truth pair-pT quantile bins)", fontsize=12.5, fontweight="bold")
    for column, (name, title) in enumerate((("zero", "mean map only (noise off)"),
                                            ("native", "native noise"))):
        ax = axes[0, column]
        for relative, rows in figure_rows.get(name, {}).items():
            xs = [0.5 * (r["pair_pt_low_gev"] + r["pair_pt_high_gev"]) for r in rows]
            stds = [r["residual_std_mev"] for r in rows]
            ax.plot(xs, stds, "o-", label=relative, lw=2, ms=5)
        ax.set_xscale("log")
        ax.set_xlabel("truth pair-pT [GeV]")
        ax.set_ylabel("residual std (decoded - truth) [MeV]")
        ax.set_title(f"({'ab'[column]}) local spread, {title}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, ls=":")

        ax = axes[1, column]
        for relative, rows in figure_rows.get(name, {}).items():
            xs = [0.5 * (r["pair_pt_low_gev"] + r["pair_pt_high_gev"]) for r in rows]
            tails = [r["tail_fraction"]["150mev"] for r in rows]
            ax.plot(xs, tails, "s-", label=relative, lw=2, ms=5)
        overall_truth = payload["truth"]["tail_fraction"]["150mev"]
        ax.axhline(overall_truth, color="k", ls=":", lw=1.2)
        ax.text(0.98, overall_truth + 0.012, f"truth 1S {overall_truth:.3f}",
                ha="right", fontsize=8, transform=ax.get_yaxis_transform())
        ax.set_xscale("log")
        ax.set_xlabel("truth pair-pT [GeV]")
        ax.set_ylabel("fraction |decoded - truth| > 150 MeV")
        ax.set_title(f"({'cd'[column]}) thrown-away fraction, {title}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, ls=":")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_dir / "upsilon_1s_tail_pt.png")
    plt.close(fig)

    print(f"\n[ok] {output_dir / 'upsilon_1s_tail_pt.json'}")
    print(f"[ok] {output_dir / 'upsilon_1s_tail_pt.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
