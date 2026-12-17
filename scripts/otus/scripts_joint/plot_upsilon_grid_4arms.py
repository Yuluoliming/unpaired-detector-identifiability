#!/usr/bin/env python
"""Four-arm Upsilon decode versus CMS, one panel per checkpoint rule.

Read-only. Draws the decoded x-space dimuon mass spectra of the four arms of the
std-denominator grid (memory.md Session 80/81) against the CMS Upsilon data on the
same continuum-reweighted prior, with a ratio panel underneath. Two checkpoint rules
are shown side by side because the arms' ``best_model.pt`` were selected at different
stages and are therefore not comparable across arms:

    left  = stage-1 best (deterministic warmup; the checkpoint the in-domain readout uses)
    right = last_model.pt (global epoch 180)

    python scripts_joint/plot_upsilon_grid_4arms.py

New files go to --output-dir only; no checkpoint, data file or existing artifact is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import h5py  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint")))
from plot_upsilon_arm_comparison import hist, load_cms, mass8  # noqa: E402

MASS_RANGE = (8.5, 11.2)
BINS = 135
ARMS = ["H_kneeStd", "H_kneeStdA", "H_kneeStdTail10", "H_kneeStdTail00"]
PRETTY = {
    "H_kneeStd": r"kneeStd (std E, tail 0.25)",
    "H_kneeStdA": r"kneeStdA (std A 28.06, tail 0.25)",
    "H_kneeStdTail10": r"kneeStdTail10 (std E, tail 0.10)",
    "H_kneeStdTail00": r"kneeStdTail00 (std E, tail 0.00)",
}
COLORS = {
    "H_kneeStd": "#1f77b4",
    "H_kneeStdA": "#d62728",
    "H_kneeStdTail10": "#2ca02c",
    "H_kneeStdTail00": "#ff7f0e",
}
STATES = {"1S": (9.30, 9.65), "2S": (9.85, 10.20), "3S": (10.20, 10.55)}


def load_hdf5_masses(path: Path, dataset: str, window=MASS_RANGE) -> np.ndarray:
    with h5py.File(path, "r") as source:
        values = np.asarray(source[dataset][:], dtype=np.float64)
    masses = mass8(values)
    return masses[(masses >= window[0]) & (masses <= window[1])]


def state_medians(masses: np.ndarray) -> dict[str, float]:
    out = {}
    for name, (low, high) in STATES.items():
        subset = masses[(masses >= low) & (masses <= high)]
        out[name] = float(np.median(subset)) if subset.size else float("nan")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cms", type=Path, default=REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/experiments/cms_upsilon/data/Ymumu.csv")
    parser.add_argument("--prior", type=Path, default=REPO_ROOT / "D:/otus_program_data/otus/data/upsilon_prior_continuumReweighted.hdf5")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/upsilon_grid_comparison",
    )
    parser.add_argument("--run-dir-template", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_{arm}/upsilon_grid")
    args = parser.parse_args()

    edges = np.linspace(MASS_RANGE[0], MASS_RANGE[1], BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cms = load_cms(args.cms)
    prior = load_hdf5_masses(args.prior, "FDL/zData")
    _, cms_density, cms_counts = hist(cms, edges)
    _, prior_density, _ = hist(prior, edges)
    cms_err = np.sqrt(cms_counts) / max((cms_counts.sum() * (edges[1] - edges[0])), 1e-12)

    rules = [("stage1best", "stage-1 best (deterministic warmup)"), ("last", "last_model.pt (ep 180)")]
    decoded: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, dict] = {"cms": {"n": int(cms.size), "medians": state_medians(cms)}, "prior": {"n": int(prior.size)}}
    for label, _ in rules:
        decoded[label] = {}
        for arm in ARMS:
            path = REPO_ROOT / args.run_dir_template.format(arm=arm) / f"{label}_xspace.hdf5"
            if not path.exists():
                raise FileNotFoundError(path)
            masses = load_hdf5_masses(path, "FDL/xData")
            decoded[label][arm] = masses
            summary.setdefault(arm, {})[label] = {
                "n": int(masses.size),
                "medians": state_medians(masses),
            }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), sharex="col", gridspec_kw={"height_ratios": [3, 1]})
    for column, (label, title) in enumerate(rules):
        top, bottom = axes[0][column], axes[1][column]
        top.step(centers, cms_density, where="mid", color="black", lw=1.6, label=f"CMS data (n={cms.size:,})")
        top.errorbar(centers, cms_density, yerr=cms_err, fmt="none", ecolor="black", elinewidth=0.6, alpha=0.35)
        top.step(centers, prior_density, where="mid", color="0.55", lw=1.2, ls="--", label="prior (no model)")
        for arm in ARMS:
            _, density, _ = hist(decoded[label][arm], edges)
            top.step(centers, density, where="mid", color=COLORS[arm], lw=1.3, label=PRETTY[arm])
            ratio = np.divide(density, cms_density, out=np.full_like(density, np.nan), where=cms_density > 0)
            bottom.step(centers, ratio, where="mid", color=COLORS[arm], lw=1.2)
        bottom.axhline(1.0, color="black", lw=0.8, ls=":")
        bottom.step(centers, np.ones_like(centers), where="mid", color="black", lw=0.0)
        bottom.set_ylim(0.0, 2.0)
        bottom.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
        bottom.set_ylabel("model / CMS")
        top.set_title(title)
        top.set_ylabel("normalized events / bin")
        top.set_xlim(*MASS_RANGE)
        top.legend(fontsize=8, loc="upper left", framealpha=0.9)
        for name, (low, high) in STATES.items():
            top.axvspan(low, high, color="0.92", zorder=0)
            bottom.axvspan(low, high, color="0.92", zorder=0)
    fig.suptitle(
        "Upsilon zero-shot decode vs CMS: the four std-denominator arms "
        "(continuum-reweighted prior, native noise)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    png = args.output_dir / "upsilon_grid_4arms_vs_cms.png"
    fig.savefig(png, dpi=150)
    json_path = args.output_dir / "upsilon_grid_4arms_vs_cms.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact table of 1S/2S/3S medians minus the CMS medians (MeV).
    cms_med = summary["cms"]["medians"]
    print("CMS medians [GeV]: " + " ".join(f"{k}={v:.4f}" for k, v in cms_med.items()))
    for label, _ in rules:
        for arm in ARMS:
            med = summary[arm][label]["medians"]
            bias = " ".join(f"{k}={1000 * (med[k] - cms_med[k]):+.1f}" for k in STATES)
            print(f"{arm:<18} {label:<11} n={summary[arm][label]['n']:>7,}  median-CMS [MeV]: {bias}")
    print(f"wrote {png}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
