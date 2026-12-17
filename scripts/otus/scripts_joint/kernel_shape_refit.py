#!/usr/bin/env python
"""Step 1: re-fit the kernel's |eta| dependence to the detector's own resolution law.

The problem this fixes. Section 1.39 measured that the kernel's amplitude is flat
in |eta| where the detector's is steep: the card's per-muon sigma rises
0.0100 -> 0.0150 -> 0.0252 across |eta| 0.0-0.5 / 0.5-1.5 / 1.5-2.4 (2.5x) while
the kernel rises 1.57x. That is a SHAPE error, not an amplitude error, so no
single rescale can fix it.

The fit target, and why it keeps Upsilon clean. The target is the Delphes card's
own declared resolution law `sigma(pT, |eta|) = sqrt(a^2 + (b pT)^2)` with its
published per-|eta| (a, b). The card is a pure DETECTOR model: it carries no
resonance, no mass scale and no physics-process information. Fitting to it
therefore injects zero Upsilon information (and zero J/psi or Z information) into
the kernel. Upsilon is subsequently a genuine out-of-sample check - and so is
J/psi, since the card knows nothing about J/psi either.

Two candidates, both keeping the existing mechanism (mass-blind, per-muon,
evaluated inside the flow step):

* **A, one free scale**: keep the current kernel SHAPE, fit a single alpha so the
  eta-averaged amplitude matches the card. This is the cheapest possible fix and
  tests whether the shape can be absorbed by a constant at all.
* **B, refit offset and slope per |eta|**: 12 numbers fitted by least squares
  against the card's law over the kernel's own eta bins.

Scoring is per |eta| against the Delphes measured response, which is an
independent sample the fit never saw.

Run::

    python scripts_joint/kernel_shape_refit.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from paired_pilot_audit import EFFICIENCY_BINS, card_r, kinematics  # noqa: E402

PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}

# The shipped kernel (Run_H_kneeStd), 6 |eta| bins over [0, 0.4, ..., 2.4].
KERNEL_ETA_EDGES = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]
KERNEL_OFFSET = [0.006066829018887047, 0.006891170223581994, 0.008182080041471954,
                 0.008985174864845699, 0.009349144435521302, 0.00897668333455716]
KERNEL_SLOPE = [0.0010349565924699779, 0.0011755831638778189, 0.001395802923187028,
                0.0015328050175664157, 0.0015948955603287838, 0.001531356424697732]
KERNEL_KNEE = 20.0
CORE_FLOOR = 0.001
TAIL_RATIO = 0.25
# pT range over which the card is fitted, i.e. where the kernel must be right.
FIT_PT_RANGE = (2.0, 40.0)


def kernel_sigma(pt, abs_eta, offset, slope, knee=KERNEL_KNEE):
    offset = np.asarray(offset, dtype=np.float64)
    slope = np.asarray(slope, dtype=np.float64)
    edges = np.asarray(KERNEL_ETA_EDGES, dtype=np.float64)
    index = np.clip(np.searchsorted(edges, abs_eta, side="right") - 1, 0, len(offset) - 1)
    value = offset[index] + slope[index] * np.clip(pt - knee, 0.0, None)
    return np.maximum(value, CORE_FLOOR)


def card_sigma(pt, abs_eta):
    return card_r(np.asarray(pt, dtype=np.float64), np.asarray(abs_eta, dtype=np.float64))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "kernel_shape_refit")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fit_target": "the Delphes card's declared sigma(pT,|eta|) = sqrt(a^2 + (b pT)^2); "
                      "a pure detector model, no resonance and no mass scale, so zero "
                      "Upsilon (and zero J/psi, zero Z) information enters the fit",
        "shipped_kernel": {"eta_edges": KERNEL_ETA_EDGES, "offset": KERNEL_OFFSET,
                           "slope": KERNEL_SLOPE, "knee": KERNEL_KNEE,
                           "core_floor": CORE_FLOOR, "tail_ratio": TAIL_RATIO},
        "fit_pt_range_gev": list(FIT_PT_RANGE),
        "candidates": {},
    }

    # ---- the fitting grid: the kernel's own eta bins, pT over the fit range
    eta_centres = [0.5 * (lo + hi) for lo, hi in zip(KERNEL_ETA_EDGES[:-1], KERNEL_ETA_EDGES[1:])]
    pt_grid = np.exp(np.linspace(np.log(FIT_PT_RANGE[0]), np.log(FIT_PT_RANGE[1]), 400))
    targets = np.array([card_sigma(pt_grid, np.full_like(pt_grid, eta)) for eta in eta_centres])
    print("card target per |eta| bin (mean over 2-40 GeV):")
    for eta, row in zip(eta_centres, targets):
        print(f"   |eta|~{eta:.1f}: {row.mean():.5f}")

    # ---- candidate A: one scale in front of the shipped shape
    shipped = np.array([kernel_sigma(pt_grid, np.full_like(pt_grid, eta),
                                     KERNEL_OFFSET, KERNEL_SLOPE) for eta in eta_centres])
    alpha = float(np.sum(shipped * targets) / np.sum(shipped * shipped))
    residual_a = shipped * alpha - targets
    report["candidates"]["A_one_scale"] = {
        "alpha": alpha,
        "offset": [round(alpha * v, 10) for v in KERNEL_OFFSET],
        "slope": [round(alpha * v, 10) for v in KERNEL_SLOPE],
        "rms_residual": float(np.sqrt(np.mean(residual_a ** 2))),
        "relative_rms_residual": float(np.sqrt(np.mean(residual_a ** 2)) / targets.mean()),
    }
    print(f"\nA (one scale): alpha = {alpha:.5f}, "
          f"relative rms residual {report['candidates']['A_one_scale']['relative_rms_residual']:.4f}")

    # ---- candidate B: offset and slope refitted per |eta| bin, least squares
    new_offset, new_slope = [], []
    for eta, row in zip(eta_centres, targets):
        basis = np.stack([np.ones_like(pt_grid), np.clip(pt_grid - KERNEL_KNEE, 0.0, None)], axis=1)
        coefficients, *_ = np.linalg.lstsq(basis, row, rcond=None)
        new_offset.append(float(coefficients[0]))
        new_slope.append(float(coefficients[1]))
    refitted = np.array([kernel_sigma(pt_grid, np.full_like(pt_grid, eta), new_offset, new_slope)
                         for eta in eta_centres])
    residual_b = refitted - targets
    report["candidates"]["B_refit_per_eta"] = {
        "offset": new_offset,
        "slope": new_slope,
        "rms_residual": float(np.sqrt(np.mean(residual_b ** 2))),
        "relative_rms_residual": float(np.sqrt(np.mean(residual_b ** 2)) / targets.mean()),
    }
    print(f"B (refit per |eta|): relative rms residual "
          f"{report['candidates']['B_refit_per_eta']['relative_rms_residual']:.4f}")
    print("   offset", [round(v, 6) for v in new_offset])
    print("   slope ", [round(v, 6) for v in new_slope])

    # ---- score on the Delphes samples: per |eta| against the measured response.
    # The fit never saw these; it saw only the card's analytic law.
    report["samples"] = {}
    with h5py.File(PAIRS, "r") as handle:
        for sample in SAMPLES:
            if sample not in handle:
                continue
            keep = np.flatnonzero(handle[sample]["match_status"][:] == 0)
            truth = handle[sample]["truth"][:][keep].astype(np.float64)
            reco = handle[sample]["reco"][:][keep].astype(np.float64)
            pt, eta = kinematics(truth)
            abs_eta = np.abs(eta)
            measured = np.log(np.hypot(reco[..., 0], reco[..., 1])
                              / np.hypot(truth[..., 0], truth[..., 1]))
            block = {"n_pairs": int(len(truth)), "by_eta": {}}
            for lo, hi, _a, _b in EFFICIENCY_BINS:
                mask = (abs_eta >= lo) & (abs_eta < hi)
                if mask.sum() < 200:
                    continue
                row = {
                    "n_muons": int(mask.sum()),
                    "pt_median_gev": float(np.median(pt[mask])),
                    "delphes_measured": float(np.std(measured[mask])),
                    "card": float(np.sqrt(np.mean(card_sigma(pt[mask], abs_eta[mask]) ** 2))),
                    "shipped": float(np.sqrt(np.mean(kernel_sigma(
                        pt[mask], abs_eta[mask], KERNEL_OFFSET, KERNEL_SLOPE) ** 2))),
                    "A_one_scale": float(np.sqrt(np.mean(kernel_sigma(
                        pt[mask], abs_eta[mask],
                        [alpha * v for v in KERNEL_OFFSET],
                        [alpha * v for v in KERNEL_SLOPE]) ** 2))),
                    "B_refit_per_eta": float(np.sqrt(np.mean(kernel_sigma(
                        pt[mask], abs_eta[mask], new_offset, new_slope) ** 2))),
                }
                for key in ("card", "shipped", "A_one_scale", "B_refit_per_eta"):
                    row[f"{key}_over_measured"] = row[key] / row["delphes_measured"]
                block["by_eta"][f"{lo:.1f}-{hi:.1f}"] = row
            report["samples"][sample] = block
            print(f"\n== {sample}: {len(truth)} pairs")
            print("   |eta|      measured   card    shipped   A(scale)  B(refit)   "
                  " shipped/m  A/m    B/m")
            for name, row in block["by_eta"].items():
                print(f"   {name}   {row['delphes_measured']:.5f}  {row['card']:.5f}  "
                      f"{row['shipped']:.5f}  {row['A_one_scale']:.5f}  {row['B_refit_per_eta']:.5f}   "
                      f"{row['shipped_over_measured']:.3f}  {row['A_one_scale_over_measured']:.3f}  "
                      f"{row['B_refit_per_eta_over_measured']:.3f}")

    (output_dir / "kernel_shape_refit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(output_dir / "REPORT.md", report)
    print(f"\nwrote {output_dir}")
    return 0


def write_report(path: Path, report: dict) -> None:
    a = report["candidates"]["A_one_scale"]
    b = report["candidates"]["B_refit_per_eta"]
    lines = [
        "# Step 1: re-fitting the kernel's |eta| dependence to the detector's own law",
        "",
        f"*{report['created_utc']} - read-only to checkpoints and data.*",
        "",
        f"**Fit target.** {report['fit_target']}.",
        "",
        f"Fit range {report['fit_pt_range_gev'][0]:.0f}-{report['fit_pt_range_gev'][1]:.0f} GeV.",
        "",
        "| candidate | free numbers | relative rms residual vs the card |",
        "|---|---|---|",
        f"| A, one scale | 1 | **{a['relative_rms_residual']:.4f}** |",
        f"| B, refit offset+slope per \\|eta\\| | 12 | **{b['relative_rms_residual']:.4f}** |",
        "",
        f"A's single scale is alpha = **{a['alpha']:.5f}**.",
        "",
    ]
    for sample, block in report["samples"].items():
        lines += [f"## {sample} - scored on the Delphes measured response", "",
                  "| \\|eta\\| | n | median pT | measured | card | shipped | A | B | shipped/measured | A/measured | B/measured |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, row in block["by_eta"].items():
            lines.append(
                f"| {name} | {row['n_muons']} | {row['pt_median_gev']:.2f} | "
                f"{row['delphes_measured']:.5f} | {row['card']:.5f} | {row['shipped']:.5f} | "
                f"{row['A_one_scale']:.5f} | {row['B_refit_per_eta']:.5f} | "
                f"{row['shipped_over_measured']:.3f} | {row['A_one_scale_over_measured']:.3f} | "
                f"**{row['B_refit_per_eta_over_measured']:.3f}** |"
            )
    lines += ["", "## Read", "",
              "* The card column is the fit target; `measured` is the independent Delphes sample "
              "the fit never saw.",
              "* A single scale can only help if the kernel shape already matches the detector's. "
              "Compare the spread of `shipped/measured` across |eta| with that of `A/measured`: "
              "if the spread survives, the shape is wrong and one number cannot fix it.",
              "* `B/measured` is what a per-|eta| refit achieves on unseen data.",
              ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
