#!/usr/bin/env python
"""Why is the width gap 18-20 % at J/psi but 6-9 % at Upsilon?

The claim under test. "The kernel is too narrow" was measured as 0.80-0.82x the
Delphes reference at the J/psi scale (per-muon scatter) but only 0.91-0.94x the
CMS fitted sigma at the Upsilon scale (1S peak fit). If the kernel is *one*
amplitude law, that difference has to come from the two samples' kinematics
composition (|eta| and pT), not from the scale itself.

The instrument. Three quantities on the same muons, so nothing is inferred:

* **measured** - the per-muon conditional scatter `std[log(pT_reco/pT_truth)]` of
  the Delphes pair sample, binned in (|eta|, pT);
* **declared** - the card's own `sqrt(a^2 + (b pT)^2)` with its published (a, b)
  per |eta| bin;
* **kernel** - the fitted linear knee law with the run's own offset/slope tables,
  which is exactly what the decoder injects.

Comparing (kernel / measured) per bin localises the gap: if it is flat the kernel
is uniformly low; if it is concentrated it is an |eta| or pT-composition effect.
The same kernel evaluated on the Upsilon prior's muons gives the prediction for
that scale from the SAME law.

Run::

    python scripts_joint/kernel_gap_decomposition.py --device cuda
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
from paired_pilot_audit import EFFICIENCY_BINS, card_r, kinematics  # noqa: E402

PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
UPSILON_PRIOR = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
JPSI_PRIOR = Path(r"D:\otus_program_data\otus\data") / "jpsi_unified_bare_tms10.hdf5"
KERNEL_CKPT = (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdLEARNED3" / "best_model.pt")
SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}
ETA_EDGES = [b[0] for b in EFFICIENCY_BINS] + [EFFICIENCY_BINS[-1][1]]
PT_EDGES = [2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0]


def log_ratio(pair, truth):
    return np.log(np.hypot(pair[..., 0], pair[..., 1]) / np.hypot(truth[..., 0], truth[..., 1]))


def kernel_sigma(pt: np.ndarray, abs_eta: np.ndarray, spec: dict) -> np.ndarray:
    """The decoder's per-muon log-pT noise amplitude, exactly as the code computes it."""
    offset = np.asarray(spec["offset"], dtype=np.float64)
    slope = np.asarray(spec["slope"], dtype=np.float64)
    edges = np.asarray(spec["edges"], dtype=np.float64)
    knee = float(spec["knee"])
    floor = float(spec["core_floor"])
    index = np.clip(np.searchsorted(edges, abs_eta, side="right") - 1, 0, len(offset) - 1)
    value = offset[index] + slope[index] * np.clip(pt - knee, 0.0, None)
    return np.maximum(value, floor)


def load_kernel_spec(device) -> tuple[dict, dict]:
    model, checkpoint, config = load_frozen_model(KERNEL_CKPT, device)
    step = model.decoder.steps[0]
    floor_spec = step.sigma_floor_spec
    per_map = {
        "offset": list(floor_spec["linear_offset"]),
        "slope": list(floor_spec["linear_slope"]),
        "edges": list(floor_spec["eta_bins"]),
        "knee": float(floor_spec.get("knee_pt_gev", 0.0)),
        "core_floor": float(config["model"]["core_sigma_floors"][0]),
        "declared_eta_bins": list(EFFICIENCY_BINS),
    }
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    meta = {"checkpoint": str(KERNEL_CKPT), "global_epoch": checkpoint.get("global_epoch"),
            "tail_ratio": float(floor_spec.get("tail_ratio", 0.0)),
            "kernel_eta_bins": list(floor_spec["eta_bins"])}
    return per_map, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "kernel_gap_decomposition")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    spec, meta = load_kernel_spec(device)
    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "kernel_checkpoint": meta,
        "kernel_law": "max(core_floor, offset(|eta|) + slope(|eta|) * max(0, pT - knee))",
        "kernel_tables": {"offset": [round(v, 8) for v in spec["offset"]],
                          "slope": [round(v, 8) for v in spec["slope"]]},
        "eta_edges": ETA_EDGES,
        "pt_edges": PT_EDGES,
        "samples": {},
    }
    print(f"kernel from {Path(meta['checkpoint']).name} (epoch {meta['global_epoch']})")
    print(f"  offset {[round(v,6) for v in spec['offset']]}")
    print(f"  slope  {[round(v,6) for v in spec['slope']]}")
    print(f"  knee {spec['knee']} GeV, core floor {spec['core_floor']}, tail_ratio {meta['tail_ratio']}")

    with h5py.File(PAIRS, "r") as handle:
        for sample in SAMPLES:
            if sample not in handle:
                continue
            keep = np.flatnonzero(handle[sample]["match_status"][:] == 0)
            truth = handle[sample]["truth"][:][keep].astype(np.float64)
            reco = handle[sample]["reco"][:][keep].astype(np.float64)
            pt, eta = kinematics(truth)
            abs_eta = np.abs(eta)
            residual = log_ratio(reco, truth)              # (N, 2), the detector's real response
            sigma_measured = float(np.std(residual))
            sigma_declared = float(np.sqrt(np.mean(card_r(pt, abs_eta) ** 2)))
            sigma_kernel = float(np.sqrt(np.mean(kernel_sigma(pt, abs_eta, spec) ** 2)))

            block = {
                "n_pairs": int(len(truth)),
                "pt_median_gev": float(np.median(pt)),
                "abs_eta_median": float(np.median(abs_eta)),
                "sigma_measured": sigma_measured,
                "sigma_declared": sigma_declared,
                "sigma_kernel": sigma_kernel,
                "measured_over_declared": sigma_measured / sigma_declared,
                "kernel_over_measured": sigma_kernel / sigma_measured,
                "kernel_over_declared": sigma_kernel / sigma_declared,
            }
            print(f"\n== {sample}: {len(truth)} pairs, median pT {block['pt_median_gev']:.2f} GeV, "
                  f"median |eta| {block['abs_eta_median']:.2f}")
            print(f"   measured {sigma_measured:.5f} | declared {sigma_declared:.5f} | "
                  f"kernel {sigma_kernel:.5f}")
            print(f"   measured/declared {block['measured_over_declared']:.3f} | "
                  f"kernel/measured {block['kernel_over_measured']:.3f}")

            # ---- per |eta| bin
            by_eta = {}
            for low, high, _a, _b in EFFICIENCY_BINS:
                mask = (abs_eta >= low) & (abs_eta < high)
                if mask.sum() < 200:
                    continue
                entry = {
                    "n_muons": int(mask.sum()),
                    "pt_median_gev": float(np.median(pt[mask])),
                    "sigma_measured": float(np.std(residual[mask])),
                    "sigma_declared": float(np.sqrt(np.mean(card_r(pt[mask], abs_eta[mask]) ** 2))),
                    "sigma_kernel": float(np.sqrt(np.mean(kernel_sigma(pt[mask], abs_eta[mask], spec) ** 2))),
                }
                entry["kernel_over_measured"] = entry["sigma_kernel"] / entry["sigma_measured"]
                entry["measured_over_declared"] = entry["sigma_measured"] / entry["sigma_declared"]
                by_eta[f"{low:.1f}-{high:.1f}"] = entry
                print(f"   |eta| {low:.1f}-{high:.1f}: n {entry['n_muons']:6d}  "
                      f"pT~{entry['pt_median_gev']:5.2f}  measured {entry['sigma_measured']:.5f}  "
                      f"kernel {entry['sigma_kernel']:.5f}  ratio {entry['kernel_over_measured']:.3f}")
            block["by_eta"] = by_eta

            # ---- per pT bin (all |eta|)
            by_pt = {}
            for low, high in zip(PT_EDGES[:-1], PT_EDGES[1:]):
                mask = (pt >= low) & (pt < high)
                if mask.sum() < 200:
                    continue
                entry = {
                    "n_muons": int(mask.sum()),
                    "sigma_measured": float(np.std(residual[mask])),
                    "sigma_kernel": float(np.sqrt(np.mean(kernel_sigma(pt[mask], abs_eta[mask], spec) ** 2))),
                    "abs_eta_median": float(np.median(abs_eta[mask])),
                }
                entry["kernel_over_measured"] = entry["sigma_kernel"] / entry["sigma_measured"]
                by_pt[f"{low:.0f}-{high:.0f}"] = entry
            block["by_pt"] = by_pt
            report["samples"][sample] = block

    # ---- the prior samples' kinematics, and the kernel applied to them
    for name, path in (("jpsi_prior_signal", JPSI_PRIOR), ("upsilon_prior_1s", UPSILON_PRIOR)):
        if not path.exists():
            continue
        with h5py.File(path, "r") as handle:
            data = handle["FDL/zData"][:200000].astype(np.float64).reshape(-1, 2, 4)
            component = handle["FDL/component_id"][:200000] if "FDL/component_id" in handle else None
        if component is not None and name.startswith("upsilon"):
            data = data[component == 0]
        elif component is not None and name.startswith("jpsi"):
            data = data[component == 0]
        pt, eta = kinematics(data)
        abs_eta = np.abs(eta)
        sigma_kernel = float(np.sqrt(np.mean(kernel_sigma(pt, abs_eta, spec) ** 2)))
        entry = {
            "n_pairs": int(len(data)),
            "pt_median_gev": float(np.median(pt)),
            "abs_eta_median": float(np.median(abs_eta)),
            "sigma_kernel": sigma_kernel,
            "eta_histogram": np.histogram(abs_eta, bins=ETA_EDGES)[0].tolist(),
            "pt_histogram": np.histogram(pt, bins=PT_EDGES)[0].tolist(),
        }
        report.setdefault("priors", {})[name] = entry
        print(f"\n== prior {name}: {len(data)} pairs, median pT {entry['pt_median_gev']:.2f} GeV, "
              f"median |eta| {entry['abs_eta_median']:.2f}, kernel sigma {sigma_kernel:.5f}")

    (output_dir / "gap_decomposition.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(output_dir / "REPORT.md", report)
    print(f"\nwrote {output_dir}")
    return 0


def write_report(path: Path, report: dict) -> None:
    lines = [
        "# Why the width gap differs between scales",
        "",
        f"*{report['created_utc']} - read-only.*",
        "",
        f"Kernel from `{Path(report['kernel_checkpoint']['checkpoint']).name}` "
        f"(epoch {report['kernel_checkpoint']['global_epoch']}), law "
        f"`{report['kernel_law']}`; tail_ratio "
        f"{report['kernel_checkpoint']['tail_ratio']}.",
        "",
        "Three quantities on the same muons: **measured** (the Delphes pair sample's own "
        "per-muon scatter), **declared** (the card's `sqrt(a^2 + (b pT)^2)`), and **kernel** "
        "(what the decoder injects).",
        "",
        "| sample | n | median pT | median \\|eta\\| | measured | declared | kernel | kernel/measured |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sample, block in report["samples"].items():
        lines.append(
            f"| {sample} | {block['n_pairs']} | {block['pt_median_gev']:.2f} | "
            f"{block['abs_eta_median']:.2f} | {block['sigma_measured']:.5f} | "
            f"{block['sigma_declared']:.5f} | {block['sigma_kernel']:.5f} | "
            f"**{block['kernel_over_measured']:.3f}** |"
        )
    for sample, block in report["samples"].items():
        lines += ["", f"## {sample} by |eta|", "",
                  "| \\|eta\\| | n | pT median | measured | kernel | kernel/measured | measured/declared |",
                  "|---|---|---|---|---|---|---|"]
        for name, entry in block.get("by_eta", {}).items():
            lines.append(
                f"| {name} | {entry['n_muons']} | {entry['pt_median_gev']:.2f} | "
                f"{entry['sigma_measured']:.5f} | {entry['sigma_kernel']:.5f} | "
                f"**{entry['kernel_over_measured']:.3f}** | {entry['measured_over_declared']:.3f} |"
            )
        lines += ["", f"## {sample} by pT", "",
                  "| pT [GeV] | n | median \\|eta\\| | measured | kernel | kernel/measured |",
                  "|---|---|---|---|---|---|"]
        for name, entry in block.get("by_pt", {}).items():
            lines.append(
                f"| {name} | {entry['n_muons']} | {entry['abs_eta_median']:.2f} | "
                f"{entry['sigma_measured']:.5f} | {entry['sigma_kernel']:.5f} | "
                f"**{entry['kernel_over_measured']:.3f}** |"
            )
    if report.get("priors"):
        lines += ["", "## Prior samples (kinematics and the kernel applied to them)", "",
                  "| prior | n | median pT | median \\|eta\\| | kernel sigma |", "|---|---|---|---|---|"]
        for name, entry in report["priors"].items():
            lines.append(
                f"| {name} | {entry['n_pairs']} | {entry['pt_median_gev']:.2f} | "
                f"{entry['abs_eta_median']:.2f} | {entry['sigma_kernel']:.5f} |"
            )
    lines += ["", "## Read", "",
              "* `kernel/measured` flat across |eta| and pT means the amplitude law is uniformly "
              "low or high; a gradient means the gap is a composition effect.",
              "* `measured/declared` tests the card itself: the Delphes card's declared resolution "
              "against what its own output actually shows.",
              ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
