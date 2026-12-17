#!/usr/bin/env python
"""Control: is the high-boost tail failure specific to the Upsilon mass scale?

The 2026-10-06 stratification showed that for Upsilon(1S) the thrown-away events
sit entirely in the top pair-pT sextile (7.5-193 GeV; tail fraction 0.83 against
~0 below 7.5 GeV), and that this region is *densely* populated by the training
priors in pair-pT (J/psi 96.4% and Z 65.9% above 7.5 GeV). So pair-pT coverage is
not the issue; the open question is whether the high-boost response is broken at
*all* masses (a universal high-boost defect that the inclusive gauges hide) or
only at the Upsilon mass scale (where the training windows provide no labels).

This script decodes a fixed sample from each region at zero and at native noise,
bins by **fixed** pair-pT edges, and reports the same response-error statistics
per bin, so that regions can be compared at the same boost:

  * residual mean / std (decoded - truth),
  * tail fractions at absolute thresholds (150 / 300 MeV) and relative to the
    region's reference resolution (3 sigma_ref / 5 sigma_ref),
  * the region's own median pair-pT for reference.

Reference resolutions (MeV, std): J/psi 28.03 (CMS x-space data std), Upsilon(1S)
84.42 (our own fit), Z 2884 (the adopted quadrature target).

Read-only: checkpoints and priors are read, outputs go to --output-dir.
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
from fixed_z_noise_budget import decode_mass_matrix, mass8  # noqa: E402

FIXED_EDGES_GEV = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 1.0e9)
TAIL_THRESHOLDS_MEV = (150.0, 300.0)

REGIONS = [
    # label, prior (relative), component_id, reference sigma [MeV], marker
    ("J/psi signal", "D:/otus_program_data/otus/data/jpsi_unified_bare_tms10.hdf5", 0, 28.03, "o"),
    ("Upsilon(1S)", "D:/otus_program_data/otus/data/upsilon_prior_continuumReweighted.hdf5", 0, 84.42, "s"),
    ("Z continuum", "D:/otus_program_data/otus/data/z_unified_bare_tms22p8.hdf5", 3, 2884.0, "^"),
]


def pair_pt(z: np.ndarray) -> np.ndarray:
    values = np.asarray(z, dtype=np.float64)
    return np.hypot(values[:, 0] + values[:, 4], values[:, 1] + values[:, 5])


def load_component(prior: Path, component_id: int, events: int, seed: int):
    import h5py

    with h5py.File(prior, "r") as handle:
        store = handle["FDL/zData"]
        if component_id >= 0 and "FDL/component_id" in handle:
            ids = np.asarray(handle["FDL/component_id"][:])
            index = np.flatnonzero(ids == component_id)
            if index.size == 0:
                raise SystemExit(f"component {component_id} empty in {prior}")
            take = index if index.size <= events else index[:events]
            z = np.asarray(store[:][take], dtype=np.float32)
        else:
            z = np.asarray(store[:events], dtype=np.float32)
    rng = np.random.default_rng(seed)
    if len(z) > events:
        z = z[rng.choice(len(z), size=events, replace=False)]
    return np.ascontiguousarray(z)


def bin_rows(truth, decoded, pt, sigma_ref_mev):
    residual = decoded - truth
    rows = []
    for low, high in zip(FIXED_EDGES_GEV[:-1], FIXED_EDGES_GEV[1:]):
        mask = (pt >= low) & (pt < high)
        if mask.sum() < 200:
            continue
        local = residual[mask]
        absolute = np.abs(local)
        row = {
            "pair_pt_low_gev": float(low),
            "pair_pt_high_gev": float(min(high, 1.0e3)),
            "n": int(mask.sum()),
            "residual_mean_mev": float(np.mean(local) * 1000.0),
            "residual_std_mev": float(np.std(local) * 1000.0),
            "tail_fractions": {f"abs{int(t)}mev": float(np.mean(absolute > t / 1000.0))
                               for t in TAIL_THRESHOLDS_MEV},
        }
        for multiple in (3.0, 5.0):
            row["tail_fractions"][f"{int(multiple)}sigma_ref"] = float(
                np.mean(absolute > multiple * sigma_ref_mev / 1000.0))
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_D3b" / "best_model.pt")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "tail_pt_control_regions")
    parser.add_argument("--events", type=int, default=80000)
    parser.add_argument("--core", type=float, default=1.0)
    parser.add_argument("--tail", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--seed", type=int, default=20261006)
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    model.eval()

    payload = {
        "schema_version": 1,
        "diagnostic": "high-boost tail control across mass scales",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "global_epoch": checkpoint.get("global_epoch"),
        "device": str(device),
        "events_per_region": int(args.events),
        "fixed_edges_gev": [float(v) for v in FIXED_EDGES_GEV[:-1]] + ["inf"],
        "native_multipliers": {"core": args.core, "tail": args.tail},
        "regions": {},
    }
    for label, relative, component_id, sigma_ref, _marker in REGIONS:
        prior = REPO_ROOT / relative
        if not prior.exists():
            print(f"[skip] {label}: {prior} not found")
            continue
        z = load_component(prior, component_id, args.events, args.seed)
        truth = mass8(z)
        pt = pair_pt(z)
        entry = {
            "prior": relative,
            "component_id": component_id,
            "sigma_reference_mev": sigma_ref,
            "n": int(len(z)),
            "median_pair_pt_gev": float(np.median(pt)),
            "median_mass_gev": float(np.median(truth)),
            "decodes": {},
        }
        for name, core_mult, tail_mult in (("zero", 0.0, 0.0), ("native", args.core, args.tail)):
            matrix, _ = decode_mass_matrix(model, z, batch_size=8192, device=device,
                                           core=core_mult, tail=tail_mult, draws=1,
                                           seed=args.seed + 23)
            decoded = matrix[:, 0]
            rows = bin_rows(truth, decoded, pt, sigma_ref)
            entry["decodes"][name] = {
                "rows": rows,
                "overall_residual_std_mev": float(np.std(decoded - truth) * 1000.0),
                "overall_tail_fraction_abs150mev": float(
                    np.mean(np.abs(decoded - truth) > 0.150)),
                "overall_tail_fraction_3sigma_ref": float(
                    np.mean(np.abs(decoded - truth) > 3.0 * sigma_ref / 1000.0)),
            }
            print(f"{label:16s} [{name}] median pair-pT {np.median(pt):6.2f} GeV | "
                  f"overall res std {np.std(decoded - truth) * 1000:7.1f} MeV | "
                  f"tail>150MeV {entry['decodes'][name]['overall_tail_fraction_abs150mev']:.4f} | "
                  f"tail>3sigRef {entry['decodes'][name]['overall_tail_fraction_3sigma_ref']:.4f}")
            for row in rows:
                print(f"     pT {row['pair_pt_low_gev']:5.1f}-{row['pair_pt_high_gev']:<6.1f} "
                      f"n={row['n']:>5d}  std {row['residual_std_mev']:7.1f}  "
                      f"mean {row['residual_mean_mev']:8.1f}  "
                      f"3sig {row['tail_fractions']['3sigma_ref']:.3f}  "
                      f"150MeV {row['tail_fractions']['abs150mev']:.3f}")
        payload["regions"][label] = entry

    (output_dir / "tail_pt_control_regions.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    fig.suptitle("Response error vs pair-pT across mass scales (Run_H_D3b best, "
                 "zero noise = mean map only)", fontsize=12.5, fontweight="bold")
    for label, _relative, _component, _sigma, marker in REGIONS:
        entry = payload["regions"].get(label)
        if not entry:
            continue
        rows = entry["decodes"]["zero"]["rows"]
        xs = [0.5 * (r["pair_pt_low_gev"] + min(r["pair_pt_high_gev"], 64.0)) for r in rows]
        axes[0].plot(xs, [r["residual_std_mev"] for r in rows], marker + "-", label=label, lw=2)
        axes[1].plot(xs, [r["tail_fractions"]["abs150mev"] for r in rows], marker + "-",
                     label=label, lw=2)
        axes[2].plot(xs, [r["tail_fractions"]["3sigma_ref"] for r in rows], marker + "-",
                     label=label, lw=2)
    for ax, title, ylabel in (
        (axes[0], "(a) local response spread", "residual std [MeV]"),
        (axes[1], "(b) tail, absolute 150 MeV", "fraction |decoded - truth| > 150 MeV"),
        (axes[2], "(c) tail, 3 x region reference", "fraction > 3 sigma_ref"),
    ):
        ax.set_xscale("log")
        ax.set_yscale("log" if ax is axes[0] else "linear")
        ax.set_xlabel("truth pair-pT [GeV]")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, ls=":")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(output_dir / "tail_pt_control_regions.png")
    plt.close(fig)

    print(f"\n[ok] {output_dir / 'tail_pt_control_regions.json'}")
    print(f"[ok] {output_dir / 'tail_pt_control_regions.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
