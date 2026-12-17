#!/usr/bin/env python
"""P3: which variable carries the Upsilon failure - boost, opening angle, or m/pT?

The 2026-10-06 stratification pinned the high-boost failure to a pair-pT sextile,
but at the same pair-pT the three mass scales differ in *opening angle* and in
*m/pT* (Upsilon m/pT ~ 0.3 against J/psi ~ 0.1), so the separating variable was
still undetermined. This script re-bins the **same** decodes (same checkpoint,
same priors and components, same zero/native noise, 80k events per region) on
each candidate variable and asks a single question:

    at matched value of the candidate, do the three mass scales fail by the same
    amount?

The candidate whose residual curve collapses across regions is the separator.
Quantitatively: for every bin in the common support, the spread of
log10(residual std) across the regions present; the separator has the smallest
spread. A variable that explains nothing instead shows no dynamic range at all.

Read-only: checkpoints and priors are read; outputs go to --output-dir.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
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
from fixed_z_noise_budget import decode_mass_matrix, mass8  # noqa: E402
from tail_pt_control_regions import REGIONS, load_component, pair_pt  # noqa: E402

VARIABLES = {
    "pair_pt": {"label": r"pair $p_T$ [GeV]", "edges": np.geomspace(1.0, 64.0, 13)},
    "delta_r": {"label": r"$\Delta R(\mu\mu)$", "edges": np.linspace(0.05, math.pi, 16)},
    "mass_over_pt": {"label": r"$m/\mathrm{pair}\,p_T$", "edges": np.geomspace(0.03, 12.0, 18)},
}
MIN_PER_BIN = 100


def variables_of(z: np.ndarray) -> dict:
    """The three candidate separating variables from the truth four-vectors."""
    values = np.asarray(z, dtype=np.float64).reshape(-1, 2, 4)

    def kinematics(pair):
        pt = np.hypot(pair[..., 0], pair[..., 1])
        pz = pair[..., 2]
        magnitude = np.sqrt(pt * pt + pz * pz)
        eta = 0.5 * np.log((magnitude + pz) / np.maximum(magnitude - pz, 1e-12))
        phi = np.arctan2(pair[..., 1], pair[..., 0])
        return pt, eta, phi

    _, eta, phi = kinematics(values)
    mass = mass8(np.asarray(z, dtype=np.float64).reshape(-1, 8))
    pt_pair = pair_pt(z)
    d_eta = eta[:, 0] - eta[:, 1]
    d_phi = np.abs(phi[:, 0] - phi[:, 1])
    d_phi = np.minimum(d_phi, 2 * np.pi - d_phi)
    delta_r = np.hypot(d_eta, d_phi)
    with np.errstate(divide="ignore", invalid="ignore"):
        mass_over_pt = mass / pt_pair
    return {"pair_pt": pt_pair, "delta_r": delta_r, "mass_over_pt": mass_over_pt,
            "mass": mass}


def binned_residual(variable: np.ndarray, residual: np.ndarray, edges: np.ndarray,
                    sigma_ref_mev: float) -> list[dict]:
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (variable >= low) & (variable < high)
        if mask.sum() < MIN_PER_BIN:
            continue
        std_mev = float(np.std(residual[mask]) * 1000.0)
        rows.append({
            "low": float(low), "high": float(high), "n": int(mask.sum()),
            "center": float(0.5 * (low + high)),
            "residual_mean_mev": float(np.mean(residual[mask]) * 1000.0),
            "residual_std_mev": std_mev,
            "residual_std_over_sigma_ref": std_mev / sigma_ref_mev if sigma_ref_mev else float("nan"),
        })
    return rows


def collapse_metric(curves: dict[str, list[dict]], key: str) -> dict:
    """Spread of log10(residual) across regions at matched variable value.

    ``key`` is ``residual_std_mev`` (raw) or ``residual_std_over_sigma_ref``
    (normalised, which removes the trivial mass-scale scaling and asks whether
    the regions fail by the same *relative* amount).
    """
    buckets: dict[float, dict[str, float]] = {}
    for region, rows in curves.items():
        for row in rows:
            value = row.get(key)
            if value is None or not math.isfinite(value) or value <= 0:
                continue
            buckets.setdefault(round(row["center"], 6), {})[region] = value
    spreads, full = [], 0
    for value, per_region in buckets.items():
        if len(per_region) < 2:
            continue
        if len(per_region) == len(curves):
            full += 1
        logs = [math.log10(v) for v in per_region.values()]
        spreads.append(max(logs) - min(logs))
    if not spreads:
        return {"shared_bins": 0, "bins_with_all_regions": 0,
                "mean_dex_spread": float("nan"), "max_dex_spread": float("nan")}
    return {"shared_bins": len(spreads), "bins_with_all_regions": full,
            "mean_dex_spread": float(np.mean(spreads)),
            "max_dex_spread": float(np.max(spreads))}


def dynamic_range(curves: dict[str, list[dict]], key: str) -> float:
    """Mean within-region log10 range of the residual curve (flat = explains nothing)."""
    ranges = []
    for rows in curves.values():
        values = [row[key] for row in rows if math.isfinite(row.get(key, float("nan"))) and row[key] > 0]
        if len(values) >= 3:
            ranges.append(math.log10(max(values)) - math.log10(min(values)))
    return float(np.mean(ranges)) if ranges else float("nan")


def matched_weights(reference: np.ndarray, target: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Weights that make ``target``'s distribution in a variable match ``reference``'s.

    Per-bin density ratio (reference / target), applied to the target events. Bins
    where the target is empty keep weight zero; bins where the reference is empty
    are dropped by giving them zero weight as well.
    """
    ref_counts, _ = np.histogram(reference, bins=edges)
    tgt_counts, _ = np.histogram(target, bins=edges)
    ratio = np.zeros_like(ref_counts, dtype=np.float64)
    usable = (ref_counts > 0) & (tgt_counts > 0)
    ratio[usable] = (ref_counts[usable] / ref_counts[usable].sum()) / (
        tgt_counts[usable] / tgt_counts[usable].sum())
    index = np.clip(np.digitize(target, edges) - 1, 0, len(ratio) - 1)
    outside = (target < edges[0]) | (target >= edges[-1])
    weights = ratio[index]
    weights[outside] = 0.0
    return weights


def weighted_stats(residual: np.ndarray, weights: np.ndarray, sigma_ref_mev: float) -> dict:
    mask = weights > 0
    if mask.sum() < MIN_PER_BIN:
        return {}
    values = residual[mask]
    w = weights[mask]
    mean = float(np.average(values, weights=w))
    variance = float(np.average((values - mean) ** 2, weights=w))
    std_mev = math.sqrt(max(variance, 0.0)) * 1000.0
    return {"n": int(mask.sum()), "residual_mean_mev": mean * 1000.0,
            "residual_std_mev": std_mev,
            "residual_std_over_sigma_ref": std_mev / sigma_ref_mev if sigma_ref_mev else float("nan"),
            "effective_sample_size": float(w.sum() ** 2 / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else 0.0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_D3b" / "best_model.pt")
    parser.add_argument("--events", type=int, default=80000)
    parser.add_argument("--core", type=float, default=1.0)
    parser.add_argument("--tail", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--seed", type=int, default=20261006)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "p3")
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    model.eval()

    payload: dict = {
        "schema_version": 1,
        "diagnostic": "P3 separating variable: pair-pT vs opening angle vs m/pT",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "global_epoch": checkpoint.get("global_epoch"),
        "events_per_region": int(args.events),
        "native_multipliers": {"core": args.core, "tail": args.tail},
        "variables": {name: {"edges": [float(v) for v in spec["edges"]]}
                      for name, spec in VARIABLES.items()},
        "regions": {},
    }
    curves: dict[str, dict[str, list[dict]]] = {name: {} for name in VARIABLES}
    decoded_store: dict[str, dict] = {}
    for label, relative, component_id, sigma_ref, marker in REGIONS:
        prior = REPO_ROOT / relative
        if not prior.exists():
            print(f"[skip] {label}: missing prior")
            continue
        z = load_component(prior, component_id, args.events, args.seed)
        info = variables_of(z)
        truth = info["mass"]
        entry = {
            "prior": relative, "component_id": component_id, "sigma_reference_mev": sigma_ref,
            "n": int(len(z)),
            "median_pair_pt_gev": float(np.median(info["pair_pt"])),
            "median_delta_r": float(np.median(info["delta_r"])),
            "median_mass_over_pt": float(np.median(info["mass_over_pt"])),
            "decodes": {},
        }
        entry["decodes"] = {}
        for name, core_mult, tail_mult in (("zero", 0.0, 0.0), ("native", args.core, args.tail)):
            matrix, _ = decode_mass_matrix(model, z, batch_size=8192, device=device,
                                           core=core_mult, tail=tail_mult, draws=1, seed=args.seed + 23)
            decoded = matrix[:, 0]
            residual = decoded - truth
            block = {"overall_residual_std_mev": float(np.std(residual) * 1000.0), "tables": {}}
            for variable, spec in VARIABLES.items():
                rows = binned_residual(info[variable], residual, spec["edges"], sigma_ref)
                block["tables"][variable] = rows
                if name == "zero":
                    curves[variable][label] = rows
            entry["decodes"][name] = block
            if name == "zero":
                # kept out of the JSON payload (arrays), used for the matched test
                decoded_store[label] = {
                    "residual": residual,
                    "variables": {key: np.asarray(info[key]) for key in VARIABLES},
                    "sigma_ref": sigma_ref,
                }
            print(f"{label:16s} [{name}] median pair-pT {np.median(info['pair_pt']):6.2f} | "
                  f"median dR {np.median(info['delta_r']):5.3f} | "
                  f"median m/pT {np.median(info['mass_over_pt']):5.3f} | "
                  f"overall std {block['overall_residual_std_mev']:8.1f} MeV")
        payload["regions"][label] = entry

    # ---- matched comparison: reweight each region onto the reference region's
    #      distribution in one variable and see whether the residual collapses
    reference_label = next((label for label in payload["regions"] if "J/psi" in label), None)
    matched: dict = {}
    if reference_label:
        ref = decoded_store[reference_label]
        for variable, spec in VARIABLES.items():
            edges = spec["edges"]
            ref_values = ref["variables"][variable]
            entry: dict = {"reference": reference_label,
                           "reference_std_over_sigma_ref": float(
                               np.std(ref["residual"]) * 1000.0 / ref["sigma_ref"])}
            for label, block in decoded_store.items():
                if label == reference_label:
                    continue
                sigma_ref = block["sigma_ref"]
                weights = matched_weights(ref_values, block["variables"][variable], edges)
                entry[label] = {
                    "unmatched_std_over_sigma_ref": float(
                        np.std(block["residual"]) * 1000.0 / sigma_ref),
                    "matched": weighted_stats(block["residual"], weights, sigma_ref),
                }
            matched[variable] = entry
        payload["matched"] = matched

    payload["collapse"] = {
        name: {
            "raw": collapse_metric(region_curves, "residual_std_mev"),
            "normalised": collapse_metric(region_curves, "residual_std_over_sigma_ref"),
            "within_region_dynamic_range_dex": dynamic_range(region_curves,
                                                             "residual_std_over_sigma_ref"),
        }
        for name, region_curves in curves.items()
    }
    ranked = sorted(payload["collapse"].items(),
                    key=lambda item: item[1]["normalised"]["mean_dex_spread"])
    payload["ranking"] = [{"variable": name, **stats} for name, stats in ranked]

    (output_dir / "p3_separating_variable.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # ---- figure 1: raw and sigma_ref-normalised residual vs each candidate
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0))
    for column, (variable, spec) in enumerate(VARIABLES.items()):
        for label, rows in curves[variable].items():
            if not rows:
                continue
            centers = [row["center"] for row in rows]
            axes[0, column].plot(centers, [row["residual_std_mev"] for row in rows],
                                 marker="o", ms=4, lw=1.4, label=label)
            axes[1, column].plot(centers, [row["residual_std_over_sigma_ref"] for row in rows],
                                 marker="o", ms=4, lw=1.4, label=label)
        axes[0, column].set_yscale("log")
        axes[0, column].set_ylabel("zero-noise residual std [MeV]")
        axes[1, column].set_yscale("log")
        axes[1, column].set_ylabel(r"residual std / $\sigma_{ref}$")
        axes[1, column].set_xlabel(spec["label"])
        for row in (0, 1):
            axes[row, column].grid(alpha=0.25, which="both")
            axes[row, column].legend(frameon=False, fontsize=8)
        raw = payload["collapse"][variable]["raw"]
        norm = payload["collapse"][variable]["normalised"]
        axes[0, column].set_title(
            f"{spec['label']}: raw spread {raw['mean_dex_spread']:.2f} dex "
            f"({raw['shared_bins']} shared bins)\n"
            f"normalised spread {norm['mean_dex_spread']:.2f} dex, "
            f"dynamic range {payload['collapse'][variable]['within_region_dynamic_range_dex']:.2f} dex",
            fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "fig10_p3_separating_variable.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: two-dimensional map for the Upsilon region
    upsilon_label = next((label for label in payload["regions"] if "psilon" in label), None)
    if upsilon_label:
        prior_rel = payload["regions"][upsilon_label]["prior"]
        component = payload["regions"][upsilon_label]["component_id"]
        z = load_component(REPO_ROOT / prior_rel, component, args.events, args.seed)
        info = variables_of(z)
        matrix, _ = decode_mass_matrix(model, z, batch_size=8192, device=device,
                                       core=0.0, tail=0.0, draws=1, seed=args.seed + 23)
        residual = matrix[:, 0] - info["mass"]
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
        for axis, (xvar, yvar) in zip(axes, (("pair_pt", "mass_over_pt"), ("pair_pt", "delta_r"))):
            xedges, yedges = VARIABLES[xvar]["edges"], VARIABLES[yvar]["edges"]
            grid = np.full((len(yedges) - 1, len(xedges) - 1), np.nan)
            for i in range(len(yedges) - 1):
                for j in range(len(xedges) - 1):
                    mask = ((info[xvar] >= xedges[j]) & (info[xvar] < xedges[j + 1])
                            & (info[yvar] >= yedges[i]) & (info[yvar] < yedges[i + 1]))
                    if mask.sum() >= 30:
                        grid[i, j] = np.std(residual[mask]) * 1000.0
            mesh = axis.pcolormesh(xedges, yedges, grid, shading="auto", cmap="magma",
                                   norm=matplotlib.colors.LogNorm())
            axis.set_xscale("log")
            axis.set_xlabel(VARIABLES[xvar]["label"])
            axis.set_ylabel(VARIABLES[yvar]["label"])
            axis.set_title(f"{upsilon_label}: zero-noise residual std [MeV]")
            fig.colorbar(mesh, ax=axis, label="residual std [MeV]")
        fig.tight_layout()
        fig.savefig(output_dir / "fig11_p3_upsilon_2d.png", dpi=150)
        plt.close(fig)

    # ---- figure 3: matched comparison (does reweighting onto J/psi kinematics fix it?)
    if "matched" in payload:
        fig, axes = plt.subplots(1, len(VARIABLES), figsize=(16.5, 4.8), sharey=False)
        for axis, (variable, spec) in zip(np.atleast_1d(axes), VARIABLES.items()):
            block = payload["matched"][variable]
            labels = [key for key in block if key not in ("reference", "reference_std_over_sigma_ref")]
            xs = np.arange(len(labels))
            unmatched = [block[key]["unmatched_std_over_sigma_ref"] for key in labels]
            matched_values = [block[key]["matched"].get("residual_std_over_sigma_ref", np.nan)
                              for key in labels]
            ess = [block[key]["matched"].get("effective_sample_size", 0.0) for key in labels]
            axis.bar(xs - 0.2, unmatched, 0.4, label="unmatched", color="tab:blue")
            axis.bar(xs + 0.2, matched_values, 0.4, label="matched on this variable", color="tab:red")
            axis.axhline(block["reference_std_over_sigma_ref"], color="black", ls=":", lw=1.2,
                         label=f"J/psi reference ({block['reference_std_over_sigma_ref']:.2f})")
            for index, value in enumerate(ess):
                axis.text(index, 0.02, f"ESS {value:,.0f}", ha="center", va="bottom", fontsize=7,
                          rotation=90)
            axis.set_yscale("log")
            axis.set_xticks(xs)
            axis.set_xticklabels([name.replace(" ", "\n") for name in labels], fontsize=8)
            axis.set_ylabel(r"zero-noise residual std / $\sigma_{ref}$")
            axis.set_title(f"matched on {spec['label']}")
            axis.grid(alpha=0.25, axis="y", which="both")
            axis.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(output_dir / "fig12_p3_matched.png", dpi=150)
        plt.close(fig)

    print("\n=== cross-region collapse (smaller = better separator) ===")
    print("  variable        raw spread   normalised spread   dyn. range   bins(all regions)")
    for item in payload["ranking"]:
        raw, norm = item["raw"], item["normalised"]
        print(f"  {item['variable']:14s} {raw['mean_dex_spread']:8.3f} dex {norm['mean_dex_spread']:12.3f} dex "
              f"{item['within_region_dynamic_range_dex']:10.3f} dex {norm['bins_with_all_regions']:8d}")
    print(f"\njson   : {output_dir / 'p3_separating_variable.json'}")
    print(f"figure : {output_dir / 'fig10_p3_separating_variable.png'}")
    if upsilon_label:
        print(f"figure : {output_dir / 'fig11_p3_upsilon_2d.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
