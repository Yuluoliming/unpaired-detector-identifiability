#!/usr/bin/env python
"""P1b: does the real CMS simulation's muon response look like the Delphes card?

Both sides are reduced to the same paired contract (truth/reco four-vectors per
event, charge ordered) and the *same* estimators are applied to both, because a
card-vs-data ratio that mixes a response width with a fitted peak width was
already retracted once (see `deliverables/p3...` and memory 1.21):

* per-muon response   log(pT_reco / pT_truth), in bins of truth pT and |eta|;
* pair-mass response  log(m_reco / m_truth) per event.

Every distribution is reported with four estimators (std, median-absolute-based
sigma, RMS about zero, and the central 68% half-width) so that no conclusion
depends on one convention. Bootstrapped uncertainties come from resampling
events, not muons, so within-event correlations are preserved.

Read-only.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from paired_delphes import ENVELOPE  # noqa: E402

PT_EDGES = (0.0, 3.0, 6.0, 10.0, 16.0, 26.0, 1.0e9)
ETA_EDGES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.4)


def load_block(package: Path, sample: str) -> dict:
    with h5py.File(package, "r") as handle:
        if sample not in handle:
            raise SystemExit(f"{package} has no group {sample!r}; groups: {list(handle.keys())}")
        group = handle[sample]
        block = {
            "truth": group["truth"][:].astype(np.float64),
            "reco": group["reco"][:].astype(np.float64),
            "status": group["match_status"][:],
            "extra": (group["extra_reco_muons"][:] if "extra_reco_muons" in group
                      else np.zeros(len(group["match_status"]), dtype=np.int16)),
            "attrs": {key: group.attrs[key] for key in group.attrs},
        }
    keep = block["status"] == 0
    block["truth"] = block["truth"][keep]
    block["reco"] = block["reco"][keep]
    block["extra"] = block["extra"][keep]
    block["n_total"] = int(len(block["status"]))
    block["n_pairs"] = int(keep.sum())
    return block


def per_muon(pair: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pt and |eta| per muon, flattened, with the pair index kept."""
    pt = np.hypot(pair[..., 0], pair[..., 1])
    pz = pair[..., 2]
    magnitude = np.sqrt(pt * pt + pz * pz)
    eta = 0.5 * np.log((magnitude + pz) / np.maximum(magnitude - pz, 1e-12))
    return pt, np.abs(eta)


def mass_of(pair: np.ndarray) -> np.ndarray:
    total = pair.sum(axis=-2)
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


def estimators(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 10:
        return {}
    low, high = np.percentile(values, [16.0, 84.0])
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "sigma_from_median": float(1.4826 * np.median(np.abs(values - np.median(values)))),
        "rms_about_zero": float(np.sqrt(np.mean(values ** 2))),
        "half_68": float(0.5 * (high - low)),
    }


def bootstrap_sigma(values: np.ndarray, groups: np.ndarray, draws: int = 400, seed: int = 7) -> dict:
    """Bootstrap over *events* (groups), not over muons.

    Per-event counts/sums/sums-of-squares are precomputed, so a resample is a
    gather plus three sums; the standard deviation follows from
    ``E[x^2] - E[x]^2`` of the resampled aggregate.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    groups = np.asarray(groups).ravel()
    unique, inverse = np.unique(groups, return_inverse=True)
    if unique.size < 10 or values.size != groups.size:
        return {}
    counts = np.bincount(inverse).astype(np.float64)
    totals = np.bincount(inverse, weights=values)
    squares = np.bincount(inverse, weights=values ** 2)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, unique.size, size=(draws, unique.size))
    weight = counts[picks].sum(axis=1)
    first = totals[picks].sum(axis=1)
    second = squares[picks].sum(axis=1)
    variance = np.maximum(second / weight - (first / weight) ** 2, 0.0)
    samples = np.sqrt(variance)
    return {"std_bootstrap_mean": float(samples.mean()),
            "std_bootstrap_sd": float(samples.std()),
            "std_ci95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))],
            "n_groups": int(unique.size), "n_values": int(values.size)}


def summarise(block: dict, label: str) -> dict:
    truth, reco = block["truth"], block["reco"]
    pt_truth, eta_truth = per_muon(truth)
    pt_reco, _ = per_muon(reco)
    with np.errstate(divide="ignore", invalid="ignore"):
        muon_ratio = np.log(pt_reco / pt_truth)
        mass_truth, mass_reco = mass_of(truth), mass_of(reco)
        usable = (mass_truth > 1e-6) & (mass_reco > 1e-6)
        pair_ratio = np.log(mass_reco[usable] / mass_truth[usable])
    event_index = np.repeat(np.arange(len(truth)), 2)

    summary = {
        "label": label,
        "n_total": block["n_total"],
        "n_pairs": block["n_pairs"],
        "acceptance": block["n_pairs"] / max(block["n_total"], 1),
        "fraction_events_with_extra_muons": float(np.mean(block["extra"] > 0)),
        "per_muon": estimators(muon_ratio),
        "pair_mass": estimators(pair_ratio),
        "per_muon_bootstrap": bootstrap_sigma(muon_ratio.ravel(), event_index),
        "pair_mass_bootstrap": bootstrap_sigma(pair_ratio, np.arange(len(truth))),
        "per_muon_by_pt": [],
        "per_muon_by_eta": [],
    }
    flat_pt, flat_eta = pt_truth.ravel(), eta_truth.ravel()
    for low, high in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        mask = (flat_pt >= low) & (flat_pt < high)
        if mask.sum() < 100:
            continue
        entry = estimators(muon_ratio.ravel()[mask])
        entry.update({"low": float(low), "high": float(min(high, 1e3))})
        summary["per_muon_by_pt"].append(entry)
    for low, high in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
        mask = (flat_eta >= low) & (flat_eta < high)
        if mask.sum() < 100:
            continue
        entry = estimators(muon_ratio.ravel()[mask])
        entry.update({"low": float(low), "high": float(high)})
        summary["per_muon_by_eta"].append(entry)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delphes-package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--delphes-sample", default="upsilon1s")
    parser.add_argument("--cms-package", type=Path, required=True)
    parser.add_argument("--cms-sample", default=None)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "compare")
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    card = summarise(load_block(args.delphes_package.expanduser().resolve(), args.delphes_sample),
                     f"Delphes card ({args.delphes_sample})")
    cms_sample = args.cms_sample
    if cms_sample is None:
        with h5py.File(args.cms_package.expanduser().resolve(), "r") as handle:
            cms_sample = list(handle.keys())[0]
    cms = summarise(load_block(args.cms_package.expanduser().resolve(), cms_sample),
                    f"CMS simulation ({cms_sample})")

    payload = {
        "schema_version": 1,
        "diagnostic": "P1b: Delphes card response vs the real CMS simulation response",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "envelope": ENVELOPE,
        "estimators": "std | sigma_from_median (1.4826*MAD) | rms_about_zero | half_68",
        "card": card,
        "cms": cms,
    }
    if card["per_muon"] and cms["per_muon"]:
        payload["width_ratio_std"] = cms["per_muon"]["std"] / card["per_muon"]["std"]
        payload["width_ratio_half_68"] = cms["per_muon"]["half_68"] / card["per_muon"]["half_68"]
        payload["pair_mass_width_ratio_std"] = (cms["pair_mass"]["std"] / card["pair_mass"]["std"]
                                                if card["pair_mass"] and cms["pair_mass"] else None)
    (output_dir / "p1b_card_vs_cms.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                     encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for axis, key, xlabel in ((axes[0], "per_muon_by_pt", r"truth muon $p_T$ [GeV]"),
                              (axes[1], "per_muon_by_eta", r"truth muon $|\eta|$")):
        for block, colour in ((card, "tab:blue"), (cms, "tab:red")):
            rows = block[key]
            if not rows:
                continue
            centers = [0.5 * (row["low"] + row["high"]) for row in rows]
            # robust estimator is the primary curve: the plain std is dominated by
            # mis-reconstructed tails in the real simulation (see the report)
            axis.plot(centers, [row["sigma_from_median"] for row in rows],
                      marker="o", ms=5, lw=1.8, color=colour,
                      label=f"{block['label']} (robust)")
            axis.plot(centers, [row["std"] for row in rows], ls="--", lw=1.0, alpha=0.55,
                      color=colour, label=f"{block['label']} (std)")
        axis.set_xlabel(xlabel)
        axis.set_ylabel(r"$\sigma[\log(p_T^{reco}/p_T^{truth})]$")
        axis.grid(alpha=0.25, which="both")
        axis.legend(frameon=False, fontsize=7)
    axis = axes[2]
    labels = ["card", "CMS sim"]
    robust = [card["pair_mass"]["sigma_from_median"], cms["pair_mass"]["sigma_from_median"]]
    plain = [card["pair_mass"]["std"], cms["pair_mass"]["std"]]
    positions = np.arange(2)
    axis.bar(positions - 0.18, robust, 0.36, color=["tab:blue", "tab:red"], label="robust (MAD)")
    axis.bar(positions + 0.18, plain, 0.36, color=["tab:blue", "tab:red"], alpha=0.45,
             hatch="//", label="std")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel(r"$\sigma[\log(m_{reco}/m_{truth})]$")
    axis.set_yscale("log")
    axis.set_title("pair-mass response\n(robust vs tail-dominated std)")
    axis.grid(alpha=0.25, axis="y", which="both")
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "fig13_card_vs_cms_response.png", dpi=150)
    plt.close(fig)

    print(f"card : n_pairs {card['n_pairs']:,}/{card['n_total']:,} "
          f"| per-muon std {card['per_muon']['std']:.5f} (68% {card['per_muon']['half_68']:.5f}) "
          f"| pair-mass std {card['pair_mass']['std']:.5f}")
    print(f"cms  : n_pairs {cms['n_pairs']:,}/{cms['n_total']:,} "
          f"| per-muon std {cms['per_muon']['std']:.5f} (68% {cms['per_muon']['half_68']:.5f}) "
          f"| pair-mass std {cms['pair_mass']['std']:.5f}")
    print(f"ratio (cms/card): per-muon std {payload.get('width_ratio_std', float('nan')):.3f} | "
          f"pair-mass std {payload.get('pair_mass_width_ratio_std') or float('nan'):.3f}")
    print(f"json   : {output_dir / 'p1b_card_vs_cms.json'}")
    print(f"figure : {output_dir / 'fig13_card_vs_cms_response.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
