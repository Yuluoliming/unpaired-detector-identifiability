#!/usr/bin/env python
"""Four-layer mass comparison: truth input, Delphes, OTUS decode, CMS data.

For each region the script puts the same four curves in one window:

* **truth input** - the generator-level prior the bench uses (post-FSR bare muons);
* **Delphes**     - the pinned low-mass card's response applied to that truth,
                    i.e. the *known* reference kernel of the P1a bench;
* **OTUS decode** - the trained model's response on the same truth events,
                    decoded ``--draws`` times per event;
* **CMS data**    - the real 2012 collision data (reduced DoubleMuParked skim),
                    selected with the project's own dimuon selection. It has **no
                    truth partner**, so it is a shape reference only.

Every curve is normalized to unit area inside the window, so the comparison is
of *shape*; absolute rates are not comparable and are not claimed. A ratio panel
against the data is drawn underneath each window.

Read-only: reads the paired package, a checkpoint and the CMS skim; writes PNGs
plus a small CMS-mass cache.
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
    REPO_ROOT,
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402
from model_on_bench import decode_draws, stacked_mass  # noqa: E402
from paired_pilot_audit import mass_of  # noqa: E402

REGIONS = {
    "jpsi": {"label": r"$J/\psi$", "window": (2.85, 3.35), "bins": 100},
    "z": {"label": r"$Z$", "window": (70.0, 110.0), "bins": 80},
    "upsilon1s": {"label": r"$\Upsilon(1S)$", "window": (9.25, 9.65), "bins": 80},
}
CMS_SELECTION = {"muon_pt_min": 2.0, "muon_abs_eta_max": 2.4,
                 "jpsi_mass_min": 2.5, "jpsi_mass_max": 120.0}


def mass8(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    energy = values[:, 3] + values[:, 7]
    momentum = values[:, :3] + values[:, 4:7]
    return np.sqrt(np.maximum(energy * energy - np.sum(momentum * momentum, axis=1), 0.0))


def load_cms_masses(root: Path, cache: Path, max_cached: int = 4_000_000, log=print) -> np.ndarray:
    """CMS dimuon masses from the reduced skim, subsampled before caching.

    The project's own selection yields tens of millions of opposite-sign pairs;
    a few million reproduce every histogram used here to well under the bin
    statistical error, and keep the cache at tens of megabytes instead of
    hundreds.
    """
    if cache.exists():
        payload = np.load(cache)
        masses = payload["masses"]
        total = int(payload["n_total"]) if "n_total" in payload else masses.size
        log(f"CMS masses from cache: {masses.size:,} of {total:,} pairs")
        return masses
    from cms_data import load_cms_muon_x_data  # noqa: PLC0415

    log(f"reading {root.name} with the project selection ...")
    vectors = load_cms_muon_x_data(root, CMS_SELECTION)
    masses = mass8(vectors)
    total = int(masses.size)
    if masses.size > max_cached:
        rng = np.random.default_rng(20261007)
        masses = np.sort(masses[rng.choice(masses.size, size=max_cached, replace=False)])
        log(f"subsampled {max_cached:,} of {total:,} pairs for the cache")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, masses=masses.astype(np.float32), n_total=np.int64(total))
    log(f"CMS dimuon pairs cached: {masses.size:,} (total {total:,}) -> {cache.name}")
    return masses


def normalised_hist(values: np.ndarray, window, bins: int):
    counts, edges = np.histogram(values, bins=bins, range=window)
    widths = np.diff(edges)
    area = counts.sum() * widths[0]
    density = counts / area if area > 0 else counts.astype(float)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return centres, density, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
                        / "best_RunHkneeStd_stage1_deterministic_warmup.pt")
    parser.add_argument("--package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--cms-root", type=Path,
                        default=Path(r"D:\otus_program_data\otus\data") / "Run2012BC_DoubleMuParked_Muons.root")
    parser.add_argument("--cms-cache", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "cms_masses_cache.npz")
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--events", type=int, default=4000)
    parser.add_argument("--output-dir", type=Path, default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "figures")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    model, checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    multipliers = checkpoint.get("noise_multipliers") or {}
    core = float(multipliers.get("decoder_core", 1.0))
    tail = float(multipliers.get("decoder_tail", 1.0))
    cms_masses = load_cms_masses(args.cms_root.expanduser().resolve(), args.cms_cache.expanduser().resolve())
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    with h5py.File(args.package.expanduser().resolve(), "r") as data:
        for region, spec in REGIONS.items():
            status = data[region]["match_status"][:]
            keep = status == 0
            truth_all = data[region]["truth"][:].astype(np.float64)[keep]
            delphes_all = data[region]["reco"][:].astype(np.float64)[keep]
            if len(truth_all) > args.events:
                pick = rng.choice(len(truth_all), size=args.events, replace=False)
                truth, delphes = truth_all[pick], delphes_all[pick]
            else:
                truth, delphes = truth_all, delphes_all

            draws = decode_draws(model, truth, draws=args.draws, device=device, batch_size=4096,
                                 seed=args.seed, core=core, tail=tail)
            mass_truth = mass_of(truth)
            mass_delphes = mass_of(delphes)
            mass_model = stacked_mass(draws).ravel()
            window = spec["window"]
            in_window = lambda values: values[(values >= window[0]) & (values <= window[1])]  # noqa: E731

            fig, axes = plt.subplots(2, 1, figsize=(8.6, 7.6), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
            data_mass = in_window(cms_masses)
            centres, data_density, _ = normalised_hist(data_mass, window, spec["bins"])
            layers = [
                ("truth input", in_window(mass_truth), "black", ":", 1.8),
                ("Delphes (card)", in_window(mass_delphes), "tab:blue", "--", 1.6),
                ("OTUS decode", in_window(mass_model), "tab:red", "-", 1.6),
                ("CMS data", data_mass, "black", "-", 1.2),
            ]
            for label, values, colour, style, width in layers:
                _, density, _ = normalised_hist(values, window, spec["bins"])
                axes[0].step(centres, density, where="mid", color=colour, ls=style, lw=width,
                             label=f"{label}  (N={values.size:,}, $\\sigma$={np.std(values):.4g} GeV)")
                ratio = np.divide(density, data_density, out=np.full_like(density, np.nan),
                                  where=data_density > 0)
                axes[1].step(centres, ratio, where="mid", color=colour, ls=style, lw=width)
            axes[0].set_yscale("log")
            axes[0].set_ylabel("normalised density (unit area)")
            axes[0].set_title(f"{spec['label']}: truth vs Delphes vs OTUS decode vs CMS data\n"
                              f"window {window[0]}-{window[1]} GeV, "
                              f"{args.events if len(truth_all) > args.events else len(truth_all)} truth events, "
                              f"{args.draws} decode draws each", fontsize=10)
            axes[0].legend(frameon=False, fontsize=8)
            axes[0].grid(alpha=0.25)
            axes[1].axhline(1.0, color="black", lw=0.8, ls=":")
            axes[1].set_ylabel("ratio to CMS data")
            axes[1].set_xlabel("dimuon invariant mass [GeV]")
            axes[1].set_ylim(0, 3)
            axes[1].grid(alpha=0.25)
            fig.tight_layout()
            path = args.output_dir / f"fig9_truth_delphes_otus_cms_{region}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            summary[region] = {
                "window": window,
                "n_truth": int(len(truth)),
                "n_model": int(mass_model.size),
                "n_delphes": int(mass_delphes.size),
                "n_cms_in_window": int(data_mass.size),
                "sigma_truth": float(np.std(in_window(mass_truth))),
                "sigma_delphes": float(np.std(in_window(mass_delphes))),
                "sigma_model": float(np.std(in_window(mass_model))),
                "sigma_cms": float(np.std(data_mass)),
                "figure": path.name,
            }
            print(f"{region}: truth sigma {summary[region]['sigma_truth']:.4g} | "
                  f"delphes {summary[region]['sigma_delphes']:.4g} | "
                  f"model {summary[region]['sigma_model']:.4g} | "
                  f"cms {summary[region]['sigma_cms']:.4g} GeV "
                  f"(N_cms {data_mass.size:,})")

    out = args.output_dir / "fig9_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"summary: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
