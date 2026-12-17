#!/usr/bin/env python
"""One figure for the three mass scales: J/psi, Upsilon(1S), Z.

Columns are the mass scales; rows are the three observables that carry the whole
argument:

1. **dimuon mass spectrum** - truth input, the pinned Delphes card, the OTUS
   decode, and the real CMS data. All normalised to unit area inside the window.
2. **per-muon conditional response** ``log(pT_reco / pT_truth)`` - the card (a
   known reference) against the model, plus the real CMS simulation where it
   exists (Z scale).
3. **pair-mass response** ``log(m_reco / m_truth)`` - same three curves.

Widths are quoted with the robust estimator (1.4826 x MAD), because on the real
simulation the plain std is dominated by mis-reconstruction tails; the plain std
is drawn thin for transparency.

Read-only: reads the paired packages, one checkpoint and the CMS caches.
"""

from __future__ import annotations

import argparse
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
    REPO_ROOT, Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon", Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402
from model_on_bench import decode_draws, log_ratio, stacked_mass  # noqa: E402
from paired_pilot_audit import mass_of  # noqa: E402
from plot_model_delphes_cms import load_cms_masses, normalised_hist  # noqa: E402

COLUMNS = {
    "jpsi": {"label": r"$J/\psi$", "window": (2.85, 3.35), "bins": 90},
    "upsilon1s": {"label": r"$\Upsilon(1S)$", "window": (9.25, 9.65), "bins": 90},
    "z": {"label": r"$Z$", "window": (70.0, 110.0), "bins": 90},
}


def robust_width(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 50:
        return float("nan"), float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values)))), float(np.std(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
                        / "best_RunHkneeStd_stage1_deterministic_warmup.pt")
    parser.add_argument("--package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--cms-package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "opendata" / "DYJetsToLL_pairs_1m.h5")
    parser.add_argument("--cms-cache", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "cms_masses_cache.npz")
    parser.add_argument("--events", type=int, default=4000)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--output", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "figures" / "fig14_three_scales.png")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, checkpoint, _config = load_frozen_model(args.checkpoint.expanduser().resolve(), device)
    multipliers = checkpoint.get("noise_multipliers") or {}
    core = float(multipliers.get("decoder_core", 1.0))
    tail = float(multipliers.get("decoder_tail", 1.0))
    cms_masses = load_cms_masses(Path(r"D:\otus_program_data\otus\data") / "Run2012BC_DoubleMuParked_Muons.root",
                                 args.cms_cache.expanduser().resolve(), log=lambda *_a: None)
    rng = np.random.default_rng(args.seed)

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 12.0))
    summary: list[str] = []

    with h5py.File(args.package.expanduser().resolve(), "r") as package:
        for column, (sample, spec) in enumerate(COLUMNS.items()):
            status = package[sample]["match_status"][:]
            keep = status == 0
            truth_all = package[sample]["truth"][:].astype(np.float64)[keep]
            card_all = package[sample]["reco"][:].astype(np.float64)[keep]
            if len(truth_all) > args.events:
                pick = rng.choice(len(truth_all), size=args.events, replace=False)
                truth, card = truth_all[pick], card_all[pick]
            else:
                truth, card = truth_all, card_all

            draws = decode_draws(model, truth, draws=args.draws, device=device, batch_size=4096,
                                 seed=args.seed, core=core, tail=tail)
            window = spec["window"]
            inside = lambda values: values[(values >= window[0]) & (values <= window[1])]  # noqa: E731

            # ---- row 1: mass spectra
            axis = axes[0, column]
            data_mass = inside(cms_masses)
            centres = None
            for label, values, colour, style, width in (
                ("truth input", inside(mass_of(truth)), "black", ":", 1.6),
                ("Delphes card", inside(mass_of(card)), "tab:blue", "--", 1.5),
                ("OTUS decode", inside(stacked_mass(draws).ravel()), "tab:red", "-", 1.5),
                ("CMS data", data_mass, "black", "-", 1.1),
            ):
                centres, density, _ = normalised_hist(values, window, spec["bins"])
                axis.step(centres, density, where="mid", color=colour, ls=style, lw=width,
                          label=f"{label} (N={values.size:,})")
            axis.set_yscale("log")
            axis.set_xlabel("dimuon invariant mass [GeV]")
            axis.set_ylabel("normalised density")
            axis.set_title(f"{spec['label']} - mass spectrum", fontsize=10)
            axis.grid(alpha=0.25)
            axis.legend(frameon=False, fontsize=7)

            # ---- row 2: per-muon response
            axis = axes[1, column]
            card_muon = log_ratio(card, truth).ravel()
            model_muon = log_ratio(draws, truth[None, ...]).ravel()
            card_mad, card_std = robust_width(card_muon)
            model_mad, model_std = robust_width(model_muon)
            edges = np.linspace(-0.6, 0.6, 121)
            axis.hist(card_muon, bins=edges, density=True, histtype="step", lw=1.6,
                      color="tab:blue",
                      label=f"card: std {card_std:.4f} / MAD {card_mad:.4f}")
            axis.hist(model_muon, bins=edges, density=True, histtype="step", lw=1.6,
                      color="tab:red",
                      label=f"OTUS: std {model_std:.4f} / MAD {model_mad:.4f}")
            bimodal = model_mad > model_std
            extra_note = ""
            if sample == "z" and args.cms_package.exists():
                with h5py.File(args.cms_package, "r") as cms:
                    group = cms["DYJetsToLL"]
                    mask = group["match_status"][:] == 0
                    cms_truth = group["truth"][:].astype(np.float64)[mask]
                    cms_reco = group["reco"][:].astype(np.float64)[mask]
                if len(cms_truth) > 40000:
                    take = rng.choice(len(cms_truth), size=40000, replace=False)
                    cms_truth, cms_reco = cms_truth[take], cms_reco[take]
                cms_muon = log_ratio(cms_reco, cms_truth).ravel()
                cms_mad, cms_std = robust_width(cms_muon)
                axis.hist(cms_muon, bins=edges, density=True, histtype="step", lw=1.6,
                          color="tab:green",
                          label=f"CMS sim: std {cms_std:.4f} / MAD {cms_mad:.4f}")
                extra_note = f", card/CMS {card_mad / cms_mad:.2f} (robust)"
                summary.append(f"Z: card/CMS per-muon {card_mad / cms_mad:.3f} (robust), "
                               f"model/card {model_std / card_std:.2f} (std)")
            axis.set_yscale("log")
            axis.set_xlabel(r"$\log(p_T^{reco}/p_T^{truth})$ per muon")
            axis.set_ylabel("density")
            axis.set_title(f"{spec['label']} - conditional response  "
                           f"(model/card = {model_std / card_std:.1f} std"
                           f"{', bimodal' if bimodal else ''}){extra_note}", fontsize=9)
            axis.grid(alpha=0.25)
            axis.legend(frameon=False, fontsize=7)
            summary.append(f"{sample}: card std {card_std:.4f} MAD {card_mad:.4f} | "
                           f"model std {model_std:.4f} MAD {model_mad:.4f} | "
                           f"std ratio {model_std / card_std:.2f}"
                           f"{' (bimodal: MAD > std)' if bimodal else ''}")

            # ---- row 3: pair-mass response
            axis = axes[2, column]
            card_pair = np.log(mass_of(card) / mass_of(truth))
            model_pair = np.log(stacked_mass(draws).ravel()
                                / np.repeat(mass_of(truth), args.draws))
            card_pair = card_pair[np.isfinite(card_pair)]
            model_pair = model_pair[np.isfinite(model_pair)]
            card_pair_mad, card_pair_std = robust_width(card_pair)
            model_pair_mad, model_pair_std = robust_width(model_pair)
            span = spec["window"][1] - spec["window"][0]
            edges3 = np.linspace(-0.6 * span / 100.0 - 0.05, 0.6 * span / 100.0 + 0.05, 101)
            axis.hist(card_pair, bins=edges3, density=True, histtype="step", lw=1.6,
                      color="tab:blue",
                      label=f"card: std {card_pair_std:.5f} / MAD {card_pair_mad:.5f}")
            axis.hist(model_pair, bins=edges3, density=True, histtype="step", lw=1.6,
                      color="tab:red",
                      label=f"OTUS: std {model_pair_std:.5f} / MAD {model_pair_mad:.5f}")
            if sample == "z" and args.cms_package.exists():
                cms_pair = np.log(mass_of(cms_reco) / mass_of(cms_truth))
                cms_pair = cms_pair[np.isfinite(cms_pair)]
                cms_pair_mad, cms_pair_std = robust_width(cms_pair)
                axis.hist(cms_pair, bins=edges3, density=True, histtype="step", lw=1.6,
                          color="tab:green",
                          label=f"CMS sim: std {cms_pair_std:.5f} / MAD {cms_pair_mad:.5f}")
            axis.set_yscale("log")
            axis.set_xlabel(r"$\log(m_{reco}/m_{truth})$ per pair")
            axis.set_ylabel("density")
            axis.set_title(f"{spec['label']} - pair-mass response  "
                           f"(model/card = {model_pair_std / card_pair_std:.1f} std)", fontsize=9)
            axis.grid(alpha=0.25)
            axis.legend(frameon=False, fontsize=7)
            summary.append(f"{sample}: pair-mass card std {card_pair_std:.5f} "
                           f"MAD {card_pair_mad:.5f} | model std {model_pair_std:.5f} "
                           f"MAD {model_pair_mad:.5f}")

    fig.suptitle("The three mass scales, three observables: the marginal spectra agree, "
                 "the conditional response does not", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"figure: {args.output}")
    for line in summary:
        print("  ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
