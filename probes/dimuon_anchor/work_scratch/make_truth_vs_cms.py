"""Truth versus CMS: mass is delta-like, kinematics are not.

Delivered v26 truth: each CMS pair is boosted to its rest frame, rescaled to
the PDG mass, and boosted back.  Its mass is a delta at m_PDG by construction
(regression guard 3.4e-9 GeV); its kinematics are the CMS kinematics.

Pythia Onia prior: a different truth source used by the v29_prior arm.  Its
mass is narrow (sigma_m = 0.16 / 0.56 / 0.09 MeV), far below the detector
resolution, but its pair-pT spectrum is 4-13x lower than data; v29_prior
reweights it to data in pair pT.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fit_anchors_v2 import HISTS, load_kinematics  # noqa: E402
from ml.fastsim import pair_observables  # noqa: E402
from otus_core import RESONANCES, kin_from_muons, rebuild_at_mass_4vec  # noqa: E402
from plots.style import C, apply_style  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"
ZP = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
NMAX = 200_000
REGIONS = [("jpsi", r"$J/\psi$"), ("psi2s", r"$\psi(2S)$"),
           ("ups1s", r"$\Upsilon(1S)$")]


def main() -> int:
    apply_style()
    rng = np.random.default_rng(7)
    z = np.load(ZP)
    report = {}
    fig = plt.figure(figsize=(13.2, 7.2))
    gs = GridSpec(2, 3, figure=fig, hspace=0.30, wspace=0.35)

    for icol, (reg, tex) in enumerate(REGIONS):
        m0 = RESONANCES[reg].mass
        edges = np.load(HISTS)[f"m_edges_{reg}"]
        kin = load_kinematics(float(edges[0]), float(edges[-1]))
        n = len(kin["pt1"])
        take = rng.choice(n, size=min(NMAX, n), replace=False)
        obs = pair_observables(kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
                               kin["pt2"][take], kin["eta2"][take], kin["phi2"][take])
        mu1, mu2 = rebuild_at_mass_4vec(
            kin["pt1"][take], kin["eta1"][take], kin["phi1"][take],
            kin["pt2"][take], kin["eta2"][take], kin["phi2"][take], m0)
        k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
        tru = pair_observables(k1["pt"], k1["eta"], k1["phi"],
                               k2["pt"], k2["eta"], k2["phi"])
        pm = z[f"{reg}__m"].astype(np.float64)
        pp = z[f"{reg}__pt"].astype(np.float64)
        sig_prior = float(pm.std() * 1000.0)
        report[reg] = {
            "mass_PDG_GeV": float(m0),
            "n_cms_sampled": int(take.size),
            "data_median_pair_pt_GeV": float(np.median(obs["pt"])),
            "data_derived_truth_median_pair_pt_GeV": float(np.median(tru["pt"])),
            "pythia_prior_median_pair_pt_GeV": float(np.median(pp)),
            "pythia_prior_sigma_mass_MeV": sig_prior,
            "pythia_prior_full_mass_range_MeV": float((pm.max() - pm.min()) * 1000.0),
            "truth_mass_min_GeV": float(tru["m"].min()),
            "truth_mass_max_GeV": float(tru["m"].max()),
            "truth_mass_std_MeV": float(tru["m"].std() * 1000.0),
            "truth_over_data_median_pair_pt": float(np.median(tru["pt"] / obs["pt"])),
            "prior_over_data_median_pair_pt": float(np.median(pp) / np.median(obs["pt"])),
        }

        # top: reconstructed CMS mass; truth-level mass is a line at zero
        ax = fig.add_subplot(gs[0, icol])
        me = np.linspace(-100.0, 100.0, 81)
        hd, _ = np.histogram((obs["m"] - m0) * 1000.0, bins=me)
        ax.stairs(hd / hd.sum(), me, color=C["data"], lw=1.7)
        ax.axvline(0.0, color=C["bg"], lw=2.0, ls="--")
        ax.axvspan(-sig_prior, sig_prior, color=C["fit"], alpha=0.30)
        ax.set_xlim(-100, 100)
        ax.set_xlabel(r"$m_{\mu\mu}-m_{\rm PDG}$ [MeV]", fontsize=11)
        ax.set_ylabel("normalised / 2.5 MeV", fontsize=10.5)
        ax.set_title(tex, fontsize=12.5)

        # bottom: pair pT is where the truth sources differ
        ax2 = fig.add_subplot(gs[1, icol])
        pe = np.logspace(np.log10(0.15), np.log10(120.0), 46)
        hd, _ = np.histogram(obs["pt"], bins=pe)
        ht, _ = np.histogram(tru["pt"], bins=pe)
        hp, _ = np.histogram(pp, bins=pe)
        ax2.stairs(hd / hd.sum(), pe, color=C["data"], lw=1.7)
        ax2.stairs(ht / ht.sum(), pe, color=C["model"], lw=1.7, ls="--")
        ax2.stairs(hp / hp.sum(), pe, color=C["fit"], lw=1.7, ls=":")
        ax2.set_xscale("log")
        ax2.set_xlabel(r"pair $p_T$ [GeV]", fontsize=11)
        ax2.set_ylabel("normalised / log bin", fontsize=10.5)
        ax2.set_title("kinematics, not mass", fontsize=10.5)

    handles = [
        Line2D([0], [0], color=C["data"], lw=1.8, label="CMS data"),
        Line2D([0], [0], color=C["bg"], lw=2.0, ls="--",
               label=r"data-derived truth: $\delta$ at PDG"),
        Line2D([0], [0], color=C["model"], lw=2.0, ls="--",
               label="data-derived truth (v26)"),
        Line2D([0], [0], color=C["fit"], lw=1.8, ls=":",
               label="Pythia Onia prior"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=4, fontsize=8.2, frameon=False)
    fig.suptitle(r"Truth vs CMS: the data-derived truth is $\delta$-like in mass, not in kinematics",
                 fontsize=13.5, y=0.99)
    fig.subplots_adjust(top=0.87, bottom=0.15)
    fig.text(0.5, 0.008,
             "Pythia Onia mass width is 0.16/0.56/0.09 MeV, below the 2.5 MeV bin; the shaded band is invisible here.\n"
             "Truth-level mass is not directly comparable with the reconstructed CMS peak: the response is the missing step.\n"
             r"The v29_prior arm reweights the Pythia prior to data in pair $p_T$ (4-13x).",
             ha="center", va="bottom", fontsize=7.8, color=C["muted"], linespacing=1.45)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "truth_vs_cms.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT / "truth_vs_cms.pdf", bbox_inches="tight")
    plt.close(fig)
    (OUT / "truth_vs_cms.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", OUT / "truth_vs_cms.png")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
