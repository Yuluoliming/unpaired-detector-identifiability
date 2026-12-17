"""CMS data versus the generated prior, for all four resonances.

What this figure is for
    It shows, side by side, the observed dimuon mass spectrum and the generator
    prior that is supposed to describe it. The gap between the two IS the thing
    the response model has to supply, so this is the most direct picture of what
    the whole method is trying to recover.

Provenance of each prior (this matters and is printed on the figure):
    J/psi, psi(2S), Upsilon(1S), Upsilon(2S) : Pythia 8.318 Onia:all(3S1)
        -- Pythia only. MG5 has no quarkonium matrix element, so there is no
           Madgraph contribution for these (documented in docs/mc/).
    Z : Madgraph5_aMC@NLO 3.5.8 matrix element showered by Pythia 8.318
        -- this one IS an MG5+Pythia chain.

Run:  python code/plots/fig_data_vs_prior.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from plots.style import C, apply_style  # noqa: E402

ZP = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"

# region -> (window, n_bins, prior provenance label)
PANELS = {
    "jpsi":   ((3.00, 3.20), 80, "Pythia $Onia$ (no MG5)"),
    "psi2s":  ((3.58, 3.80), 80, "Pythia $Onia$ (no MG5)"),
    "ups1s":  ((9.32, 9.60), 70, "Pythia $Onia$ (no MG5)"),
    "z":      ((80.0, 100.0), 80, "MG5 + Pythia"),
}
TITLE = {"jpsi": r"$J/\psi$", "psi2s": r"$\psi(2S)$",
         "ups1s": r"$\Upsilon(1S)$", "z": r"$Z$"}


def main() -> int:
    apply_style()
    prior = np.load(ZP)
    fig = plt.figure(figsize=(10.0, 7.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.24)
    report = {}
    for idx, (reg, ((lo, hi), nb, prov)) in enumerate(PANELS.items()):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        edges = np.linspace(lo, hi, nb + 1)
        ctr = 0.5 * (edges[:-1] + edges[1:])

        d = load_window(lo, hi, cap=3_000_000)
        hd, _ = np.histogram(d["m"], bins=edges)
        hd = hd.astype(float)

        key = f"{reg}__m"
        if key not in prior.files:
            ax.text(0.5, 0.5, f"no prior for {reg}", ha="center",
                    transform=ax.transAxes)
            continue
        pm = prior[key]
        inwin = pm[(pm >= lo) & (pm <= hi)]
        hs, _ = np.histogram(inwin, bins=edges)
        hs = hs.astype(float)

        # normalise both to unit area so the SHAPES can be compared; the yield
        # comparison is a separate question and is not what this figure is about
        nd, ns = hd.sum(), hs.sum()
        yd = hd / nd if nd else hd
        ys = hs / ns if ns else hs

        ax.stairs(yd, edges, color="black", lw=1.6, label="CMS data")
        ax.stairs(ys, edges, color=C["model"], lw=1.8, ls="--",
                  label=f"prior: {prov}")
        m0 = RESONANCES[reg].mass
        ax.axvline(m0, ls=":", lw=0.9, color="grey")
        ax.set_title(TITLE[reg], fontsize=12)
        ax.set_xlabel(r"$M_{\mu\mu}$ [GeV/$c^2$]", fontsize=10)
        ax.set_ylabel("normalised / bin", fontsize=10)
        ax.grid(False)
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)

        md = float(np.median(d["m"])) if d["m"].size else float("nan")
        mp = float(np.median(inwin)) if inwin.size else float("nan")
        report[reg] = {"median_data_GeV": md, "median_prior_GeV": mp,
                       "shift_pct": (mp / m0 - 1) * 100 if np.isfinite(mp) else None,
                       "n_data": int(nd), "n_prior_in_window": int(ns),
                       "prior_provenance": prov}
        ax.text(0.03, 0.06,
                f"data med {md:.4f}\nprior med {mp:.4f}\n"
                f"prior shift {report[reg]['shift_pct']:+.3f}%",
                transform=ax.transAxes, fontsize=7.5, va="bottom",
                family="monospace")

    fig.suptitle("CMS dimuon data versus the generated prior (mass, normalised)",
                 fontsize=12)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "data_vs_prior_four_resonances.png", dpi=400,
                bbox_inches="tight")
    fig.savefig(OUT / "data_vs_prior_four_resonances.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "data_vs_prior_four_resonances.png")
    for k, v in report.items():
        print(f"  {k:6s} n_data={v['n_data']:>9,} n_prior={v['n_prior_in_window']:>8,}"
              f"  prior shift {v['shift_pct']:+.3f}%")
    import json
    (OUT / "data_vs_prior.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
