import pathlib
# 1) add the Z anchor window so build_region works for it
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
s = p.read_text(encoding="utf-8")
s = s.replace('ANCHOR_FIT_WINDOW = {"jpsi": (2.60, 3.55), "psi2s": (3.50, 4.05),\n                     "ups1s": (9.10, 9.86)}',
'ANCHOR_FIT_WINDOW = {"jpsi": (2.60, 3.55), "psi2s": (3.50, 4.05),\n                     "ups1s": (9.10, 9.86),\n                     # Z window for the mass-response figure only; the Z is NOT\n                     # an anchor (its width mixes in QED FSR), see the paper.\n                     "z": (70.0, 112.0)}')
p.write_text(s, encoding="utf-8", newline="\n")

# 2) rebuild the figure on the observed-kinematics truth (the validated route)
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
q.write_text('''"""Mass-response figure for J/psi, Z and Upsilon(1S) in one layout.

Same machinery as the per-region paper figures (`build_region`): the truth
kinematics come from the OBSERVED pairs boosted to the PDG mass, which folds the
trigger acceptance in. That matters: applying the response to the generator
prior instead (soft kinematics, median pair pT ~2 GeV against 26 GeV in data)
produces a visibly wider mass peak, because the resolution depends on pT. This
figure therefore shows the response closure, not the generator comparison.

    top    raw data (black) vs simulator signal + fitted background (blue)
    bottom ratio with error bars

Run:  python code/plots/fig_mass_response.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from ml.fastsim import FastSimulator  # noqa: E402
from plots.paper_plots import (ANCHOR_FIT_WINDOW, HISTS,  # noqa: E402
                               build_region, fit_data_background)

CKPT = ROOT / "results" / "ml" / "neural_response_v7.pt"
OUT = ROOT / "results" / "figures" / "paper"
C_DATA, C_SIM = "black", "#00BFFF"
REGIONS = ("jpsi", "z", "ups1s")
LABEL = {"jpsi": r"$J/\\psi$   trained", "z": r"$Z$   trained",
         "ups1s": r"$\\Upsilon(1S)$   HELD OUT"}


def one_panel(ax, axr, sim, region, n_bins=50):
    m0 = RESONANCES_MASS[region]
    lo, hi = ANCHOR_FIT_WINDOW[region]
    d, s = build_region(sim, region, 200_000, seed=3000)
    edges = np.linspace(lo, hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd, _ = np.histogram(d["m"], bins=edges)
    hd = hd.astype(float)
    fb = fit_data_background(hd, centers, lo, hi)
    if fb is None:
        return None
    bkg, popt = fb
    in_win = (centers >= lo) & (centers <= hi)
    sig_data = float((hd - np.asarray(bkg, dtype=float))[in_win].sum())
    hp, _ = np.histogram(s["m"], bins=edges)
    hp = hp.astype(float)
    sig_sim = float(hp[in_win].sum())
    scale = max(sig_data, 1.0) / max(sig_sim, 1.0)
    total = hp * scale + np.asarray(bkg, dtype=float)

    ax.stairs(hd, edges, color=C_DATA, lw=1.9, label="Data")
    ax.stairs(total, edges, color=C_SIM, lw=1.9, ls="--",
              label="Simulator + fitted bkg")
    ax.axvline(m0, ls=":", lw=1.0, color="grey")
    ax.set_title(LABEL[region], fontsize=10)
    ax.grid(False)
    ax.set_ylabel("" if ax.get_subplotspec().colspan.start else "counts / bin",
                  fontsize=10)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hd > 0, total / np.maximum(hd, 1e-12), np.nan)
        err = ratio * np.sqrt(1.0 / np.maximum(total, 1.0) + 1.0 / np.maximum(hd, 1.0))
    axr.axhline(1.0, ls="--", lw=1.0, color="grey")
    axr.errorbar(centers, ratio, yerr=err, fmt="o", ms=3.0, lw=1.0,
                 color=C_SIM, capsize=0)
    axr.set_ylim(0.4, 1.6)
    axr.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axr.grid(False)
    ok = np.isfinite(ratio)
    med = float(np.nanmedian(ratio[ok]))
    cd = np.cumsum(hd) / max(hd.sum(), 1.0)
    ct = np.cumsum(total) / max(total.sum(), 1.0)
    ks = float(np.max(np.abs(cd - ct)))
    axr.text(0.03, 0.06, f"median {med:.3f}   KS {ks:.3f}",
             transform=axr.transAxes, fontsize=8.5, va="bottom")
    return {"region": region, "median_ratio": med, "ks": ks}


RESONANCES_MASS = {"jpsi": 3.0969, "z": 91.1876, "ups1s": 9.4603}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    fig = plt.figure(figsize=(11.0, 5.0))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[2.7, 1.0], hspace=0.08,
                  wspace=0.24)
    report = {}
    for i, reg in enumerate(REGIONS):
        ax = fig.add_subplot(gs[0, i])
        axr = fig.add_subplot(gs[1, i], sharex=ax)
        st = one_panel(ax, axr, sim, reg)
        report[reg] = st
        ax.tick_params(labelbottom=False)
        axr.set_xlabel(r"$M_{\\mu\\mu}$ [GeV/$c^2$]", fontsize=11)
        if i == 0:
            axr.set_ylabel("sim+bkg / data", fontsize=10)
            ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    out = OUT / "mass_response_three_regions.png"
    fig.savefig(out, dpi=400, bbox_inches="tight")
    fig.savefig(OUT / "mass_response_three_regions.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    for r, v in report.items():
        if v:
            print(f"  {r:7s} median {v['median_ratio']:.3f}  KS {v['ks']:.3f}")
    (OUT / "mass_response_index.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
''', encoding="utf-8", newline="\n")
print("rewired to build_region")
