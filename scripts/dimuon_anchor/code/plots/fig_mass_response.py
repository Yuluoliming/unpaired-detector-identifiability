"""Mass-response figure for J/psi, psi(2S) and Upsilon(1S) in one layout.

The Z is deliberately absent. Its quadratic background absorbs 2.66e6 of the
3.02e6 events in the window, so a fitted background cannot separate signal from
background and any "simulator + fitted bkg" curve for the Z is an artefact of
that fit, not a test. The Z is excluded from the anchor table for exactly the
same reason; its dedicated figure is the free-gamma vs fixed-gamma comparison.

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
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.encoder_pair import dimuon_mass  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from plots.style import C  # noqa: E402
from plots.paper_plots import (ANCHOR_FIT_WINDOW, HISTS,  # noqa: E402
                               build_region, fit_data_background)

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v10_fixedboost.pt"
# corrected reconstruction (S6); v7 predates the inverse-boost fix
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"
C_DATA, C_SIM = "black", "#00BFFF"
REGIONS = ("jpsi", "psi2s", "ups1s", "z")
LABEL = {"jpsi": r"$J/\psi$   trained", "psi2s": r"$\psi(2S)$   HELD OUT",
         "ups1s": r"$\Upsilon(1S)$   HELD OUT",
         "z": r"$Z$   no ratio panel (see note)"}


def one_panel(ax, axr, sim, region, n_bins=50, truth="data"):
    """truth="data"  : observed pairs boosted to the PDG mass (acceptance folded in)
       truth="prior" : generator prior (used for Z, whose width contains QED FSR
                       and the Breit-Wigner; boosting observed pairs to the PDG
                       mass would erase both and bias the comparison)"""
    m0 = RESONANCES_MASS[region]
    lo, hi = ANCHOR_FIT_WINDOW[region]
    if truth == "data":
        d, s = build_region(sim, region, 200_000, seed=3000)
    else:
        d = load_window(lo, hi, cap=4_000_000)
        zp = load_prior(region)
        r = sim.dimuon(zp["pt1"], zp["eta1"], zp["phi1"], zp["q1"],
                       zp["pt2"], zp["eta2"], zp["phi2"], zp["q2"])
        s = {"m": dimuon_mass(r["pt1"], r["eta1"], r["phi1"],
                              r["pt2"], r["eta2"], r["phi2"])}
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
    return {"region": region, "median_ratio": med, "ks": ks, "truth": truth}


RESONANCES_MASS = {"jpsi": 3.0969, "psi2s": 3.6861, "ups1s": 9.4603,
                   "z": 91.1876}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    fig = plt.figure(figsize=(14.4, 5.0))
    gs = GridSpec(2, len(REGIONS), figure=fig, height_ratios=[2.7, 1.0],
                  hspace=0.08, wspace=0.30)
    report = {}
    for i, reg in enumerate(REGIONS):
        ax = fig.add_subplot(gs[0, i])
        axr = fig.add_subplot(gs[1, i], sharex=ax)
        if reg == "z":
            st = one_panel(ax, axr, sim, reg, truth="prior")
        else:
            st = one_panel(ax, axr, sim, reg, truth="data")
        report[reg] = st
        ax.tick_params(labelbottom=False)
        axr.set_xlabel(r"$M_{\mu\mu}$ [GeV/$c^2$]", fontsize=11)
        if i == 0:
            axr.set_ylabel("sim+bkg / data", fontsize=10)
            ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    # No ratio panel for the Z: the Drell-Yan continuum template available here is
    # not good enough (LO, chi2/ndf in the hundreds), so a ratio would measure the
    # template rather than the response.
    axz = fig.axes[1 + 2 * (len(REGIONS) - 1)]
    axz.clear()
    axz.set_yticks([]); axz.set_xticks([])
    axz.set_xlabel("")
    axz.text(0.5, 0.62, "no ratio panel", transform=axz.transAxes,
             ha="center", va="center", fontsize=9, weight="bold", clip_on=True)
    axz.text(0.5, 0.30,
             "no continuum template of\n"
             "sufficient quality for a\n"
             "ratio panel here",
             transform=axz.transAxes, ha="center", va="center",
             fontsize=7.0, style="italic", color=C["muted"],
             linespacing=1.35, clip_on=True)
    out = OUT / "mass_response_three_regions.png"
    fig.savefig(out, dpi=400, bbox_inches="tight")
    fig.savefig(OUT / "mass_response_three_regions.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    for r, v in report.items():
        if v:
            print(f"  {r:7s} [{v['truth']:5s}] median {v['median_ratio']:.3f}  KS {v['ks']:.3f}")
    (OUT / "mass_response_index.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
