"""Project-wide plot style. Single source of truth for every figure.

Reference look: the OTUS paper notebooks (Desktop/otus_program/legacy/otus/PaperPlots, arXiv:2101.08944)
-- large fonts, no chart junk, a ratio panel under every data/model comparison,
step histograms rather than filled bars.

Conventions enforced here
  * one palette, one font family, one set of spine/ticks rules
  * every comparison figure is TWO panels sharing the x axis, height ratio 3.4:1
  * ratio panels always carry a grey dashed line at 1 and a chi2/ndf label
  * figures are saved as both PNG (400 dpi, for review) and PDF (vector, for the paper)

Usage
    from plots.style import apply_style, ratio_panels, savefig, C
    apply_style()
    fig, (ax, axr) = ratio_panels()
    ...
    savefig(fig, "ratio_data_simulator_jpsi_mass")
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

ROOT = Path(__file__).resolve().parents[2]
FIGDIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures"

# ---------------------------------------------------------------- palette
C = {
    "data": "#1a1a1a",          # measured / ground truth
    "model": "#1f77b4",         # simulator / model
    "model_alt": "#d62728",     # second model or a held-out region
    "third": "#2ca02c",         # third series
    "bg": "#9e9e9e",            # fitted background / reference bands
    "fit": "#ff7f0e",           # analytic fit
    "band": "#bfbfbf",          # tolerance band
    "ink": "#333333",
    "muted": "#666666",
}
LS = {"data": "-", "model": "--", "model_alt": "-.", "fit": ":"}
LABEL = {
    "data": "Data",
    "sim": "Simulator",
    "heldout": "held out",
}

DPI_PNG = 400
FIGSIZE_RATIO = (5.0, 6.6)      # two-panel comparison
FIGSIZE_SINGLE = (5.0, 3.9)     # single panel
FIGSIZE_WIDE = (7.2, 4.2)


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "0.8",
        "axes.linewidth": 1.0,
        "axes.edgecolor": C["ink"],
        "axes.labelcolor": C["ink"],
        "axes.titleweight": "normal",
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "xtick.minor.size": 2.5,
        "ytick.minor.size": 2.5,
        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "figure.dpi": 120,
    })


def ratio_panels(figsize=None, height_ratios=(3.4, 1.0), ylim=(0.4, 1.6),
                 yticks=(0.6, 0.8, 1.0, 1.2, 1.4)):
    """Two panels sharing x: main on top, ratio underneath."""
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=figsize or FIGSIZE_RATIO, sharex=True,
        gridspec_kw=dict(height_ratios=list(height_ratios), hspace=0.06))
    axr.axhline(1.0, ls="--", lw=1.1, color=C["bg"], zorder=1)
    axr.set_ylim(*ylim)
    axr.set_yticks(list(yticks))
    axr.set_ylabel("ratio", fontsize=12)
    for a in (ax, axr):
        a.xaxis.set_minor_locator(AutoMinorLocator())
        a.yaxis.set_minor_locator(AutoMinorLocator())
    return fig, (ax, axr)


def step(ax, counts, edges, key="data", label=None, **kw):
    """Step histogram with the project palette."""
    ax.stairs(counts, edges, color=C[key], ls=LS.get(key, "-"), lw=1.9,
              label=label if label is not None else LABEL.get(key, key), **kw)


def chi2_label(axr, chi2, ndf, extra=""):
    txt = f"$\\chi^2$/ndf = {chi2/ndf:.2f}{extra}"
    axr.text(0.03, 0.07, txt, transform=axr.transAxes, fontsize=9.5,
             va="bottom", color=C["ink"])


def note(ax, text, where="br"):
    xy = {"br": (0.97, 0.07, "right", "bottom"),
          "bl": (0.03, 0.07, "left", "bottom"),
          "tl": (0.03, 0.95, "left", "top"),
          "tr": (0.97, 0.95, "right", "top")}[where]
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, fontsize=8.5,
            ha=xy[2], va=xy[3], style="italic", color=C["muted"])


def savefig(fig, name: str, subdir: str = "") -> list[Path]:
    """Save PNG (review) and PDF (paper) with identical content."""
    out = FIGDIR / subdir if subdir else FIGDIR
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    png = out / f"{name}.png"
    fig.savefig(png, dpi=DPI_PNG)
    paths.append(png)
    pdf = out / f"{name}.pdf"
    fig.savefig(pdf)
    paths.append(pdf)
    plt.close(fig)
    return paths
