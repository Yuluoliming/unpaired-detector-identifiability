# -*- coding: utf-8 -*-
"""Figure of the kappa-statistic toys: figures/2026-12-03_kappa_statistic/toy_bias.png (probe; toys only)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_kappa_statistic")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
LABELS = ["frozen\n±150 MeV", "4", "3.5", "3", "2.5", "2", "1.5", "1.25", "1", "shape\nb = 1", "shape\nb free"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def band(ax, x, rows, color, label):
    """Median over the cells with the min-max range; the window family and the shape fits are not joined."""
    a = 1e3 * np.array(rows, float)
    with np.errstate(invalid="ignore"):
        med, lo, hi = np.nanmedian(a, 0), np.nanmin(a, 0), np.nanmax(a, 0)
    for sl in (slice(0, 9), slice(9, 11)):
        ax.fill_between(x[sl], lo[sl], hi[sl], color=color, alpha=0.12, lw=0)
        ax.plot(x[sl], med[sl], "-o", color=color, lw=2, ms=6, mec=SURF, mew=1.2, label=label if sl.start == 0 else None,
                solid_capstyle="round")
    return med


def main():
    t = json.load(open(os.path.join(HERE, "ks_toys.json"), encoding="utf-8"))
    cells = ["2", "3", "7", "8"]          # the four cells in which every window of the family exists
    x = np.concatenate([np.arange(9), [9.8, 10.8]])
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axs[0]
    ax.axhline(0, color=INK2, lw=0.6)
    mg = band(ax, x, [t["cells"][c]["worlds"]["gauss"]["bias"] for c in cells], BLUE, "symmetric tail (3%, Gaussian, σ = 120 MeV)")
    ml = band(ax, x, [t["cells"][c]["worlds"]["low"]["bias"] for c in cells], ORANGE, "one-sided tail (3%, exponential, 60 MeV)")
    ax.annotate("%.0f" % mg[0], (x[0], mg[0]), xytext=(10, 4), textcoords="offset points", va="bottom", color=INK2, fontsize=8.5)
    ax.annotate("%.0f" % mg[5], (x[5], mg[5]), xytext=(0, 9), textcoords="offset points", ha="center", color=INK2, fontsize=8.5)
    ax.annotate("%.0f" % mg[10], (x[10], mg[10]), xytext=(0, 9), textcoords="offset points", ha="center", color=INK2, fontsize=8.5)
    ax.set_title("Bias of κ when the pseudo-data carry a tail the model lacks", loc="left")
    ax.set_ylabel("fitted κ − true κ   (10⁻³; true κ = 0.09)")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax = axs[1]
    band(ax, x, [t["cells"][c]["worlds"]["none"]["sd"] for c in cells], INK2, None)
    ax.set_ylim(0, None)
    ax.set_title("Statistical spread of κ in one cell (no tail)", loc="left")
    ax.set_ylabel("standard deviation over 200 toys   (10⁻³)")
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS)
        ax.set_xlabel("half width of the window, in units of the cell's σ₆₈          binned shape")
        style(ax)
    fig.text(0.012, 0.012, "Lines: median over the four J/ψ cells with pair |η| < 1.2 (2, 3, 7, 8); bands: smallest to largest of the four.  Toys, not data.",
             color=INK2, fontsize=8)
    fig.tight_layout(w_pad=2.5, rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, "toy_bias.png"), dpi=150)
    print("wrote", os.path.join(OUT, "toy_bias.png"))


if __name__ == "__main__":
    main()
