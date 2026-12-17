# -*- coding: utf-8 -*-
"""Figure of the kappa scan on data: figures/2026-12-03_kappa_statistic/data_scan.png (probe; not to be quoted)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_kappa_statistic")
SURF, INK, INK2, GRID, BLUE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
WHERE = {2: "|η| < 0.6, pT 8–15", 3: "|η| < 0.6, pT 15–40", 7: "|η| 0.6–1.2, pT 8–15", 8: "|η| 0.6–1.2, pT 15–40",
         12: "|η| 1.2–1.8, pT 8–15", 13: "|η| 1.2–1.8, pT 15–40", 17: "|η| 1.8–2.4, pT 8–15", 18: "|η| 1.8–2.4, pT 15–40"}


def main():
    t = json.load(open(os.path.join(HERE, "ks_scan.json"), encoding="utf-8"))
    fig, axs = plt.subplots(2, 4, figsize=(13.2, 6.6), sharey=True)
    for ax, c in zip(axs.flat, CELLS):
        rows = [r for r in t["cells"][str(c)]["rows"] if np.isfinite(r["kappa"])]
        x = np.array([r["n_sigma"] for r in rows])
        y = np.array([r["kappa"] for r in rows])
        e = np.array([r["sigma"] for r in rows])
        ax.errorbar(x[1:], y[1:], yerr=e[1:], fmt="-o", color=BLUE, lw=2, ms=6, mfc=SURF, mec=BLUE, mew=1.5, elinewidth=1.2, zorder=3)
        ax.plot(x[:2], y[:2], "-", color=BLUE, lw=2, zorder=2)
        ax.errorbar(x[:1], y[:1], yerr=e[:1], fmt="s", color=BLUE, ms=7, mfc=SURF, mec=BLUE, mew=1.5, elinewidth=1.2, zorder=3)
        main = next(r for r in rows if r["name"] == "n2.00")
        ax.plot([main["n_sigma"]], [main["kappa"]], "o", ms=8, color=BLUE, mec=SURF, mew=1.2, zorder=4)
        flag = t["summary"][str(c)]["flag_2_vs_1p5"]
        ax.set_title("cell %d   %s" % (c, WHERE[c]), loc="left", fontsize=9)
        ax.text(0.04, 0.96, "2 σ₆₈: %.3f ± %.3f\nfrozen: %.3f ± %.3f\nκ(2) − κ(1.5): %.1f spreads%s"
                % (main["kappa"], main["sigma"], rows[0]["kappa"], rows[0]["sigma"], flag, "\nmoves with the window" if flag > 3 else ""),
                transform=ax.transAxes, va="top", fontsize=8, color=INK2, linespacing=1.35)
        ax.set_xlim(0.7, 6.8)
        ax.set_ylim(0.04, 0.27)
        ax.set_xticks([1, 2, 3, 4, 5, 6])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    for ax in axs[1]:
        ax.set_xlabel("window half width (σ₆₈ of the cell)")
    for ax in axs[:, 0]:
        ax.set_ylabel("κ that matches the window's variance")
    fig.text(0.012, 0.012, "Filled point: the main window (2 σ₆₈). Square: the frozen window (±150 MeV). Errors: statistical and the background scale. Spreads: of that difference in toys without a tail. Cells by the pair's mean |η| and mean pT (GeV).",
             color=INK2, fontsize=8)
    fig.tight_layout(w_pad=1.2, h_pad=1.8, rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, "data_scan.png"), dpi=150)
    print("wrote", os.path.join(OUT, "data_scan.png"))


if __name__ == "__main__":
    main()
