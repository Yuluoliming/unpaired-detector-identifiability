# -*- coding: utf-8 -*-
"""Figure of step two in the closed world (probe; sandbox numbers).
usage: python -B plot_ns.py -> figures/2026-12-03_network_step2/closed_world.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_network_step2")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, BAND = "#2a78d6", "#eb6834", "#efeeea"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9.3, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
EDGES = -2.4 + 0.6 * np.arange(9)
CEN = 0.5 * (EDGES[:-1] + EDGES[1:])


def tidy(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main():
    w = json.load(open(os.path.join(HERE, "ns_world.json"), encoding="utf-8"))
    R = w["replicas"]
    seeds = [k for k in R if k != "no_noise"]
    fig = plt.figure(figsize=(17.4, 4.6))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.56, 1.12])
    axs = [fig.add_subplot(gs[0, i]) for i in (0, 1, 2, 4)]
    panels = (("a  Mass scale (phi-mean of E)", slice(0, 8), 1e3, "scale  [10$^{-3}$]", None),
              ("b  Stretch of the resolution, K", slice(16, 24), 1.0, "K", None),
              ("c  Energy loss, L", slice(24, 32), 1e3, "L  [MeV]", 3.0))
    for ax, (title, sl, f, ylab, prior) in zip(axs[:3], panels):
        S0 = R["no_noise"]
        tr = f * np.array(S0["truth"][sl])
        ax.step(EDGES, np.r_[tr, tr[-1]], where="post", color=INK, lw=1.3, ls=(0, (4, 3)), zorder=2)
        if prior:
            ax.axhspan(-prior, prior, color=BAND, zorder=0, lw=0)
            ax.text(-2.35, prior * 0.97, "band: the prior, +-3 MeV", fontsize=7.8, color=INK2, va="top")
        for j, n in enumerate(seeds):
            S = R[n]
            ax.errorbar(CEN + 0.11 * (j - 1), f * np.array(S["est"][sl]), yerr=f * np.array(S["sd"][sl]), fmt="o", ms=4.2, color=BLUE, mfc=SURF, mec=BLUE,
                        mew=1.2, lw=1.0, capsize=0, zorder=3)
        ax.plot(CEN, f * np.array(S0["est"][sl]), "D", ms=5.2, color=ORANGE, mec=SURF, mew=0.8, zorder=4)
        ax.set_xticks(EDGES)
        ax.set_xticklabels(["%.1f" % e for e in EDGES], fontsize=8)
        ax.set_xlabel("muon eta")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", color=INK)
        tidy(ax)
    axs[0].plot([], [], color=INK, lw=1.3, ls=(0, (4, 3)), label="truth (the layer at B)")
    axs[0].plot([], [], "D", ms=5.2, color=ORANGE, mec=SURF, label="found, no noise")
    axs[0].errorbar([], [], yerr=[], fmt="o", ms=4.2, color=BLUE, mfc=SURF, mec=BLUE, mew=1.2, label="found, three noise replicas\n(bar: posterior error)")
    lo_y, hi_y = axs[0].get_ylim()
    axs[0].set_ylim(lo_y, hi_y + 0.22 * (hi_y - lo_y))
    axs[0].legend(loc="upper center", frameon=False, fontsize=7.8, borderaxespad=0.2)

    ax = axs[3]
    S = R["no_noise"]
    rho = np.array(S["rho"])
    groups = (("scale (8 eta bins)", rho[0:8]), ("stretch K (8)", rho[16:24]), ("energy loss L (8)", rho[24:32]),
              ("charge-odd constant:\ndifference of neighbours (7)", rho[33:40]), ("charge-odd constant:\nplain average over eta", rho[32:33]))
    ys = np.arange(len(groups))[::-1].astype(float)
    ax.axvspan(1e-2, 0.316, color="#e7f0fb", zorder=0, lw=0)
    ax.axvspan(0.949, 1.3, color="#fbe9e1", zorder=0, lw=0)
    for y, (lab, v) in zip(ys, groups):
        ax.plot(v, np.full(v.size, y) + np.linspace(-0.16, 0.16, v.size) * (v.size > 1), "o", ms=5.2, color=BLUE, mec=SURF, mew=0.7, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([g[0] for g in groups], fontsize=8.3)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 1.3)
    ax.set_xticks([0.05, 0.1, 0.316, 0.949])
    ax.set_xticklabels(["0.05", "0.1", "0.316", "0.949"])
    ax.minorticks_off()
    ax.text(0.033, ys[0] + 0.62, "fixed by the rows", fontsize=7.8, color=INK2, va="bottom")
    ax.text(0.34, ys[0] + 0.62, "partly", fontsize=7.8, color=INK2, va="bottom")
    ax.text(1.25, ys[0] + 0.62, "prior", fontsize=7.8, color=INK2, va="bottom", ha="right")
    ax.annotate("posterior error = prior width of a constant\n(2.81 against 2.80 x 10$^{-4}$): the rows add nothing", xy=(rho[32], ys[-1]), xytext=(0.033, ys[-1] - 0.62), fontsize=7.6,
                color=INK2, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_ylim(-1.0, len(groups) - 0.1)
    ax.set_xlabel("posterior error / prior width")
    ax.set_title("d  What the rows fix (no phi dependence)", loc="left", color=INK)
    tidy(ax, "x")
    fig.suptitle("Step two of the network route in a closed world: scale, stretch and energy loss learnt from J/psi and Z rows, without the twelve-parameter layer.  Probe; sandbox numbers.",
                 x=0.012, ha="left", fontsize=10.0, color=INK, y=0.995)
    fig.subplots_adjust(left=0.043, right=0.992, top=0.86, bottom=0.13, wspace=0.30)
    fig.savefig(os.path.join(OUT, "closed_world.png"), dpi=165)
    print("wrote closed_world.png")


if __name__ == "__main__":
    main()
