# -*- coding: utf-8 -*-
"""Figure for the FITREV kit: the twelve errors with the prior counted twice and once, and where each
parameter's information comes from (diagonal shares of J^T J at the start point, prior counted twice).

usage: python -B plot_prior_copies.py   (writes figures/2026-12-02_fitrev1_kit/prior_copies.png)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-02_fitrev1_kit")
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"


def main():
    os.makedirs(OUT, exist_ok=True)
    s = json.load(open(os.path.join(HERE, "reference.json"), encoding="utf-8"))
    info = json.load(open(os.path.join(HERE, "information_by_row.json"), encoding="utf-8"))
    names = list(info["share"].keys())
    v = s["P1_vs_P2"]
    r2, r1 = np.array(v["sigma_over_prior_P2"]), np.array(v["sigma_over_prior_P1"])
    y = np.arange(12)[::-1]
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS,
                         "xtick.color": MUTED, "ytick.color": INK2, "text.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.6), facecolor=SURFACE, gridspec_kw={"wspace": 0.30})
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_ylim(-0.7, 11.7)

    # (a) sigma / prior, prior counted twice and once
    for line, lab in ((0.316, "0.316  set by the data below"), (0.949, "0.949  back to the prior above")):
        a.axvline(line, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        a.text(line, 11.95, lab, ha="center", va="bottom", fontsize=8.5, color=INK2)
    a.hlines(y, r2, r1, color=AXIS, lw=2, zorder=2)
    a.scatter(r2, y, s=64, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3, label="prior rows in both blocks (as run)")
    a.scatter(r1, y, s=64, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3, label="prior rows once (frozen text 6.3)")
    for i in range(12):
        a.text(max(r1[i], r2[i]) + 0.025, y[i], "%.3f → %.3f" % (r2[i], r1[i]), va="center", fontsize=8.5, color=INK2)
    a.set_xlim(0, 1.22)
    a.set_xlabel("error / prior width", color=INK2)
    a.xaxis.grid(True, color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=8.5,
             handletextpad=0.2, columnspacing=1.2)
    a.set_title("Counting the prior once: both eps return to the prior", loc="left", fontsize=11, pad=46)

    # (b) where the information comes from
    kinds = info["kinds"]
    sh = np.array([info["share"][n] for n in names])
    idx = {k: i for i, k in enumerate(kinds)}
    groups = [("Z variance", [idx["Z var"]], BLUE, "#ffffff"), ("J/ψ variance", [idx["J var"]], ORANGE, "#ffffff"),
              ("Z mean", [idx["Z mean"]], AQUA, "#ffffff"), ("J/ψ mean", [idx["J mean"]], YELLOW, INK),
              ("charge (Z + J/ψ)", [idx["Z charge"], idx["J charge"]], MAGENTA, "#ffffff"),
              ("count and control", [idx["Z count"], idx["J count"], idx["Z control"], idx["J control"]], GREEN, "#ffffff"),
              ("prior", [idx["prior"]], MUTED, "#ffffff")]
    left = np.zeros(12)
    for lab, cols, colr, ink in groups:
        w = sh[:, cols].sum(axis=1)
        b.barh(y, w, left=left, height=0.62, color=colr, edgecolor=SURFACE, linewidth=2, label=lab)
        for i in range(12):
            if w[i] >= 0.12:
                b.text(left[i] + w[i] / 2, y[i], "%.0f%%" % (100 * w[i]), ha="center", va="center", fontsize=8, color=ink)
        left += w
    b.set_xlim(0, 1)
    b.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    b.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    b.set_xlabel("share of the parameter's information (diagonal of JᵀJ)", color=INK2)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False, fontsize=8.5,
             handlelength=1.1, columnspacing=1.0, handletextpad=0.4)
    b.set_title("c and s are constrained by the Z variance rows", loc="left", fontsize=11, pad=46)
    fig.text(0.01, 0.005, "probe 2026-12-02_fitrev1_kit; data-stage joint fit, two-pass denominators, tolerance 1e-4; "
             "not reviewed by a second session", fontsize=8, color=MUTED)
    fig.savefig(os.path.join(OUT, "prior_copies.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")
    print("wrote", os.path.join(OUT, "prior_copies.png"))


if __name__ == "__main__":
    main()
