# -*- coding: utf-8 -*-
"""Figure for runs 4-6 of the network sandbox: structure written or not, network against closed form, held-out share.
usage: python -B plot_nw_choices.py -> figures/2026-12-03_network_sandbox/choices.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_network_sandbox")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#1f2328", "#6b7280", "#e5e7eb", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def main():
    L = lambda f: json.load(open(os.path.join(HERE, f), encoding="utf-8"))
    path, gen, cf, sp = L("nw_path.json"), L("nw_generic.json"), L("nw_closed_form.json"), L("nw_split_closed_form.json")
    fig = plt.figure(figsize=(12.6, 7.6))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.25, 1.0], hspace=0.55, wspace=0.22, left=0.215, right=0.975, top=0.90, bottom=0.085)

    # ---- (a) train and held-out chi2 of five estimates
    ax = fig.add_subplot(gs[0:2, 0])
    r25 = path["ells"]["0.25"]["runs"]
    rows = [("binned map (8 x 12 bins)", [path["binned"]["chi2_train"]], [path["binned"]["chi2_val"]]),
            ("network, nothing written\n(charge and pT are inputs)", [r["chi2_train"] for r in gen["variants"]["generic"]["runs"]], [r["chi2_val"] for r in gen["variants"]["generic"]["runs"]]),
            ("network, power of pT learned\n(E + q (pT/45)^p O)", [r["chi2_train"] for r in gen["variants"]["power"]["runs"]], [r["chi2_val"] for r in gen["variants"]["power"]["runs"]]),
            ("network, structure written\n(E + q (pT/45) O)", [r["chi2_train"] for r in r25], [r["chi2_val"] for r in r25]),
            ("closed form, no network\n(same loss and priors)", [cf["ells"]["0.25"]["chi2_train"]], [cf["ells"]["0.25"]["chi2_val"]])]
    nmg = path["n_minus_G"]
    ax.axvline(nmg, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(nmg + 12, -0.55, "rows minus offsets ({:,d}): the true fields' score".format(nmg), color=MUTED, fontsize=8.2, va="bottom")
    for i, (name, tr, va) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([np.mean(tr), np.mean(va)], [y, y], color=GRID, lw=2.2, zorder=2, solid_capstyle="round")
        ax.scatter(tr, [y] * len(tr), s=52, facecolor=SURFACE, edgecolor=BLUE, linewidth=1.8, zorder=3)
        ax.scatter(va, [y] * len(va), s=52, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=4)
        ax.text(max(va) + 28, y, "%s" % ", ".join("{:,.0f}".format(v) for v in sorted(va)), va="center", fontsize=8.8, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], color=INK, fontsize=9)
    ax.set_xlim(2950, 4330)
    ax.set_ylim(-0.62, len(rows) - 0.1)
    ax.set_xlabel("chi2 of the rows (world M, noise at the data's size)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.scatter([], [], s=52, facecolor=SURFACE, edgecolor=BLUE, linewidth=1.8, label="copy it was trained on")
    ax.scatter([], [], s=52, color=BLUE, edgecolor=SURFACE, linewidth=1.2, label="independent held-out copy (value at right)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.985), frameon=False, fontsize=8.5, handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("a  Writing less of the structure: lower on the training copy, worse held out", loc="left", fontsize=10.5, color=INK, pad=8)

    # ---- (b) network against closed form along ELL
    ax = fig.add_subplot(gs[2:4, 0])
    ells = [0.5, 0.25, 0.125, 0.0625]
    net = [path["ells"][str(e)]["chi2_val_mean"] for e in ells]
    clo = [cf["ells"][str(e)]["chi2_val"] for e in ells]
    x = np.arange(len(ells))
    ax.plot(x, clo, color=ORANGE, lw=2.0, marker="s", ms=8, mfc=SURFACE, mec=ORANGE, mew=1.8, zorder=3, label="closed form")
    ax.plot(x, net, color=BLUE, lw=2.0, marker="o", ms=5.5, mfc=BLUE, mec=SURFACE, mew=0.8, zorder=4, label="network (mean of two seeds)")
    for xi, n, c in zip(x, net, clo):
        ax.text(xi, max(n, c) + 16, "{:,.0f} / {:,.0f}".format(n, c), ha="center", va="bottom", fontsize=8.6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(["%g" % e for e in ells])
    ax.set_xlabel("correlation length of the smoothness prior (in units of a row's bin)")
    ax.set_ylabel("held-out chi2")
    ax.set_ylim(3735, 4005)
    ax.set_xlim(-0.35, len(ells) - 0.65)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc="upper center", frameon=False, fontsize=8.8, ncol=2, borderaxespad=0.1)
    ax.text(0.99, 0.05, "labels: network / closed form", transform=ax.transAxes, ha="right", fontsize=8.2, color=MUTED)
    ax.set_title("b  In the linear sandbox the trained network is the closed-form solution", loc="left", fontsize=10.5, color=INK, pad=8)

    # ---- (c) which strength a split chooses, 100 repetitions
    names = [("single_5_5", "one split, 5 : 5"), ("single_7_3", "one split, 7 : 3"), ("single_8_2", "one split, 8 : 2"), ("rotated_8_2", "8 : 2, the held-out fifth rotated")]
    E = sp["ells"]
    xs = np.arange(len(E))
    for i, (key, title) in enumerate(names):
        ax = fig.add_subplot(gs[i, 1])
        s = sp["schemes"][key]
        ax.bar(xs, s["truth_pick_counts_per_ell"], width=0.84, facecolor="none", edgecolor=MUTED, linewidth=1.0, zorder=2)
        ax.bar(xs, s["counts_per_ell"], width=0.56, color=BLUE, zorder=3)
        for xi, c, tp in zip(xs, s["counts_per_ell"], s["truth_pick_counts_per_ell"]):
            if c:
                ax.text(xi, max(c, tp) + 4, "%d" % c, ha="center", va="bottom", fontsize=8.4, color=INK)
        ax.set_ylim(0, 150)
        ax.set_yticks([0, 50, 100])
        ax.set_xticks(xs)
        ax.set_xticklabels(["0.5", "0.35", "0.25", "0.18", "0.125", "0.088", "0.0625"] if i == len(names) - 1 else [], fontsize=8.6)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.text(0.015, 0.93, title, transform=ax.transAxes, va="top", fontsize=9.4, color=INK)
        ax.text(0.985, 0.93, "loss against the truth's pick:\nmean %.4f, largest %.3f" % (s["mean_loss_vs_truth_pick"], s["largest_loss"]),
                transform=ax.transAxes, va="top", ha="right", fontsize=8.2, color=MUTED)
        if i == 0:
            ax.set_title("c  The strength a split chooses, 100 repetitions", loc="left", fontsize=10.5, color=INK, pad=8)
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor=BLUE, label="chosen"), Patch(facecolor="none", edgecolor=MUTED, linewidth=1.0, label="truth's pick")],
                      loc="center left", bbox_to_anchor=(0.0, 0.47), frameon=False, fontsize=8.2, handlelength=1.2)
        if i == len(names) - 1:
            ax.set_xlabel("correlation length chosen  (loss: drop in correlation with the truth)")
    fig.suptitle("Network sandbox, closed world M: three design choices measured (probe; numbers not to be quoted)", x=0.02, ha="left", fontsize=11.5, color=INK, y=0.975)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "choices.png"), dpi=170)
    print("wrote", os.path.join(OUT, "choices.png"))


if __name__ == "__main__":
    main()
