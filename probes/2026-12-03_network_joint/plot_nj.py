# -*- coding: utf-8 -*-
"""Figure of the joint Z + J/psi training of the fields (probe; the data panels are not results).
usage: python -B plot_nj.py -> figures/2026-12-03_network_joint/joint_training.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_network_joint")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9.3, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
DIV = LinearSegmentedColormap.from_list("div", [(0.0, "#0d366b"), (0.25, "#2a78d6"), (0.42, "#b7d3f6"), (0.5, "#f0efec"),
                                                (0.58, "#f6c1c0"), (0.75, "#e34948"), (1.0, "#7a1212")])
EXT = (-np.pi, np.pi, -2.4, 2.4)


def centred(a):
    return a - a.mean(axis=1, keepdims=True)


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main():
    d = json.load(open(os.path.join(HERE, "nj_data_run.json"), encoding="utf-8"))
    z = np.load(os.path.join(HERE, "nj_joint_data.npz"))
    a = d["all_data"]
    fig, axs = plt.subplots(2, 3, figsize=(15.6, 8.4))

    # (a) chi2 per degree of freedom of each block of rows under three sets of fields
    ax = axs[0, 0]
    labels = ["no fields", "fields trained\non Z only", "fields trained\non Z and J/psi"]
    keys = ["no_fields", "Z_only_fields", "joint_fields"]
    x = np.arange(3)
    for off, blk, dof, col, name in ((-0.19, "Z_rows_chi2", d["rows"]["Z_dof"], BLUE, "Z rows"), (0.19, "J_rows_chi2", d["rows"]["J_dof"], ORANGE, "J/psi rows")):
        v = [a[blk][k] / dof for k in keys]
        ax.bar(x + off, v, width=0.34, color=col, label="%s (%d degrees of freedom)" % (name, dof), zorder=3)
        for xi, vi in zip(x + off, v):
            ax.text(xi, min(vi, 3.9) + 0.05, "%.2f" % vi, ha="center", va="bottom", fontsize=8.4, color=INK)
    ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.set_ylim(0, 4.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("chi2 per degree of freedom (all data)")
    ax.set_title("a  How well each block of rows is described (bars cut at 4)", loc="left", color=INK)
    ax.legend(loc="upper right", frameon=False, fontsize=8.4)
    tidy(ax)

    # (b) choosing the strength
    ax = axs[0, 1]
    ks = list(d["scan"])
    xs = np.log2(np.array([float(k) for k in ks]))
    for key, col, name, mk in (("honest_Z", BLUE, "Z rows", "o"), ("honest_J", ORANGE, "J/psi rows", "s")):
        v = np.array([float(np.sum(d["scan"][k][key])) for k in ks])
        ax.plot(xs, v - v.min(), color=col, lw=2.0, marker=mk, ms=6, mfc=col if mk == "o" else SURF, mec=col, mew=1.6, label=name)
    v = np.array([d["scan"][k]["honest_sum"] for k in ks])
    ax.plot(xs, v - v.min(), color=INK2, lw=1.4, ls=(0, (2, 2)), marker="D", ms=4.5, mfc=INK2, mec=SURF, mew=0.6, label="both")
    ax.set_xticks(xs)
    ax.set_xticklabels(["%.3g" % float(k) for k in ks])
    ax.set_xlabel("correlation length of the smoothness prior")
    ax.set_ylabel("held-out chi2 minus its smallest value")
    ax.set_title("b  Choosing the strength: held-out rows scored against\n    model pairs not used in training (five rotations)", loc="left", color=INK)
    ax.legend(loc="upper center", frameon=False, fontsize=8.4, ncol=3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 1.18)
    tidy(ax)

    # (c) the power of pT in the charge-odd term
    ax = axs[0, 2]
    ps = np.array([float(k) for k in d["power_profile"]])
    for key, col, name, mk in (("Z_only", BLUE, "Z rows only", "o"), ("joint", ORANGE, "Z and J/psi rows", "s")):
        v = np.array([d["power_profile"][k][key] for k in d["power_profile"]])
        f = d["power_fit"][key]
        pp = np.linspace(ps.min(), ps.max(), 100)
        c = np.polyfit(ps, v, 2)
        ax.plot(pp, np.polyval(c, pp) - np.polyval(c, f["p_hat"]), color=col, lw=1.6)
        ax.plot(ps, v - np.polyval(c, f["p_hat"]), color=col, lw=0, marker=mk, ms=6.5, mfc=col if mk == "o" else SURF, mec=col, mew=1.6,
                label="%s: p = %.2f ± %.2f" % (name, f["p_hat"], f["sigma"] if f["sigma"] else float("nan")))
    # the same profile in the closed world (truth p = 1): five noise replicas, Z and J/psi rows
    k1, k2 = os.path.join(HERE, "nj_powerka.json"), os.path.join(HERE, "nj_powerka2.json")
    if os.path.exists(k1) and os.path.exists(k2):
        w1, w2 = json.load(open(k1, encoding="utf-8")), json.load(open(k2, encoding="utf-8"))
        reps = [w1["profile"]] + [w2["profile"][n] for n in w2["profile"] if n != "no_noise"]
        pw = np.array([float(k) for k in w1["profile"]])
        curves = []
        for r in reps:
            v = np.array([r[k]["joint"] for k in w1["profile"]])
            c = np.polyfit(pw, v, 2)
            curves.append(v - np.polyval(c, -c[1] / (2 * c[0])))
        mean = np.mean(curves, axis=0)
        s = w2["summary"]["joint"]
        pp = np.linspace(pw.min(), pw.max(), 100)
        ax.plot(pp, np.polyval(np.polyfit(pw, mean, 2), pp), color=INK2, lw=1.3, ls=(0, (2, 2)))
        ax.plot(pw, mean, color=INK2, lw=0, marker="D", ms=4.8, mfc=SURF, mec=INK2, mew=1.3,
                label="closed world with p = 1, Z and J/psi rows:\nfive noise replicas read %.2f ± %.2f (no noise: %.2f)" % (s["mean"], s["se"], s["no_noise"]))
    ax.axvline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlabel("power p in the factor (pT / 45 GeV)^p of the charge-odd field")
    ax.set_ylabel("chi2 + prior term, minus its minimum")
    ax.set_title("c  Is the charge-odd shift proportional to pT?\n    (the term table assumes p = 1: the vertical line)", loc="left", color=INK)
    ax.legend(loc="upper center", frameon=True, facecolor=SURF, edgecolor="none", framealpha=1.0, fontsize=8.0)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 1.5)
    tidy(ax)

    # (d, e, f) maps
    lim_e = float(np.percentile(np.abs(centred(z["E"])), 99.5)) * 1e3
    lim_o = float(np.percentile(np.abs(centred(z["O"])), 99.5)) * 1e3
    P = [(axs[1, 0], 1e3 * centred(z["E_Z_only"]), lim_e, "d  Charge-even field E, trained on Z only\n    (bin averages %.1f errors in rms)" % a["E_bins_in_errors"]["Z_only"][0], "E  (10$^{-3}$)"),
         (axs[1, 1], 1e3 * centred(z["E"]), lim_e, "e  E trained on Z and J/psi\n    (bin averages %.1f errors in rms)" % a["E_bins_in_errors"]["joint"][0], "E  (10$^{-3}$)"),
         (axs[1, 2], 1e3 * centred(z["O"]), lim_o, "f  Charge-odd field O at pT = 45 GeV, trained on Z and J/psi\n    (correlation with the Z-only O: %.4f)" % a["O_joint_against_Z_only"]["corr"], "O  (10$^{-3}$)")]
    for ax, arr, lim, title, lab in P:
        im = ax.imshow(arr, origin="lower", extent=EXT, aspect="auto", cmap=DIV, vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
        ax.set_yticks([-2.4, -1.2, 0, 1.2, 2.4])
        ax.tick_params(length=0)
        ax.set_xlabel("φ of the muon", labelpad=1)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.17, fraction=0.05, aspect=38)
        cb.set_label(lab, fontsize=8.2, color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=8)
    axs[1, 0].set_ylabel("η of the muon")
    fig.suptitle("The two fields trained on Z rows and J/psi rows together (fine grid, Gauss-Newton through the chain; correlation length %.3g).  Probe; data readings are not results."
                 % d["best_ell"], x=0.012, ha="left", fontsize=10.2, color=INK, y=0.985)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.90, bottom=0.07, wspace=0.2, hspace=0.42)
    fig.savefig(os.path.join(OUT, "joint_training.png"), dpi=165)
    print("wrote joint_training.png")


if __name__ == "__main__":
    main()
