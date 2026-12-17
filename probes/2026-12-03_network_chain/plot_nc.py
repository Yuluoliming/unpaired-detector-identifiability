# -*- coding: utf-8 -*-
"""Figures of the network route on the differentiable chain (probe; sandbox seeds; the data panels are not results).
  figures/2026-12-03_network_chain/maps.png                   the fields: closed world M (top) and data (bottom)
  figures/2026-12-03_network_chain/choosing_the_strength.png  held-out chi2 along the correlation length
usage: python -B plot_nc.py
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
OUT = os.path.join(ROOT, "figures", "2026-12-03_network_chain")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9.3, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
DIV = LinearSegmentedColormap.from_list("div", [(0.0, "#0d366b"), (0.25, "#2a78d6"), (0.42, "#b7d3f6"), (0.5, "#f0efec"),
                                                (0.58, "#f6c1c0"), (0.75, "#e34948"), (1.0, "#7a1212")])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
EXT = (-np.pi, np.pi, -2.4, 2.4)
J = lambda f: json.load(open(os.path.join(HERE, f), encoding="utf-8"))
Z = lambda f: np.load(os.path.join(HERE, f))
has = lambda f: os.path.exists(os.path.join(HERE, f))


def centred(a):
    return a - a.mean(axis=1, keepdims=True)


def maps():
    wm, wj = Z("nc_worldm_fields.npz"), J("nc_worldm.json")
    ell_w = wj["best_ell"]
    gw, gwj = Z("nc_gn_worldm_full.npz"), J("nc_gn_worldm_full.json")
    dn, dj = Z("nc_data_fields.npz"), J("nc_data_run.json")
    if has("nc_gn_honest_data.npz"):
        gd, gdj = Z("nc_gn_honest_data.npz"), J("nc_gn_honest_data.json")
        ell_d, how = gdj["all_data"]["ell"], "strength chosen against model pairs not used in training"
    else:
        gd, gdj = Z("nc_gn_data_full.npz"), J("nc_gn_data_full.json")
        ell_d, how = gdj["ell"], "strength chosen against the same model pairs"
    truth = centred(wm["cmap"])
    lim_w = float(np.percentile(np.abs(truth), 99.5)) * 1e3
    lim_d = float(np.percentile(np.abs(centred(gd["O"])), 99.5)) * 1e3
    lim_e = float(np.percentile(np.abs(centred(gd["E"])), 99.5)) * 1e3
    lab_o, lab_e = "charge-odd shift O at pT = 45 GeV  (10$^{-3}$)", "charge-even shift E  (10$^{-3}$)"
    binned = lambda a: a.reshape(8, 6, 12, 8).mean(axis=(1, 3))
    sig_e = lambda z: float(np.sqrt(np.mean((centred(binned(z["E"])) / z["sd_bin_E"]) ** 2)))
    fig, axs = plt.subplots(2, 4, figsize=(15.6, 7.6))
    P = [(axs[0, 0], 1e3 * truth, DIV, (-lim_w, lim_w), "World M, the truth: the kernel's simulated map", lab_o),
         (axs[0, 1], 1e3 * centred(wm["s11_ell%g_O" % ell_w]), DIV, (-lim_w, lim_w), "Network through the chain\n1.07 M model pairs, 2,019 rows", lab_o),
         (axs[0, 2], 1e3 * centred(gw["O"]), DIV, (-lim_w, lim_w), "Fine grid, Gauss-Newton through the chain\n10.7 M model pairs, 4,054 rows", lab_o),
         (axs[0, 3], 1e3 * (centred(gw["O"]) - truth), DIV, (-lim_w, lim_w), "Fine grid minus the truth\n(what is missed lies below a row's size)", "estimate minus truth  (10$^{-3}$)"),
         (axs[1, 0], 1e3 * centred(dn["s11_O"]), DIV, (-lim_d, lim_d), "Data: network through the chain\n1.07 M model pairs, 2,019 rows", lab_o),
         (axs[1, 1], 1e3 * centred(gd["O"]), DIV, (-lim_d, lim_d), "Data: fine grid, 10.7 M model pairs, 4,054 rows", lab_o),
         (axs[1, 2], 1e3 * centred(gd["E"]), DIV, (-lim_e, lim_e),
          "Data: fine grid, the charge-even field\n(bin averages %.1f errors in rms; world M's null %.1f)" % (sig_e(gd), sig_e(gw)), lab_e),
         (axs[1, 3], gd["rho_bin_O"], SEQ, (0.0, 0.5), "Data: error of a bin average of O,\nafter the rows / under the prior alone", "ratio  (0.316 or less: fixed by the data)")]
    for ax, a, cm, (lo, hi), title, lab in P:
        im = ax.imshow(a, origin="lower", extent=EXT, aspect="auto", cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
        ax.set_yticks([-2.4, -1.2, 0, 1.2, 2.4])
        ax.tick_params(length=0)
        for yy in (-1.8, -1.2, 1.2, 1.8):
            ax.axhline(yy, color=INK2, lw=0.4, alpha=0.35)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.13, fraction=0.05, aspect=38)
        cb.set_label(lab, fontsize=8.2, color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=8)
        if lab.startswith("ratio"):
            cb.set_ticks([0.0, 0.1, 0.2, 0.316, 0.4, 0.5])
            cb.set_ticklabels(["0", "0.1", "0.2", "0.316", "0.4", "0.5"])
    for ax in axs[:, 0]:
        ax.set_ylabel("η of the muon")
    for ax in axs[1]:
        ax.set_xlabel("φ of the muon", labelpad=1)
    fig.suptitle("Fields learned from unpaired Z rows through the differentiable chain: closed world M (top), data (bottom).  The φ-mean of every η row is removed (the rows do not fix it).  Probe.",
                 x=0.012, ha="left", fontsize=10.2, color=INK, y=0.985)
    fig.text(0.012, 0.012, "Correlation length: world M %g (network), %g (fine grid); data %g (network, chosen against the same model pairs), %.3g (fine grid; %s).  Thin lines: |η| = 1.2 and 1.8."
             % (ell_w, gwj["tiers_at_ell"], dj["best_ell"], ell_d, how), fontsize=8.2, color=INK2)
    fig.subplots_adjust(left=0.04, right=0.992, top=0.90, bottom=0.115, wspace=0.13, hspace=0.50)
    fig.savefig(os.path.join(OUT, "maps.png"), dpi=165)
    print("wrote maps.png")


def strength():
    hw, hd = J("nc_gn_honest_worldm.json"), J("nc_gn_honest_data.json")
    fig, axs = plt.subplots(1, 3, figsize=(15.2, 4.9))
    lg = lambda keys: np.log2(np.array([float(k) for k in keys]))

    def curves(ax, keys, honest, shared, title, ylabel):
        x = lg(keys)
        h, s = np.array(honest) - min(honest), np.array(shared) - min(shared)
        ax.plot(x, s, color=ORANGE, lw=2.0, marker="s", ms=6.5, mfc=SURF, mec=ORANGE, mew=1.6, label="scored against the model pairs of the training")
        ax.plot(x, h, color=BLUE, lw=2.0, marker="o", ms=5.5, mfc=BLUE, mec=SURF, mew=0.8, label="scored against model pairs not used in training")
        ax.scatter([x[int(np.argmin(h))]], [0], s=150, facecolor="none", edgecolor=BLUE, linewidth=1.4, zorder=5)
        ax.scatter([x[int(np.argmin(s))]], [0], s=150, facecolor="none", edgecolor=ORANGE, linewidth=1.4, zorder=5)
        ax.set_xticks(x[::2])
        ax.set_xticklabels(["%.3g" % float(k) for k in keys[::2]])
        ax.set_xlabel("correlation length of the smoothness prior (smoother to the right)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        top = float(max(h.max(), s.max())) * 1.22
        ax.set_ylim(-0.04 * top, top)

    kw = list(hw["ells"])
    curves(axs[0], kw, [hw["ells"][k]["honest"] for k in kw], [hw["ells"][k]["shared"] for k in kw],
           "a  Closed world (four disjoint quarters of the pool)", "held-out chi2 minus its smallest value")
    axs[0].legend(loc="upper center", frameon=False, fontsize=8.4)
    ax2 = axs[1]
    x = lg(kw)
    cf = [hw["ells"][k]["corr_fine"] for k in kw]
    ax2.plot(x, cf, color=AQUA, lw=2.0, marker="o", ms=5.5, mfc=AQUA, mec=SURF, mew=0.8)
    for key, col, name, ha, yy in (("best_honest", BLUE, "chosen when scored against\nmodel pairs not used in training ", "right", 0.50),
                                   ("best_shared", ORANGE, "  chosen when scored against\n  the model pairs of the training", "left", 0.365)):
        xb = np.log2(hw[key])
        ax2.axvline(xb, color=col, lw=1.2, ls=(0, (4, 3)))
        ax2.text(xb, yy, name, color=INK2, fontsize=8.0, va="center", ha=ha)
    ax2.set_xticks(x[::2])
    ax2.set_xticklabels(["%.3g" % float(k) for k in kw[::2]])
    ax2.set_xlabel("correlation length of the smoothness prior")
    ax2.set_ylabel("correlation of O with the truth, fine grid")
    ax2.set_title("b  Closed world: what the truth says about each strength", loc="left", color=INK)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.tick_params(length=0)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    kd = list(hd["ells"])
    curves(axs[2], kd, [hd["ells"][k]["honest_sum"] for k in kd], [hd["ells"][k]["shared_sum"] for k in kd],
           "c  Data (8 : 2, five rotations summed; model in two halves)", "held-out chi2 minus its smallest value")
    fig.suptitle("Choosing the strength of the smoothness prior on held-out rows: the model's own sampling noise must not be shared between training and scoring (probe)",
                 x=0.012, ha="left", fontsize=10.2, color=INK, y=0.985)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.86, bottom=0.13, wspace=0.24)
    fig.savefig(os.path.join(OUT, "choosing_the_strength.png"), dpi=165)
    print("wrote choosing_the_strength.png")


def both():
    """Option (c): the network and the fine grid, both on every pair of the pool."""
    fw, gw = J("nc_full_worldm.json"), J("nc_gn_worldm_full.json")
    fd, fz, gz = J("nc_full_data.json"), Z("nc_full_data_fields.npz"), Z("nc_gn_honest_data.npz")
    fh = J("nc_full_honest.json")
    fig, axs = plt.subplots(1, 4, figsize=(17.2, 4.7))

    def tidy(ax):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # a: world M, held-out excess over the true fields
    ax = axs[0]
    ells = ["0.5", "0.25", "0.125", "0.0625"]
    x = np.arange(4)
    net = [fw["ells"][e]["val"] - fw["val_true_fields"] for e in ells]
    gn = [gw["ells"][e]["chi2_val"] - gw["val_true_fields"] for e in ells]
    ax.plot(x, gn, color=ORANGE, lw=2.0, marker="s", ms=8, mfc=SURF, mec=ORANGE, mew=1.8, label="fine grid, Gauss-Newton")
    ax.plot(x, net, color=BLUE, lw=2.0, marker="o", ms=5.5, mfc=BLUE, mec=SURF, mew=0.8, label="network, gradient in chunks")
    for xi, a, b in zip(x, net, gn):
        ax.text(xi, max(a, b) + 0.045 * max(gn), "%.0f / %.0f" % (a, b), ha="center", va="bottom", fontsize=8.4, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(ells)
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(0, max(max(net), max(gn)) * 1.28)
    ax.set_xlabel("correlation length of the smoothness prior")
    ax.set_ylabel("held-out chi2 minus that of the true fields")
    ax.set_title("a  World M, every pair (4,054 rows)\n    labels: network / fine grid", loc="left", color=INK)
    ax.legend(loc="upper center", frameon=False, fontsize=8.4)
    tidy(ax)

    # b, c: data, cell by cell
    for ax, f, lab, name in ((axs[1], "O", "charge-odd field O", "b"), (axs[2], "E", "charge-even field E", "c")):
        a, b = 1e3 * centred(gz[f]).reshape(-1), 1e3 * centred(fz[f]).reshape(-1)
        lim = float(np.percentile(np.abs(np.concatenate([a, b])), 99.8)) * 1.05
        ax.hist2d(a, b, bins=70, range=((-lim, lim), (-lim, lim)), cmap=SEQ, cmin=1)
        ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8, ls=(0, (4, 3)))
        c = fd["network_%s_against_gn" % f]
        ax.text(0.04, 0.95, "correlation %.4f\ndifference %.1f%% of the rms" % (c["corr"], 100 * c["rms_diff_over_rms"]), transform=ax.transAxes, va="top", fontsize=8.6, color=INK)
        ax.set_xlabel("fine grid  (10$^{-3}$)")
        ax.set_ylabel("network  (10$^{-3}$)")
        ax.set_title("%s  Data, every pair, correlation length %.3g:\n    %s, the 4,608 cells" % (name, fd["ell"], lab), loc="left", color=INK)
        ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # d: the honest choice of strength, one rotation
    ax = axs[3]
    keys = list(fh["ells"])
    xs = np.arange(len(keys))
    base = min(fh["ells"][k]["gn_honest"] for k in keys)
    for key_n, key_g, col, name in (("honest", "gn_honest", BLUE, "against other model pairs"), ("shared", "gn_shared", ORANGE, "against the training's model pairs")):
        ref = base if key_n == "honest" else min(fh["ells"][k]["gn_shared"] for k in keys)
        ax.plot(xs, [fh["ells"][k][key_g] - ref for k in keys], color=col, lw=2.0, marker="s", ms=8, mfc=SURF, mec=col, mew=1.8, label="fine grid, " + name)
        ax.plot(xs, [fh["ells"][k][key_n] - ref for k in keys], color=col, lw=1.4, ls=(0, (2, 2)), marker="o", ms=5, mfc=col, mec=SURF, mew=0.8, label="network, " + name)
    ax.set_xticks(xs)
    ax.set_xticklabels(["%.3g" % float(k) for k in keys])
    ax.set_xlabel("correlation length of the smoothness prior")
    ax.set_ylabel("held-out chi2 minus the fine grid's smallest")
    ax.set_title("d  Data, choosing the strength (folds 8, 9 held out;\n    model in two halves)", loc="left", color=INK)
    ax.legend(loc="upper right", frameon=False, fontsize=7.6, borderaxespad=0.1)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.55 * (hi - lo))
    tidy(ax)
    fig.suptitle("The same loss solved two ways on every pair of the pool: a network trained with the gradient accumulated in chunks, and the fields on the fine grid solved by Gauss-Newton (probe)",
                 x=0.012, ha="left", fontsize=10.2, color=INK, y=0.985)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.13, wspace=0.27)
    fig.savefig(os.path.join(OUT, "network_and_fine_grid_all_pairs.png"), dpi=165)
    print("wrote network_and_fine_grid_all_pairs.png")


if __name__ == "__main__":
    maps()
    if has("nc_gn_honest_worldm.json") and has("nc_gn_honest_data.json"):
        strength()
    if has("nc_full_worldm.json") and has("nc_full_data.json") and has("nc_full_honest.json"):
        both()
