# -*- coding: utf-8 -*-
"""Figure of the network sandbox: figures/2026-12-03_network_sandbox/world_m.png (probe; closed world, no data)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_network_sandbox")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
DIV = LinearSegmentedColormap.from_list("div", [(0.0, "#0d366b"), (0.25, "#2a78d6"), (0.42, "#b7d3f6"), (0.5, "#f0efec"),
                                                (0.58, "#f6c1c0"), (0.75, "#e34948"), (1.0, "#7a1212")])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
EXT = (-np.pi, np.pi, -2.4, 2.4)


def centred(a):
    return a - a.mean(axis=1, keepdims=True)


def main():
    z = np.load(os.path.join(HERE, "nw_fields.npz"))
    t = json.load(open(os.path.join(HERE, "nw_train.json"), encoding="utf-8"))
    seeds = [r["seed"] for r in t["M1"]["runs"]]
    truth = centred(z["cmap"])
    net = centred(z["M1_%d_O" % seeds[0]])
    # the binned map on the SAME noisy copy the network saw (ridge with the bin prior), spread over the fine grid
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-12-03_phi_map"))
    import map_analyse as M
    R = M.Rows()
    yA = R.cols["lam"] + np.random.default_rng(20261236).standard_normal(R.n) * np.sqrt(R.e2)
    Aw, yw = R.white(R.Amap, yA)
    xb = np.linalg.solve(Aw.T @ Aw + np.diag(1.0 / M.SCALE ** 2), Aw.T @ yw)
    binned = centred(np.repeat(np.repeat(xb[M.NB:].reshape(M.NE, M.NP), 6, axis=0), 8, axis=1))
    tp = json.load(open(os.path.join(HERE, "nw_path.json"), encoding="utf-8"))
    best = tp["best_ell"]
    zs = np.load(os.path.join(HERE, "nw_path_fields.npz"))
    smooth = centred(zs["ell%g_%d_O" % (best, seeds[0])])
    lim = 20.0
    lab = "charge-odd shift O (10⁻³)"
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 7.6))
    panels = [(axs[0, 0], 1e3 * truth, DIV, (-lim, lim), "The truth: the simulated map (48 × 96 bins)", lab),
              (axs[0, 1], 1e3 * binned, DIV, (-lim, lim), "The binned map (8 × 12)", lab),
              (axs[1, 0], 1e3 * net, DIV, (-lim, lim), "Network, prior on the bin averages only: it fits the noise", lab),
              (axs[1, 1], 1e3 * smooth, DIV, (-lim, lim), "Network with a smoothness prior, its strength chosen on a held-out copy", lab)]
    for ax, a, cm, (lo, hi), title, lab in panels:
        im = ax.imshow(a, origin="lower", extent=EXT, aspect="auto", cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, pad=0.015)
        cb.set_label(lab)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0)
        ax.set_title(title, loc="left")
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax.set_xticklabels(["−π", "−π/2", "0", "π/2", "π"])
        ax.set_yticks(np.arange(-2.4, 2.41, 0.6))
        ax.set_xlabel("φ of the muon")
        ax.set_ylabel("η of the muon")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.012, 0.008, "The three estimates see the same pseudo-rows with noise at the data's size.  φ-mean of every η row removed.  Closed world: pseudo-data from the kernel with its simulated map, model without it.  No real data.",
             color=INK2, fontsize=8)
    fig.tight_layout(w_pad=2.0, h_pad=2.0, rect=(0, 0.025, 1, 1))
    fig.savefig(os.path.join(OUT, "world_m.png"), dpi=150)
    print("wrote", os.path.join(OUT, "world_m.png"))


if __name__ == "__main__":
    main()
