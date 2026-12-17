# -*- coding: utf-8 -*-
"""Figure: the Z model's angular weight, its closure, and how little it moves the window moments."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
Z = json.load(open(os.path.join(HERE, "zang.json"), encoding="utf-8"))
F = json.load(open(os.path.join(HERE, "zang_fig.json"), encoding="utf-8"))
CELLS = [4, 8, 9, 13, 14, 19]
CB, CS, CG, CO = "#2E5AAC", "#C0504D", "#4F8A3D", "#D07B26"


def halves(label, cell):
    hs = Z["K3_halves"][label]
    a, b = hs["even"][str(cell)], hs["odd"][str(cell)]
    return 0.5 * (a + b), abs(a - b) / np.sqrt(2.0)


def main():
    fig = plt.figure(figsize=(15.5, 10.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.24)
    fig.suptitle("The Z model's angular weight is built and checked, and it moves the window moments by at most 1.5 MeV", fontsize=15, y=0.975)

    # (a) the weight distribution on the pool
    ax = fig.add_subplot(gs[0, 0])
    for label, col in (("ATLAS", CB), ("CMS", CG)):
        h = F["hist"][label]
        e = np.asarray(h["edges"])
        c = 0.5 * (e[1:] + e[:-1])
        ax.step(c, h["density"], where="mid", color=col, lw=1.8, label="%s, mean %.4f" % (label, h["mean"]))
    ax.axvline(1.0, color="0.3", lw=1.0, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("weight of a pair, f(measured) / f(PYTHIA, unselected)")
    ax.set_ylabel("density per unit weight")
    ax.set_title("(a) the weights on the pool: range 0.67 to 1.48, no clipping", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(alpha=0.25)
    ax.text(0.97, 0.93, "one pair in a hundred of the pool", transform=ax.transAxes, fontsize=8.5,
            color="0.35", ha="right", va="top")

    # (b) the target against PYTHIA's own coefficients
    ax = fig.add_subplot(gs[0, 1])
    t = F["targets"]["ATLAS"]
    tgt = np.asarray(t["A0_target"])[:, :, 0]
    ownA = np.asarray(t["A0_own"])[:, :, 0]
    nown = np.asarray(t["n_own"])
    empty = np.asarray(t["empty"])
    ycols = [CB, CO]
    for j in range(tgt.shape[0]):
        m = np.isfinite(tgt[j]) & (~empty[j]) & (nown[j] > 0)
        ax.scatter(ownA[j][m], tgt[j][m], s=34, color=ycols[j % 2], zorder=3,
                   label="|y| %.0f-%.0f" % tuple(t["y_bins"][j]))
    lim = (-0.12, 0.75)
    ax.plot(lim, lim, color="0.45", lw=1.0, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("PYTHIA's own A0, measured on the unselected sample")
    ax.set_ylabel("the measured A0 the weight targets")
    ax.set_title("(b) how much the weight has to reshape: A0 per (|y|, pT) bin", fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.grid(alpha=0.25)

    # (c) the window mean shift, with the half-split error
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(len(CELLS))
    for off, label, col, mk in ((-0.13, "ATLAS", CB, "o"), (0.13, "CMS", CG, "s")):
        yv, ev = [], []
        for c in CELLS:
            m, s = halves(label, c)
            yv.append(1e3 * m)
            ev.append(1e3 * s)
        ax.errorbar(x + off, yv, yerr=ev, fmt=mk, ms=7, color=col, capsize=3, lw=1.6, label=label)
    ax.axhspan(-4.0, 4.0, color="0.82", alpha=0.55, zorder=0)
    ax.axhline(0.0, color="0.3", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in CELLS])
    ax.set_xlabel("Z cell")
    ax.set_ylabel("window mean, weighted minus unweighted [MeV]")
    ax.set_title("(c) the shift is inside the mean row's own width", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(alpha=0.25, axis="y")
    ax.text(0.02, 0.06, "grey band: the mean row's quoted width, 3.2 to 4.6 MeV\nthe bars are the even/odd half split",
            transform=ax.transAxes, fontsize=8.5, color="0.35")

    # (d) the selection bias of the pool
    ax = fig.add_subplot(gs[1, 1])
    a = F["targets"]["ATLAS"]
    full = np.asarray(a["A0_own"])[:, :, 0]
    part = np.asarray(Z["acceptance"]["ATLAS"]["A0_part"])
    for j in range(full.shape[0]):
        ax.scatter(full[j], part[j], s=34, color=ycols[j % 2], zorder=3)
    lim = (-0.1, 2.15)
    ax.plot(lim, lim, color="0.45", lw=1.0, ls="--")
    ax.set_xlim(-0.1, 1.0)
    ax.set_ylim(lim)
    ax.set_xlabel("A0 of the unselected sample (full files)")
    ax.set_ylabel("A0 of the pool (part files, muon selection)")
    ax.set_title("(d) why the denominator cannot come from the pool: the selection is not flat in the angle", fontsize=11)
    ax.grid(alpha=0.25)
    ax.text(0.97, 0.30, "forward, low pT: +2.005 in the pool,\n+0.014 unselected (= isotropic)",
            transform=ax.transAxes, fontsize=8.5, color="0.35", ha="right")

    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "zang.png"), dpi=110)
    print("wrote", os.path.join(OUT, "zang.png"))


if __name__ == "__main__":
    main()
