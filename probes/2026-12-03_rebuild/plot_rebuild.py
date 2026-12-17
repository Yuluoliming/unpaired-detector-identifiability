"""Figure: chi2 per row by block (adopted, bare rebuilt fit, rebuilt fit with the model's errors and the weighted
Z table), and error / prior of the twelve parameters for the adopted and the rebuilt fit."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
cb = json.load(open(os.path.join(HERE, "chi2_blocks.json"), encoding="utf-8"))
rb = json.load(open(os.path.join(HERE, "rebuild2.json"), encoding="utf-8"))
jr = json.load(open(os.path.join(HERE, "jointrefit.json"), encoding="utf-8"))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
V8 = rb["variants"]["V8"]
SER = [("adopted", MUTED, cb["V0"]), ("no floors, measured charge variance", BLUE, cb["V4"]),
       ("+ template dispersion, model errors, weighted Z table", ORANGE, V8["blocks"])]
BLOCKS = ["Z control", "J control", "Z mean", "J mean", "Z variance", "J variance", "Z charge", "J charge"]
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 5.8), facecolor=SURFACE, gridspec_kw={"wspace": 0.42})
y = np.arange(len(BLOCKS))[::-1]
for i, (lab, col, d) in enumerate(SER):
    v = [d[b][0] / d[b][1] for b in BLOCKS]
    ax.barh(y + (1 - i) * 0.27, v, height=0.25, color=col, label=lab)
    for yi, vi in zip(y + (1 - i) * 0.27, v):
        ax.text(vi + 0.05, yi, "%.2f" % vi, va="center", fontsize=8, color=INK2)
ax.axvline(1.0, color=INK, lw=1)
ax.set_yticks(y)
ax.set_yticklabels(["%s  (%d rows)" % (b.replace("J ", "J/ψ "), cb["V0"][b][1]) for b in BLOCKS])
ax.set_xlabel("chi2 per row")
ax.set_xlim(0, 5.4)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), frameon=False, fontsize=9)
ax.set_title("chi2 by block: total %.0f, %.0f, %.0f on 496 degrees of freedom"
             % (cb["V0"]["total"][0], cb["V4"]["total"][0], V8["chi2"]), loc="left", fontsize=11,
             fontweight="bold", pad=62)
names = rb["names"]
yy = np.arange(12)[::-1]
r0 = np.array(jr["variants"]["V0"]["second"]["rho"])
r8 = np.array(V8["rho"])
for yi, a, b in zip(yy, r0, r8):
    bx.plot([a, b], [yi, yi], color=GRID, lw=2, zorder=1)
bx.scatter(r0, yy, s=60, color=MUTED, zorder=3, label="adopted")
bx.scatter(r8, yy, s=60, color=ORANGE, zorder=3, label="rebuilt")
for yi, b in zip(yy, r8):
    bx.text(1.55, yi, "%.3f" % b, va="center", fontsize=9, color=INK2)
bx.axvline(0.316, color=INK2, lw=1, ls="--")
bx.axvline(0.949, color=INK2, lw=1, ls="--")
bx.text(0.316, 12.0, "0.316", ha="center", fontsize=8, color=INK2)
bx.text(0.949, 12.0, "0.949", ha="center", fontsize=8, color=INK2)
bx.text(0.05, -1.05, "fixed by the data", ha="center", fontsize=8, color=INK2)
bx.text(0.55, -1.05, "partly", ha="center", fontsize=8, color=INK2)
bx.set_xscale("log")
bx.set_xlim(0.012, 2.6)
bx.set_ylim(-1.4, 12.4)
bx.set_yticks(yy)
bx.set_yticklabels(names)
bx.set_xlabel("error / prior width")
bx.set_title("The twelve parameters: error over prior", loc="left", fontsize=11, fontweight="bold", pad=62)
bx.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, frameon=False, fontsize=9)
for a in (ax, bx):
    a.set_facecolor(SURFACE)
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.tick_params(axis="y", length=0)
out = os.path.join(ROOT, "figures", "2026-12-03_rebuild")
fig.savefig(os.path.join(out, "rebuild.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")
