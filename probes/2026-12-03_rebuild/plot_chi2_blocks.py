"""Figure for chi2_blocks.json: chi2 per row, block by block, for three variants."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
d = json.load(open(os.path.join(HERE, "chi2_blocks.json"), encoding="utf-8"))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SER = [("V0", MUTED, "adopted (floors on the mean rows, charge variance 0.01)"),
       ("V3", "#2a78d6", "new J/psi table, no floors"),
       ("V4", "#eb6834", "new J/psi table, no floors, measured charge variance")]
BLOCKS = ["Z control", "J control", "Z mean", "J mean", "Z variance", "J variance", "Z charge", "J charge"]
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
fig, ax = plt.subplots(figsize=(10.5, 5.6), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
y = np.arange(len(BLOCKS))[::-1]
for i, (tag, col, lab) in enumerate(SER):
    v = [d[tag][b][0] / d[tag][b][1] for b in BLOCKS]
    ax.barh(y + (1 - i) * 0.27, v, height=0.25, color=col, label=lab)
    for yi, vi in zip(y + (1 - i) * 0.27, v):
        ax.text(vi + 0.05, yi, "%.2f" % vi, va="center", fontsize=8, color=INK2)
ax.axvline(1.0, color=INK, lw=1)
ax.set_yticks(y)
ax.set_yticklabels(["%s  (%d rows)" % (b.replace("J ", "J/ψ "), d["V0"][b][1]) for b in BLOCKS])
ax.set_xlabel("chi2 per row")
ax.set_xlim(0, 5.4)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, fontsize=9)
ax.set_title("Where the chi2 sits: total %.0f, %.0f, %.0f on 496 degrees of freedom"
             % tuple(d[t]["total"][0] for t, _, _ in SER), loc="left", fontsize=11, fontweight="bold", pad=64)
out = os.path.join(ROOT, "figures", "2026-12-03_rebuild")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "chi2_blocks.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")
