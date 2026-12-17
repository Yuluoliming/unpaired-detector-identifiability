# -*- coding: utf-8 -*-
"""Figure: mean generated mass inside 81-101 GeV, full simulation's generator level minus our truth sample, per cell.
usage: python -B plot_ztw.py -> figures/2026-12-09_z_truth_window_means/window_mean_difference.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-09_z_truth_window_means")
os.makedirs(OUT, exist_ok=True)
j = json.load(open(os.path.join(HERE, "ztw.json"), encoding="utf-8"))
names = ["4", "8", "9", "13", "14"]
rows = [j["cells"][c] for c in names] + [j["five_cells"]]
labels = ["cell " + c for c in names] + ["five cells"]
x = np.arange(len(rows))
INK, MUTED, GRID, C1, C2 = "#1f2933", "#6b7785", "#d9dee3", "#b4552d", "#1c6e8c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.axhline(0.0, color=MUTED, lw=0.8)
ax.axhline(1e3 * j["shift_GeV_from_the_record"], color=C1, lw=0.8, ls=":")
ax.text(1.5, 1e3 * j["shift_GeV_from_the_record"] - 1.0, "peak offset 34.8 MeV (width convention)", color=C1, fontsize=7.5, ha="left", va="top")
ax.errorbar(x - 0.1, [r["difference_as_they_are_MeV"] for r in rows], yerr=[r["difference_err_MeV"] for r in rows], color=C1, marker="o", ms=5, lw=0, elinewidth=1.2,
            label="as they are")
ax.errorbar(x + 0.1, [r["difference_shift_removed_MeV"] for r in rows], yerr=[r["difference_err_MeV"] for r in rows], color=C2, marker="s", ms=5, lw=0, elinewidth=1.2,
            label="34.8 MeV taken off the full simulation's masses")
for xi, r in zip(x, rows):
    ax.text(xi + 0.18, r["difference_shift_removed_MeV"], "%+.1f" % r["difference_shift_removed_MeV"], fontsize=8, color=C2, va="center")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("mean mass in 81-101 GeV:\nfull simulation's generator minus ours (MeV)")
ax.set_title("Z truth: full simulation's generator level against ZTG1-r with weights A x T x U\n(probe; one implementation)", loc="left", fontsize=9.5, fontweight="bold")
ax.legend(frameon=False, fontsize=8, loc="center left")
ax.grid(axis="y", color=GRID, lw=0.6)
fig.tight_layout()
p = os.path.join(OUT, "window_mean_difference.png")
fig.savefig(p, dpi=140)
print(p)
