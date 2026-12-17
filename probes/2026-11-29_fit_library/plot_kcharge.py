"""Figure for kcharge.json: how much too wide the charge row was, and what the twelve numbers do."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
d = json.load(open(os.path.join(HERE, "kcharge.json"), encoding="utf-8"))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), facecolor=SURFACE, gridspec_kw={"wspace": 0.28,
                                                                                    "width_ratios": [1, 1.25]})
cells = [("Z %d" % v["cell"], v["ratio"]) for v in d["cells"]["Z"]] + \
        [("J/ψ %d" % v["cell"], v["ratio"]) for v in d["cells"][[k for k in d["cells"] if k != "Z"][0]]]
y = np.arange(len(cells))[::-1]
a.set_facecolor(SURFACE)
a.barh(y, [c[1] for c in cells], height=0.62, color=BLUE)
for yi, c in zip(y, cells):
    a.text(c[1] + 0.12, yi, "%.1f" % c[1], va="center", fontsize=9, color=INK2)
a.axvline(1.0, color=INK2, lw=1)
a.set_yticks(y)
a.set_yticklabels([c[0] for c in cells])
a.set_xlim(0, 10.6)
a.set_xlabel("charge-row error with Q2 = 0.01 / with the measured variance")
a.set_title("How much too wide the charge row was, per cell", loc="left", fontsize=11, fontweight="bold")
names = d["names"]
mv, sr = np.array(d["move_over_old_sigma"]), np.array(d["sigma_ratio"])
yy = np.arange(12)[::-1]
b.set_facecolor(SURFACE)
b.axvline(0, color=AXIS, lw=1)
b.errorbar(np.zeros(12), yy + 0.16, xerr=np.ones(12), fmt="o", color=MUTED, ms=5, lw=2, capsize=0,
           label="baseline (Q2 = 0.01)")
b.errorbar(mv, yy - 0.16, xerr=sr, fmt="o", color=ORANGE, ms=5, lw=2, capsize=0,
           label="charge row with the measured variance")
for yi, m, s in zip(yy, mv, sr):
    b.text(3.15, yi, "%+.2f   ×%.2f" % (m, s), va="center", fontsize=9, color=INK2)
b.text(3.15, 12.0, "move   error", fontsize=9, color=INK2, va="center")
b.set_yticks(yy)
b.set_yticklabels(names)
b.set_xlim(-2.8, 4.6)
b.set_ylim(-0.7, 12.5)
b.set_xlabel("value minus baseline, in units of the baseline error")
b.set_title("The twelve numbers", loc="left", fontsize=11, fontweight="bold")
b.legend(loc="lower left", bbox_to_anchor=(0.0, -0.27), ncol=2, frameon=False, fontsize=9)
for ax in (a, b):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
out = os.path.join(ROOT, "figures", "2026-12-03_charge_row")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "charge_row.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")
r = d["charge_rows"]
print("charge rows at the solution, measured:", ["%+.2f" % v for v in r["measured"]["solution"]])
print("charge rows at the solution, constant:", ["%+.2f" % v for v in r["constant"]["solution"]])
