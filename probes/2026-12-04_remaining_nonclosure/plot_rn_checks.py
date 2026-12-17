# -*- coding: utf-8 -*-
"""Figure: where the Z's wing excess sits, and two things it is not (probe).

Reads rn_z_regions.json, rn_z_truth_shape.json, rn_z_kernel_vs_fullsim.json; writes
figures/2026-12-04_remaining_nonclosure/z_wing_excess_checks.png.  usage: python -B plot_rn_checks.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-12-04_remaining_nonclosure")
BLUE, ORANGE, GREEN, MUTE, SURF, INK, INK2, GRID, BAND = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
J = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
reg, tru, ker = J("rn_z_regions.json"), J("rn_z_truth_shape.json"), J("rn_z_kernel_vs_fullsim.json")
R7 = reg["regions"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.9), layout="constrained", facecolor=SURF)


def dress(a, title, ylabel):
    a.set_facecolor(SURF)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.axhline(0, color=INK2, lw=0.9)
    a.axvspan(0.5, 5.5, color=BAND, zorder=0)
    a.set_xticks(range(len(R7)))
    a.set_xticklabels(R7)
    a.set_xlabel("dimuon mass region (GeV); shaded: the frozen window 81-101")
    a.set_ylabel(ylabel)
    a.set_title(title, fontsize=9.5, fontweight="bold", color=INK, loc="left")


def pts(a, tab, dx, color, label, marker="o"):
    y = np.array([100 * (tab[r][0] - 1) for r in R7])
    e = np.array([100 * tab[r][1] for r in R7])
    a.errorbar(np.arange(len(R7)) + dx, y, e, fmt=marker, color=color, ms=5, lw=1.3, label=label, mec=SURF, mew=0.8)


s = reg["models"]["zh"]["sums"]
pts(ax[0], s["4+9"], -0.18, BLUE, "mean pT > 40 GeV, mean $|\eta|$ < 1.2 (cells 4 + 9)")
pts(ax[0], reg["models"]["zh"]["cells"]["14"], 0.0, GREEN, "mean pT > 40 GeV, $|\eta|$ 1.2-1.8 (cell 14)", "s")
pts(ax[0], s["8+13"], 0.18, ORANGE, "mean pT 15-40 GeV (cells 8 + 13)", "D")
dress(ax[0], "(a) data: the excess is at 97-101 GeV in the high-pT central cells", "(data $-$ background) / model $-$ 1  (%)")
ax[0].annotate("+3.5 $\pm$ 0.5 %", (4.82, 3.47), (2.6, 3.9), color=BLUE, fontsize=9, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
ax[0].legend(frameon=False, fontsize=8, loc="upper left")
ax[0].set_ylim(-2.2, 5.2)

f5 = tru["five_cells"]
t7 = lambda tab: {r: tab[r] for r in R7}
pts(ax[1], t7(f5["all_over_ours_weighted"]), -0.12, MUTE, "as generated")
pts(ax[1], t7(f5["all_shifted_over_ours_weighted"]), 0.12, BLUE, "full simulation's masses moved by the measured offset")
dress(ax[1], "(b) truth: the full simulation's generator is the narrower one", "full simulation's generator / our truth sample $-$ 1  (%)")
off = tru["offset_GeV"]
ax[1].text(0.03, 0.05, "peak offset %.1f $\pm$ %.1f MeV (full simulation higher);\nits Z width is the smaller: wings $-$2 to $-$5 %%, peak +1.1 %%" % (1e3 * off["full_simulation_minus_ours"], 1e3 * off["error"]),
           transform=ax[1].transAxes, fontsize=8, color=INK2)
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
ax[1].set_ylim(-6.5, 3.2)

k = ker["sums"]
pts(ax[2], k["val_test.on"]["4+9"], -0.18, BLUE, "full simulation's reconstruction / kernel: val + test")
pts(ax[2], k["train.on"]["4+9"], 0.0, MUTE, "the same, kernel's training rows", "s")
pts(ax[2], s["4+9"], 0.18, ORANGE, "data / model (panel a)", "D")
dress(ax[2], "(c) response: the kernel is not short of that wing (cells 4 + 9)", "ratio of the shares inside 81-101 $-$ 1  (%)")
ax[2].legend(frameon=False, fontsize=8, loc="upper left")
ax[2].set_ylim(-5.5, 6.5)
fig.suptitle("Z, 97-101 GeV: the data's excess is not the truth line shape and not a defect of the kernel (probe; sandbox numbers)", fontsize=11, fontweight="bold", color=INK)
os.makedirs(FIG, exist_ok=True)
p = os.path.join(FIG, "z_wing_excess_checks.png")
fig.savefig(p, dpi=120, facecolor=SURF)
print("wrote", p)
