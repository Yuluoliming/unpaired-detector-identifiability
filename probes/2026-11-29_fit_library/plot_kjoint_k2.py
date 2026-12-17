# -*- coding: utf-8 -*-
"""Figure: the joint fit with a freed background shape.

(a) the twelve parameters' joint shifts (units of the joint linear fit's sigma), with the two
    per-resonance quadratic shifts marked;
(b) the chi2 ladder: sum of the per-resonance fits against the joint fit, linear and quadratic --
    the cost of sharing one theta drops from 6.09 to 3.45 when the background shape is freed;
(c) how much freeing the shape inflates the joint errors.

usage: python -B plot_kjoint_k2.py   (writes figures/2026-11-29_fit_library/joint_shape.png)
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "savefig.dpi": 170})

q = json.load(open(os.path.join(HERE, "kjoint_k2.json"), encoding="utf-8"))
k = json.load(open(os.path.join(HERE, "kjoint.json"), encoding="utf-8"))
names = k["names"]
sh = np.array(q["shift_over_sigma_linear"])
sJ = np.array(q["shift_over_sigma_quad_per_res"]["J"])
sZ = np.array(q["shift_over_sigma_quad_per_res"]["Z"])
ratio = np.array(q["sigma"])[:12] / np.array(k["sigma_theta"])
x = np.arange(12)

fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.9))

a = ax[0]
a.bar(x, sh, 0.62, color="#3B82F6", alpha=0.9, label="joint, shape freed")
a.plot(x, sJ, "v", color="#F59E0B", ms=6.5, label="J/psi alone (k2 free)")
a.plot(x, sZ, "s", color="#10B981", ms=5.6, label="Z alone (k2 free)")
a.axhline(0, color="k", lw=0.8)
for y, ls in ((1, ":"), (-1, ":")):
    a.axhline(y, color="#94A3B8", ls=ls, lw=1)
a.set_xticks(x)
a.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
a.set_ylabel("shift, in the joint linear fit's sigma")
a.set_title("(a) freeing the shape moves the shared parameters\nby up to 1.5 sigma (dotted: +-1)")
a.legend(fontsize=8, loc="upper right", framealpha=0.95, ncol=1)
a.set_ylim(-2.0, 1.6)
a.grid(alpha=0.15, axis="y")

b = ax[1]
lab = ["per resonance\n(linear)", "joint\n(linear)", "per resonance\n(quadratic)", "joint\n(quadratic)"]
val = np.array([q["chi2_linear_per_res_sum"], q["chi2_linear_joint"],
                q["chi2_quad_per_res_sum"], q["chi2_sol"]])
col = ["#CBD5E1", "#94A3B8", "#CBD5E1", "#3B82F6"]
for i, v in enumerate(val):
    b.vlines(i, 545, v, color=col[i], lw=2.2)
    b.plot([i], [v], "o", color=col[i], ms=9)
    b.text(i + 0.10, v + 0.5, "%.1f" % v, ha="left", fontsize=9)
b.set_ylim(545, 628)
b.set_xlim(-0.55, 3.55)
b.set_xticks(np.arange(4))
b.set_xticklabels(lab, fontsize=9)
b.set_ylabel("chi2_sol (rows fixed within each pair)")
b.annotate("cost of sharing theta", xy=(0.55, 612.0), xytext=(1.55, 597.0),
           arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.2), fontsize=8.5, color="#EF4444")
b.text(1.62, 616.5, "+6.09", color="#EF4444", fontsize=9)
b.annotate("", xy=(2.55, 558.5), xytext=(3.0, 556.0),
           arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.2))
b.text(2.62, 562.5, "+3.45", color="#EF4444", fontsize=9)
b.set_title("(b) sharing one theta costs 6.09 units with the linear\nbackground, 3.45 with a freed shape")
b.grid(alpha=0.15, axis="y")

c = ax[2]
c.bar(x, ratio, 0.62, color=["#8B5CF6" if r > 1.15 else "#C4B5FD" for r in ratio], alpha=0.95)
c.axhline(1.0, color="k", lw=0.8)
c.set_xticks(x)
c.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
c.set_ylabel("sigma(joint, shape free) / sigma(joint, linear)")
c.set_title("(c) the two kappas' joint errors grow by 38 and 53 per cent;\nthe rest by at most 21")
c.set_ylim(0.9, 1.65)
for i, r in enumerate(ratio):
    c.text(i, r + 0.015, "%.2f" % r, ha="center", fontsize=7.5)
c.grid(alpha=0.15, axis="y")

fig.suptitle("The joint fit with the background shape freed: the shape systematic is not bounded by the "
             "per-resonance shifts", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = os.path.join(FIG, "joint_shape.png")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
