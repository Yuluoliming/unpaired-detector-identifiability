# -*- coding: utf-8 -*-
"""Two panels: the tail the model is missing, and what it does to the twelve numbers."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
os.makedirs(FIG, exist_ok=True)

d = json.load(open(os.path.join(HERE, "kwin_tail.json"), encoding="utf-8"))
cells = [2, 3, 7, 8, 12, 13, 17, 18]
delta = [d["delta_MeV"][str(c)] for c in cells]
runs = d["runs"]
names = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]

fig, ax = plt.subplots(1, 2, figsize=(15.6, 5.4), gridspec_kw={"width_ratios": [1.0, 1.45]})
a = ax[0]
ipt = {2: 2, 3: 3, 7: 2, 8: 3, 12: 2, 13: 3, 17: 2, 18: 3}
col = {2: "#3B82F6", 3: "#F59E0B"}
x = np.arange(len(cells))
for i, c in enumerate(cells):
    a.bar(x[i], delta[i], color=col[ipt[c]], width=0.7)
    a.text(x[i], delta[i] + 0.12, "%+.1f" % delta[i], ha="center", va="bottom", fontsize=10)
a.set_xticks(x)
a.set_xticklabels(["%d\n(ipt %d)" % (c, ipt[c]) for c in cells], fontsize=10)
a.set_ylabel("tail the model is missing $\\Delta_c$ [MeV]", fontsize=12)
a.set_ylim(0, 8.4)
a.set_title("(a) $\\Delta_c$ from the core-minus-wide means: 2.5 to 6.8 MeV,\n"
            "larger in the four $|\\eta|$ 1.2-2.4 cells (orange)", fontsize=12)
a.axhline(0, color="#333333", lw=1)
a.grid(axis="y", alpha=0.25)

b = ax[1]
mv = np.array(runs["model_tail_added"]["move_over_sigma"])
mm = np.array(runs["mirror"]["move_over_sigma"])
y = np.arange(len(names))
b.barh(y + 0.19, mv, height=0.36, color="#3B82F6", label="model tail added (physical direction)")
b.barh(y - 0.19, mm, height=0.36, color="#F59E0B", alpha=0.85, label="its mirror (sign check)")
for i in range(len(names)):
    for v, off in ((mv[i], 0.19), (mm[i], -0.19)):
        b.text(v + (0.06 if v >= 0 else -0.06), i + off, "%+.2f" % v, va="center",
               ha="left" if v >= 0 else "right", fontsize=8.5)
b.set_yticks(y)
b.set_yticklabels(names, fontsize=11)
b.invert_yaxis()
for v in (-2, -1, 1, 2):
    b.axvline(v, color="#94A3B8", ls=":" if abs(v) == 1 else "--", lw=1)
b.axvline(0, color="#333333", lw=1)
b.set_xlabel("shift of the parameter in units of its statistical error", fontsize=12)
b.set_xlim(-3.6, 3.6)
b.set_title("(b) the two $a$'s move by 2.7$\\sigma$, everything else by $\\leq$ 2.0$\\sigma$;\n"
            "the size is the same in both directions, so it is a sensitivity, not a fit", fontsize=12)
b.legend(fontsize=9, loc="lower right")
b.grid(axis="x", alpha=0.25)

fig.suptitle("The low-mass tail the kernel is missing is a 2.7 sigma statement about the two a's", fontsize=15)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = os.path.join(FIG, "low_mass_tail.png")
fig.savefig(out, dpi=170)
print("wrote", out, fig.get_size_inches() * 170)
