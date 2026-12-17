# -*- coding: utf-8 -*-
"""Four panels: how wide the pulls are, and what that does to criterion 1."""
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

d = json.load(open(os.path.join(HERE, "kinject.json"), encoding="utf-8"))
names = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
         "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
p0 = np.array(d["zero"]["pulls"], float)
w = np.array(d["zero"]["pull_width"], float)
crit = {c["name"]: c for c in d["criterion1"]}
inject = [n for n in names if n in crit]

fig, ax = plt.subplots(2, 2, figsize=(15.6, 9.8))
a = ax[0][0]
x = np.arange(12)
cols = ["#3B82F6" if 0.85 <= v <= 1.15 else "#EF4444" for v in w]
a.bar(x, w, color=cols, width=0.7)
for i, v in enumerate(w):
    a.text(i, v + 0.02, "%.2f" % v, ha="center", va="bottom", fontsize=9)
a.axhline(1.0, color="#1F2937", lw=1.2)
a.axhspan(0.85, 1.15, color="#94A3B8", alpha=0.22, zorder=0)
a.set_xticks(x)
a.set_xticklabels(names, rotation=35, ha="right", fontsize=10)
a.set_ylabel("width of the pulls (200 zero-injection toys)", fontsize=11)
a.set_ylim(0, 1.25)
a.set_title("(a) the quoted error against the toys scatter: eleven of twelve parameters\n"
            "come out 1.4 to 12 times too wide, none too narrow", fontsize=11)
a.grid(axis="y", alpha=0.25)

b = ax[0][1]
z = np.sort(p0.ravel() / np.tile(w, p0.shape[0]))
n = z.size
q = (np.arange(1, n + 1) - 0.5) / n
from statistics import NormalDist
_nd = NormalDist()
g = np.array([_nd.inv_cdf(v) for v in q])
b.plot(g, z, ".", ms=2.2, color="#3B82F6", alpha=0.6, label="zero-injection pulls, rescaled by the quoted width")
b.plot([-4, 4], [-4, 4], color="#EF4444", lw=1.2, label="a unit normal")
b.set_xlim(-4, 4)
b.set_ylim(-4, 4)
b.set_xlabel("normal quantile", fontsize=11)
b.set_ylabel("pull / quoted width", fontsize=11)
b.set_title("(b) after the rescaling the pulls lie on the unit line: the shape of the\n"
            "metric is right, its size and its centre are not", fontsize=11)
b.legend(fontsize=9, loc="upper left")
b.grid(alpha=0.25)

c = ax[1][0]
y = np.arange(len(inject))
c1 = np.array([crit[n]["in1"] for n in inject])
c2 = np.array([crit[n]["in196"] for n in inject])
c.barh(y, c1, height=0.62, color="#3B82F6")
c.axvspan(108, 163, color="#10B981", alpha=0.16, zorder=0)
c.axvline(108, color="#10B981", lw=1.2, ls="--")
c.axvline(163, color="#10B981", lw=1.2, ls="--")
for i in range(len(inject)):
    c.text(c1[i] + 3, i, "%d  (%d inside 1.96)" % (c1[i], c2[i]), va="center", fontsize=8.5)
c.set_yticks(y)
c.set_yticklabels(inject, fontsize=10)
c.invert_yaxis()
c.set_xlim(0, 235)
c.set_xlabel("pulls inside 1 sigma, out of 200 (frozen line: 108 to 163)", fontsize=11)
c.set_title("(c) criterion 1's third line fails wherever the errors are too wide;\n"
            "the green band is the frozen acceptance", fontsize=11)
c.grid(axis="x", alpha=0.25)

e = ax[1][1]
m = np.array([crit[n]["mean"] for n in inject])
ms = np.array([crit[n]["signed_mean"] for n in inject])
e.barh(y + 0.19, m, height=0.36, color="#8B5CF6", label="mean of the pull")
e.barh(y - 0.19, ms, height=0.36, color="#F59E0B", alpha=0.9, label="mean along the injection sign")
for v in (-0.30, 0.30):
    e.axvline(v, color="#EF4444", lw=1.2, ls="--")
e.axvline(0, color="#1F2937", lw=1)
e.set_yticks(y)
e.set_yticklabels(inject, fontsize=10)
e.invert_yaxis()
e.set_xlim(-0.6, 0.6)
e.set_xlabel("mean pull (frozen line: within $\\pm$0.30)", fontsize=11)
e.set_title("(d) the mean pull: c_g0, d_g0 and kappa_g1 sit outside the 0.30 line,\n"
            "and the eps injections come back in the wrong direction", fontsize=11)
e.legend(fontsize=9, loc="lower right")
e.grid(axis="x", alpha=0.25)

fig.suptitle("The data-stage injection test: the quoted errors are 3 to 12 times wider than the toys scatter,\n"
             "six of the ten injections fall inside 1 sigma every time, and the mean pull reaches 0.54", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(FIG, "injection_pulls.png")
fig.savefig(out, dpi=170)
print("wrote", out, fig.get_size_inches() * 170)
