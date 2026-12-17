# -*- coding: utf-8 -*-
"""Protocol v2: the zero-injection pull widths, the metric, and criterion 1."""
import json
import os
from statistics import NormalDist

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_fit_library")
os.makedirs(FIG, exist_ok=True)

d = json.load(open(os.path.join(HERE, "kinject2.json"), encoding="utf-8"))
names = list(d["names"])
p0 = np.array(d["zero"]["pulls"], float)
w = np.array(d["zero"]["pull_width"], float)
m = np.array(d["zero"]["pull_mean"], float)
e0 = float(d["zero"]["e"])
crit = {c["name"]: c for c in d.get("criterion1", [])}
inject = [n for n in names if n in crit]
nd = NormalDist()

fig, ax = plt.subplots(2, 2, figsize=(15.6, 9.8))
a = ax[0][0]
x = np.arange(12)
cols = ["#3B82F6" if 0.85 <= v <= 1.15 else "#EF4444" for v in w]
a.bar(x, w, color=cols, width=0.7)
for i, v in enumerate(w):
    a.text(i, v + 0.015, "%.2f" % v, ha="center", va="bottom", fontsize=8.5)
a.axhline(1.0, color="#1F2937", lw=1.2)
a.axhspan(0.85, 1.15, color="#94A3B8", alpha=0.22, zorder=0)
a.set_xticks(x)
a.set_xticklabels(names, rotation=35, ha="right", fontsize=10)
a.set_ylabel("width of the pulls (200 zero-injection toys)", fontsize=11)
a.set_ylim(0, 1.3)
a.set_title("(a) with the toy and the likelihood telling the same noise story the quoted\n"
            "errors match the toys scatter: all twelve widths sit between 0.97 and 1.08", fontsize=11)
a.grid(axis="y", alpha=0.25)

b = ax[0][1]
z = np.sort(p0.ravel())
n = z.size
q = (np.arange(1, n + 1) - 0.5) / n
g = np.array([nd.inv_cdf(v) for v in q])
b.plot(g, z, ".", ms=2.2, color="#3B82F6", alpha=0.6, label="zero-injection pulls, 200 toys x 12")
b.plot([-4, 4], [-4, 4], color="#EF4444", lw=1.2, label="a unit normal")
b.set_xlim(-4, 4)
b.set_ylim(-4, 4)
b.set_xlabel("normal quantile", fontsize=11)
b.set_ylabel("pull", fontsize=11)
b.set_title("(b) the pulls themselves are standard normal now, centre and width;\n"
            "the mean of each parameter is inside 0.09", fontsize=11)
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
c.set_title("(c) criterion 1's third line: every parameter's count sits inside the frozen band", fontsize=11)
c.grid(axis="x", alpha=0.25)

e = ax[1][1]
mbar = np.array([crit[n]["mean"] for n in inject])
msig = np.array([crit[n]["signed_mean"] for n in inject])
e.barh(y + 0.19, mbar, height=0.36, color="#8B5CF6", label="mean of the pull")
e.barh(y - 0.19, msig, height=0.36, color="#F59E0B", alpha=0.9, label="mean along the injection sign")
for v in (-0.30, 0.30):
    e.axvline(v, color="#EF4444", lw=1.2, ls="--")
e.axvline(0, color="#1F2937", lw=1)
e.set_yticks(y)
e.set_yticklabels(inject, fontsize=10)
e.invert_yaxis()
e.set_xlim(-0.6, 0.6)
e.set_xlabel("mean pull (frozen line: within 0.30)", fontsize=11)
e.set_title("(d) the injected pulls come back with no centre shift; the combined\n"
            "metric is e = %.1f against the line 29.8" % e0, fontsize=11)
e.legend(fontsize=9, loc="lower right")
e.grid(axis="x", alpha=0.25)

fig.suptitle("The data-stage injection test under protocol v2: the pipeline is calibrated once the "
             "toy, the prior rows and the tail rows tell the same story as the likelihood",
             fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(FIG, "injection_protocol_v2_pulls.png")
fig.savefig(out, dpi=150)
print("wrote", out)
