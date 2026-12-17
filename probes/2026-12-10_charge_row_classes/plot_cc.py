# -*- coding: utf-8 -*-
"""The table of cc_classes.json as one figure with the class definitions spelled out.  PROBE (arithmetic, not solves).
usage: python -B plot_cc.py -> figures/2026-12-10_charge_row_classes/class_definitions_labelled.png"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R = json.load(open(os.path.join(HERE, "cc_classes.json"), encoding="utf-8"))["results"]
ORDER = [("A0-model", "existing:\nsofter muon\nbelow / above\n30 GeV"), ("A1", "softer muon pT\nin 4 classes"), ("A2", "mu+ pT\nin 4 classes"),
         ("A4", "softer 30 GeV\nx phi* in 2"), ("A3", "softer 30 GeV\nx pair pT in 2"), ("A5", "softer 30 GeV\nx pair pT in 4"), ("A6", "pair pT\nin 4 classes")]
SHAPES = [("endcap", "slope in 1/pT, endcap only", "#009E73", "^"), ("slope", "slope in 1/pT, all eta", "#0072B2", "o"), ("step35", "step below 35 GeV", "#E69F00", "v"),
          ("step40", "step below 40 GeV", "#D55E00", "s"), ("step45", "step below 45 GeV", "#CC79A7", "D")]
INK = "#222222"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15.5, 5.4), gridspec_kw={"width_ratios": [3.2, 1.0]})
x = np.arange(len(ORDER))
for key, lab, col, mk in SHAPES:
    y = [1e4 * R[k][key]["fake_d_at_0.9"] for k, _ in ORDER]
    a1.plot(x, y, mk + "-", color=col, ms=7.5, mec="white", mew=1.1, lw=1.2, label=lab)
    if key != "step45":
        a1.annotate("%.1f" % y[0] if key != "step40" else "%.1f (40), %.1f (45)" % (y[0], 1e4 * R[ORDER[0][0]]["step45"]["fake_d_at_0.9"]), (x[0], y[0]),
                    textcoords="offset points", xytext=(-9, 0), ha="right", va="center", fontsize=8.5, color=col)
    a1.annotate("%.1f" % y[-1], (x[-1], y[-1]), textcoords="offset points", xytext=(9, 0), ha="left", va="center", fontsize=8.5, color=col)
a1.axhline(10.0, color="#B2182B", lw=1.1, ls="--")
a1.text(len(ORDER) - 0.55, 10.4, "line for d: 1e-3", color="#B2182B", fontsize=9, ha="right", va="bottom")
a1.set_yscale("log")
a1.set_yticks([2, 3, 5, 10, 20, 30])
a1.set_yticklabels(["2", "3", "5", "10", "20", "30"])
a1.set_xticks(x)
a1.set_xticklabels([lab for _, lab in ORDER], fontsize=9)
a1.set_xlim(-1.25, len(ORDER) - 0.25)
a1.set_ylabel("fake common d missed by the alarm 1 time in 10  [1e-4]")
a1.grid(axis="y", color="#E6E6E6", lw=0.8)
a1.legend(loc="upper right", frameon=False, fontsize=9, title="efficiency of mu+ times 1 + a x ...", title_fontsize=9)
a1.set_title("(a) how large a fake d each shape can hide, by class definition of the charge rows", fontsize=10.5, loc="left")
sd = [1e4 * R[k]["sigma_d"] for k, _ in ORDER]
a2.barh(x, sd, color="#9A9A9A", height=0.6)
for xi, v in zip(x, sd):
    a2.text(v + 0.03, xi, "%.2f" % v, va="center", fontsize=9, color=INK)
a2.set_yticks(x)
a2.set_yticklabels([lab.replace("\n", " ") for _, lab in ORDER], fontsize=8.5)
a2.invert_yaxis()
a2.set_xlim(0, 2.0)
a2.set_xlabel("statistical error of the common d  [1e-4]")
a2.set_title("(b) what the classes cost or gain", fontsize=10.5, loc="left")
fig.suptitle("Charge rows: arithmetic on model pairs (probe; one-parameter fit of the common d, no solves, no noise runs; sub-agent's computation, table read off cc_classes.json)",
             fontsize=10.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = os.path.join(ROOT, "figures", "2026-12-10_charge_row_classes", "class_definitions_labelled.png")
fig.savefig(out, dpi=130)
print("figure written:", out)
