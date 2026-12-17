# -*- coding: utf-8 -*-
"""Figure of sb_run.json: the step factor of every iteration of the nine two-pass solves with the new bookkeeping,
and the size of one more full Gauss-Newton step at each end point against the safety valve.  PROBE."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-12-10_solver_bookkeeping")
R = json.load(open(os.path.join(HERE, "sb_run.json"), encoding="utf-8"))
INK, MUTED, RED = "#222222", "#666666", "#B2182B"
NAME = {"record": "without the rule", "main_n2.0": "main configuration (2 sigma68)", "main_n1.5": "window 1.5 sigma68", "main_n2.5": "window 2.5 sigma68",
        "main_frozen": "frozen window", "noweight": "Z pass weight off", "kss1.5": "same-sign factor 1.5", "kss2.0": "same-sign factor 2.0", "dxy": "|dxy| < 0.05 cm"}
LAMS = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]
LAB = ["1", "1/2", "1/4", "1/8", "1/16", "1/32"]
CMAP = ListedColormap(["#E8F1F8", "#BFD9EC", "#8FBCDD", "#5C9BC9", "#2F78B0", "#0B4F8A"])     # one hue, light = full step
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": INK})

solves = []
for run, s in R["runs"].items():
    for tag, rec in (("pass 1", s["pass_1"]["solver"]), ("pass 2", s["solver"])):
        solves.append((run, tag, rec))
nmax = max(rec["iterations_done"] for _, _, rec in solves)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.6, 7.4), gridspec_kw={"width_ratios": [1.25, 1.0]}, sharey=True)
grid = np.full((len(solves), nmax), np.nan)
for i, (_, _, rec) in enumerate(solves):
    for j, it in enumerate(rec["iterations"]):
        grid[i, j] = LAMS.index(it["lam"])
a1.imshow(np.ma.masked_invalid(grid), cmap=CMAP, vmin=-0.5, vmax=5.5, aspect="auto", extent=(0.5, nmax + 0.5, len(solves) - 0.5, -0.5))
for i, (_, _, rec) in enumerate(solves):
    for j, it in enumerate(rec["iterations"]):
        if it["all_five_trials_failed"]:
            a1.plot([j + 1], [i], marker="x", color="white", ms=7, mew=2.0)
        if it["objective_rose"]:
            a1.plot([j + 1], [i], marker="o", mfc="none", mec=RED, ms=13, mew=1.4)
    a1.text(rec["iterations_done"] + 0.65, i, "%d" % rec["iterations_done"], va="center", fontsize=8.5, color=MUTED)
for k in range(1, len(solves)):
    a1.axhline(k - 0.5, color="white", lw=2.0 if k % 2 == 0 else 0.6)
for k in range(1, nmax):
    a1.axvline(k + 0.5, color="white", lw=0.6)
a1.set_yticks(range(len(solves)))
a1.set_yticklabels(["%s, %s" % (NAME[run], tag) for run, tag, _ in solves], fontsize=9)
a1.set_xticks(range(1, nmax + 1))
a1.set_xlim(0.5, nmax + 1.6)
a1.set_xlabel("iteration")
a1.tick_params(axis="y", length=0)
a1.set_title("(a) step factor of every iteration (number at the end: iterations done)", fontsize=10.5, loc="left")
h = [plt.Rectangle((0, 0), 1, 1, fc=CMAP(k), ec="none", label=LAB[k]) for k in range(6)]
h.append(plt.Line2D([], [], marker="x", color="#0B4F8A", ls="none", ms=7, mew=2.0, label="all five trials failed: the 1/32 point is taken and now evaluated"))
h.append(plt.Line2D([], [], marker="o", mfc="none", mec=RED, ls="none", ms=11, mew=1.4, label="objective at the point taken is above the one before"))
a1.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False, fontsize=8.5, columnspacing=1.2, handlelength=1.2)

VALVE = R["valve"]
for i, (run, tag, rec) in enumerate(solves):
    v = rec["end_point"]["full_step_in_posterior_errors"]
    a2.plot([1e-4, v], [i, i], color="#D9D9D9", lw=1.0, zorder=1)
    a2.plot([v], [i], "o", ms=7.5 if tag == "pass 2" else 6.0, mfc="#0072B2" if tag == "pass 2" else "white", mec="#0072B2" if tag == "pass 1" else "white", mew=1.2, zorder=3)
    a2.text(v * 1.22, i, "%.4f" % v, va="center", fontsize=8.5, color=INK)
a2.axvline(VALVE, color=RED, lw=1.2, ls="--")
a2.text(VALVE * 1.08, len(solves) - 0.7, "safety valve %.2f:\nabove it, the solve\nis not used\nas a reading" % VALVE, fontsize=8.5, color=INK, ha="left", va="bottom")
a2.set_xscale("log")
a2.set_xlim(1e-4, 0.3)
a2.set_xlabel("largest move among the 216 readings [posterior errors]")
a2.grid(axis="x", color="#E6E6E6", lw=0.7)
a2.tick_params(axis="y", length=0)
a2.set_title("(b) one more full Gauss-Newton step at the end point (filled: pass 2)", fontsize=10.5, loc="left")
fig.suptitle("Fine-grid solve with the bookkeeping decided on 2026-12-10 (probe): the nine stored solves rerun; every solution reproduced within 3e-12 posterior errors",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.0, 1, 0.955))
os.makedirs(FIG, exist_ok=True)
fig.savefig(os.path.join(FIG, "solver_bookkeeping.png"), dpi=130)
print("figure written:", os.path.join(FIG, "solver_bookkeeping.png"))
