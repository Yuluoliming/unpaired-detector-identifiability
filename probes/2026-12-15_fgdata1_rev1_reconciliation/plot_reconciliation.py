# -*- coding: utf-8 -*-
"""Figure of the reconciliation of FGDATA1 and FGDATA1-REV1.  Reads reconciliation.json only.
usage: python -B plot_reconciliation.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-15_fgdata1_rev1_reconciliation")
sys.stdout.reconfigure(encoding="utf-8")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"


def main():
    r = json.load(open(os.path.join(HERE, "reconciliation.json"), encoding="utf-8"))
    s1, s2, s9 = r["S1_qdata"], r["S2_solve"], r["S9_verdict"]
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.1), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # (a) the 32 pulls
    line = 3.906
    a.axhspan(line, 5, color="#f3f3f3", lw=0)
    a.axhspan(-5, -line, color="#f3f3f3", lw=0)
    a.axvspan(line, 5, color="#f3f3f3", lw=0)
    a.axvspan(-5, -line, color="#f3f3f3", lw=0)
    a.plot([-5, 5], [-5, 5], color=MUTED, lw=1, zorder=1)
    for name, lab, col, mk in (("psi2S", r"$\psi(2S)$, 14 tests", BLUE, "o"), ("Ups", r"$\Upsilon$ lines, 18 tests", ORANGE, "s")):
        p = np.array([t["pull"] for t in s9["tests"] if t["test"].startswith(name)])
        a.plot(p[:, 0], p[:, 1], mk, ms=7, mfc=col, mec="white", mew=1.0, label=lab, zorder=3)
    a.set_xlim(-4.6, 4.6)
    a.set_ylim(-4.6, 4.6)
    a.set_aspect("equal")
    a.set_xlabel("pull in FGDATA1")
    a.set_ylabel("pull in FGDATA1-REV1")
    a.set_title("(a) The 32 tests of G4", loc="left", fontsize=10, color=INK)
    a.text(0.0, 4.22, "fails (|pull| > 3.906)", ha="center", va="center", fontsize=8, color=MUTED)
    a.text(-3.7, 2.9, "largest |pull|: 1.962 and 1.985\nlargest difference: 0.057", fontsize=8, color=INK, va="center")
    a.legend(loc="lower right", frameon=False, fontsize=8)
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)

    # (b) largest difference of each compared quantity, in units of the line it is held to
    L = r["lines"]
    act = s2["solutions"]["active (mass rows only)"]["largest_difference_of_the_216_readings_in_posterior_errors"]
    wch = s2["solutions"]["main with charge rows, prior (C)"]["largest_difference_of_the_216_readings_in_posterior_errors"]
    chi = max(x["largest_relative_difference"] for x in s2["chi2_blocks"].values())
    items = [
        ("sums over the data rows", s1["largest_relative_difference_of_the_sums"] / L["sums"]),
        (r"$X_{\rm data}$ (4 row definitions)", max(x["relative"] for x in s2["X"].values()) / L["chi2_relative"]),
        (r"six $\chi^2$ blocks", chi / L["chi2_relative"]),
        ("216 readings, adopted fields", act / L["readings_posterior_errors"]),
        ("216 readings, with charge rows", wch / L["readings_posterior_errors"]),
        (r"32 values: $\delta$", s9["summary"]["largest_difference_value"]["delta_1e-4"] / L["delta_1e-4"]),
        (r"32 values: $s$", s9["summary"]["largest_difference_value"]["s"] / L["s"]),
        (r"their statistical errors: $\delta$", s9["summary"]["largest_difference_stat"]["delta_1e-4"] / L["delta_1e-4"]),
        (r"their statistical errors: $s$", s9["summary"]["largest_difference_stat"]["s"] / L["s"]),
    ]
    y = np.arange(len(items))[::-1]
    v = np.array([x for _, x in items])
    b.hlines(y, 1e-8, v, color=GRID, lw=2, zorder=1)
    b.plot(v, y, "o", ms=8, mfc=BLUE, mec="white", mew=1.0, zorder=3)
    b.axvline(1.0, color=INK, lw=1.2)
    b.text(0.72, len(items) - 0.35, "line", ha="right", va="center", fontsize=8, color=INK)
    for yi, vi in zip(y, v):
        b.text(vi * 1.9, yi, "%.0e" % vi, va="center", ha="left", fontsize=8, color=MUTED)
    b.set_xscale("log")
    b.set_xlim(1e-7, 4)
    b.set_ylim(-0.7, len(items) - 0.1)
    b.set_yticks(y)
    b.set_yticklabels([n for n, _ in items])
    b.set_xlabel("largest difference between the two runs,\ndivided by the line written before REV1 ran")
    b.set_title("(b) Everything that must agree", loc="left", fontsize=10, color=INK)
    b.grid(axis="x", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    for ax in (a, b):
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    fig.text(0.01, 0.005, "The posterior term of each pull comes from 20 random draws with different seeds in the two runs; that is what moves the points in (a) off the diagonal by at most 0.057.",
             fontsize=7.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "reconciliation.png")
    fig.savefig(p, dpi=170, facecolor="white")
    print(p)
    for n, x in items:
        print("%-45s %.2e" % (n, x))


if __name__ == "__main__":
    main()
