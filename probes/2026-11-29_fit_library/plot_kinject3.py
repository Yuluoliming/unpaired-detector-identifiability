# -*- coding: utf-8 -*-
"""Figure for kinject3.json: the injection test on the one-prior baseline with the roster of five.

usage: python -B plot_kinject3.py   (writes figures/2026-12-02_prior_once/injection_roster_of_five.png)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-02_prior_once")
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
BAND = "#e9eef6"


def style(ax):
    ax.set_facecolor(SURFACE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = json.load(open(os.path.join(HERE, "kinject3.json"), encoding="utf-8"))
    names, z, crit = d["names"], d["zero"], d["criterion1"]
    n0 = d["nzero"]
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS,
                         "xtick.color": INK2, "ytick.color": MUTED, "text.color": INK})
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 7.6), facecolor=SURFACE,
                           gridspec_kw={"hspace": 0.52, "wspace": 0.22})
    x = np.arange(12)
    mean, width = np.array(z["pull_mean"]), np.array(z["pull_width"])
    a = ax[0, 0]
    style(a)
    a.axhspan(-0.30, 0.30, color=BAND, zorder=0)
    a.axhline(0, color=AXIS, lw=1)
    a.errorbar(x, mean, yerr=width / np.sqrt(n0), fmt="o", color=BLUE, ms=6, lw=1.5, capsize=0, zorder=3)
    a.set_xticks(x)
    a.set_xticklabels(names, rotation=40, ha="right")
    a.set_ylim(-0.45, 0.45)
    a.set_ylabel("mean pull", color=INK2)
    a.set_title("(a) No injection, %d fits: e = %.2f (line %.1f)" % (n0, z["e"], z["line_e"]),
                loc="left", fontsize=11)
    a.text(11.45, 0.315, "band ±0.30", ha="right", va="bottom", fontsize=8.5, color=INK2)

    b = ax[0, 1]
    style(b)
    b.axhline(1, color=AXIS, lw=1)
    b.errorbar(x, width, yerr=width / np.sqrt(2 * (n0 - 1)), fmt="o", color=BLUE, ms=6, lw=1.5, capsize=0, zorder=3)
    b.set_xticks(x)
    b.set_xticklabels(names, rotation=40, ha="right")
    b.set_ylim(0.75, 1.25)
    b.set_ylabel("pull width", color=INK2)
    b.set_title("(b) No injection: the quoted error against the scatter", loc="left", fontsize=11)

    rn = [r["name"] for r in crit]
    xr = np.arange(len(rn))
    c = ax[1, 0]
    style(c)
    c.axhspan(-0.30, 0.30, color=BAND, zorder=0)
    c.axhline(0, color=AXIS, lw=1)
    se = np.array([r["width"] / np.sqrt(r["n"]) for r in crit])
    c.errorbar(xr - 0.12, [r["mean"] for r in crit], yerr=se, fmt="o", color=BLUE, ms=7, lw=1.5, label="mean pull")
    c.errorbar(xr + 0.12, [r["signed_mean"] for r in crit], yerr=se, fmt="s", color=ORANGE, ms=6.5, lw=1.5,
               label="mean of sign × pull")
    c.set_xticks(xr)
    c.set_xticklabels(rn)
    c.set_xlim(-0.6, len(rn) - 0.4)
    c.set_ylim(-0.45, 0.45)
    c.set_ylabel("pull of the injected parameter", color=INK2)
    c.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    c.set_title("(c) Injected, %d per parameter: is the shift recovered" % crit[0]["n"], loc="left", fontsize=11)
    c.text(len(rn) - 0.45, -0.315, "band ±0.30", ha="right", va="top", fontsize=8.5, color=INK2)

    e = ax[1, 1]
    style(e)
    n = crit[0]["n"]
    e.axhspan(108 * n / 200, 163 * n / 200, color=BAND, zorder=0)
    e.axhline(175 * n / 200, color=MUTED, lw=1, ls=(0, (4, 3)))
    e.scatter(xr - 0.12, [r["in1"] for r in crit], s=60, color=BLUE, zorder=3, label="inside ±1 (band 108 to 163)")
    e.scatter(xr + 0.12, [r["in196"] for r in crit], s=55, marker="s", color=ORANGE, zorder=3,
              label="inside ±1.96 (at least 175)")
    for i, r in enumerate(crit):
        e.text(i - 0.12, r["in1"] + 4, str(r["in1"]), ha="center", fontsize=8.5, color=INK2)
        e.text(i + 0.12, r["in196"] + 4, str(r["in196"]), ha="center", fontsize=8.5, color=INK2)
    e.set_xticks(xr)
    e.set_xticklabels(rn)
    e.set_xlim(-0.6, len(rn) - 0.4)
    e.set_ylim(90, 215)
    e.set_ylabel("pulls out of %d" % n, color=INK2)
    e.legend(frameon=False, fontsize=9, loc="lower right")
    e.set_title("(d) Injected: coverage counts", loc="left", fontsize=11)

    v = d["verdict"]
    fig.suptitle("Data-stage injection test, prior counted once, roster of five: %s"
                 % ("all lines met" if v["e_pass"] and v["criterion1_pass"] else "NOT all lines met"),
                 fontsize=13, x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.005, "probe; protocol v2 (calibration likelihood without the theta and tail prior rows); truth "
             "kbase1.json; seeds from %d; not reviewed by a second session" % d["seed_base"], fontsize=8, color=MUTED)
    p = os.path.join(OUT, "injection_roster_of_five.png")
    fig.savefig(p, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print("wrote", p)


if __name__ == "__main__":
    main()
