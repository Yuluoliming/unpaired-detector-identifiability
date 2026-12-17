# -*- coding: utf-8 -*-
"""Closure pull means and widths under three metrics, and what the metric swap does to the data values."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "figures", "2026-11-29_fit_library")


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


def main():
    ney = load("kjoint_toy.json")
    fix = load("kjoint_toy_fixedvar.json")
    two = load("kjoint_toy_twopass.json")
    met = load("kmetric.json")
    names = [n.replace("_g", " g").replace("_", "_") for n in ney["names"]]
    labels = [n.replace("kappa", r"$\kappa$").replace("eps", r"$\varepsilon$") for n in ney["names"]]
    x = np.arange(12)
    fig, ax = plt.subplots(1, 3, figsize=(24, 6.6))

    a = ax[0]
    w = 0.27
    for k, (dat, lab, col) in enumerate([
            (ney, "Neyman denominator (adopted)", "#4C72B0"),
            (fix, "denominator frozen at the truth", "#DD8452"),
            (two, "two-pass (frozen at pass one)", "#55A868")]):
        a.bar(x + (k - 1) * w, dat["pull_mean"], w, label=lab, color=col)
    a.axhspan(-0.15, 0.15, color="0.85", zorder=0)
    a.axhline(0.0, color="0.3", lw=1)
    a.set_xticks(x); a.set_xticklabels(labels, rotation=45, ha="right")
    a.set_ylabel("pull mean over 200 toys")
    a.set_title("(a) the Neyman denominator carries +0.44 for c_g0 and -0.49 for kappa_g1\n"
                 "(grey band: +-0.15)", fontsize=13)
    a.legend(loc="lower left", fontsize=11)
    for i in (2, 7):
        a.annotate("%+.2f" % ney["pull_mean"][i], (x[i] - w, ney["pull_mean"][i]),
                   textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10)
        a.annotate("%+.2f" % fix["pull_mean"][i], (x[i], fix["pull_mean"][i]),
                   textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10, color="#8C4A1E")

    b = ax[1]
    for k, (dat, lab, col) in enumerate([
            (ney, "Neyman denominator (adopted)", "#4C72B0"),
            (fix, "denominator frozen at the truth", "#DD8452"),
            (two, "two-pass (frozen at pass one)", "#55A868")]):
        b.bar(x + (k - 1) * w, dat["pull_width"], w, label=lab, color=col)
    b.axhspan(0.85, 1.15, color="0.85", zorder=0)
    b.axhline(1.0, color="0.3", lw=1)
    b.set_xticks(x); b.set_xticklabels(labels, rotation=45, ha="right")
    b.set_ylabel("pull width, median|pull| / 0.6745")
    b.set_ylim(0, 1.65)
    b.set_title("(b) the width the metric inflates: 1.38 to 1.00 for c_g0, 1.31 to 1.01 for kappa_g1", fontsize=13)
    b.legend(loc="upper right", fontsize=11)
    for i in (2, 7):
        b.annotate("%.2f" % ney["pull_width"][i], (x[i] - w, ney["pull_width"][i]),
                   textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10)
        b.annotate("%.2f" % fix["pull_width"][i], (x[i], fix["pull_width"][i]),
                   textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10, color="#8C4A1E")

    c = ax[2]
    w2 = 0.38
    sz = np.array(met["res"]["Z"]["shift_over_sigma"])
    sj = np.array(met["res"]["J"]["shift_over_sigma"])
    c.bar(x - w2 / 2, sz, w2, label="Z (chi2 169.67 -> 168.99)", color="#8C8C8C")
    c.bar(x + w2 / 2, sj, w2, label="J/psi (chi2 440.23 -> 449.33)", color="#C25B2A")
    c.axhline(0.0, color="0.3", lw=1)
    c.axhline(1.0, color="0.6", ls=":"); c.axhline(-1.0, color="0.6", ls=":")
    c.set_xticks(x); c.set_xticklabels(labels, rotation=45, ha="right")
    c.set_ylabel("data value, frozen denominator minus adopted, in sigma")
    c.set_title("(c) on data only kappa_g1 moves (0.68 sigma); the rest by 0.22 or less", fontsize=12.5)
    c.legend(loc="upper left", fontsize=11)
    c.set_ylim(-1.1, 1.1)
    for i in range(12):
        if abs(sj[i]) >= 0.1:
            c.annotate("%+.2f" % sj[i], (x[i] + w2 / 2, sj[i]), textcoords="offset points", xytext=(0, 4),
                       ha="center", fontsize=10)
        if abs(sz[i]) >= 0.1:
            c.annotate("%+.2f" % sz[i], (x[i] - w2 / 2, sz[i]), textcoords="offset points", xytext=(0, -12),
                       ha="center", fontsize=10)

    fig.suptitle("The control-bin denominator is the estimator half of the joint closure's two pull offsets",
                 fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "closure_metric.png")
    fig.savefig(out, dpi=100)
    print("wrote", out)


if __name__ == "__main__":
    main()