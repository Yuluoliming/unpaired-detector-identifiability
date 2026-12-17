# -*- coding: utf-8 -*-
"""Figure: what the psi(2S) background does to the two numbers 8.6 compares."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-11-29_psi2s_bg_norm")
POLE = 3.6861


def main():
    d = json.load(open(os.path.join(HERE, "data_window.json"), encoding="utf-8"))
    cells = list(d["cells"].keys())
    key = lambda c: (int(c) // 5, int(c) % 5)
    cells.sort(key=key)
    lab = ["cell %s" % c for c in cells]
    x = np.arange(len(cells))
    lin = [d["cells"][c]["lin"] for c in cells]
    quad = [d["cells"][c]["quad"] for c in cells]
    mu = np.array([1e3 * (v["mu_s"] - POLE) for v in lin])
    se = np.array([1e3 * v["se_mu_s"] for v in lin])
    muq = np.array([1e3 * (v["mu_s"] - POLE) for v in quad])
    dm = muq - mu
    bshare = np.array([v["bg_var_share"] for v in lin])
    vratio = np.array([v["var_s_over_var_os"] for v in lin])

    fig = plt.figure(figsize=(13.4, 4.6), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=(1.25, 1.0, 1.0), left=0.055, right=0.985, top=0.80,
                          bottom=0.16, wspace=0.30)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    a = axes[0]
    a.axhline(0.0, color="0.55", lw=0.9)
    a.errorbar(x - 0.10, mu, yerr=se, fmt="o", ms=5.5, color="#3B6FA8", ecolor="#3B6FA8",
               elinewidth=1.1, capsize=2.5, label="linear k, statistical error", zorder=3)
    a.plot(x + 0.10, muq, "s", ms=6.0, mfc="none", mec="#D9822B", mew=1.4, label="quadratic k", zorder=3)
    for i in range(len(cells)):
        a.plot([x[i] - 0.10, x[i] + 0.10], [mu[i], muq[i]], color="0.6", lw=0.8, zorder=2)
    a.set_xticks(x)
    a.set_xticklabels(lab, rotation=35, ha="right", fontsize=8.5)
    a.set_ylabel("signal window mean minus the pole, MeV", fontsize=10)
    a.set_title("(a) the window mean after subtracting the background", fontsize=10.5)
    a.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
    a.grid(axis="y", alpha=0.25)

    b = axes[1]
    r = [abs(dm[i]) / max(se[i], 1e-9) for i in range(len(cells))]
    cols = ["#C0392B" if v > 1.0 else "#3B6FA8" for v in r]
    b.bar(x, r, color=cols, width=0.66)
    b.axhline(1.0, color="0.35", ls="--", lw=1.0)
    b.set_yscale("log")
    b.set_xticks(x)
    b.set_xticklabels(lab, rotation=35, ha="right", fontsize=8.5)
    b.set_ylabel("|quadratic - linear| / statistical error", fontsize=10)
    b.set_title("(b) the shape convention against the statistics", fontsize=10.5)
    for i in range(len(cells)):
        b.text(x[i], r[i] * 1.18, "%.1f" % r[i], ha="center", va="bottom", fontsize=8.5, clip_on=True)
    b.set_ylim(0.10, max(r) * 4.0)
    b.grid(axis="y", alpha=0.25, which="both")

    c = axes[2]
    c.bar(x - 0.17, bshare, width=0.32, color="#7B4FA8", label="background share of the window variance")
    c.bar(x + 0.17, vratio, width=0.32, color="#4C9A5B", label="signal / raw window variance")
    c.axhline(0.5, color="0.35", ls=":", lw=1.0)
    c.set_xticks(x)
    c.set_xticklabels(lab, rotation=35, ha="right", fontsize=8.5)
    c.set_ylim(0.0, 1.18)
    c.set_ylabel("fraction", fontsize=10)
    c.set_title("(c) the background carries most of the variance", fontsize=10.5)
    c.legend(fontsize=8.0, loc="upper center", ncol=1, framealpha=0.95)
    c.grid(axis="y", alpha=0.25)

    fig.suptitle("The psi(2S) background normalization is settled to a few per cent, its shape is not: "
                 "the convention moves the 8.6 mean by up to 8 MeV", fontsize=11.5)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "window_moments.png")
    fig.savefig(p)
    print("wrote", p)
    print("largest |quad-lin| %.2f MeV (cell %s), largest ratio %.1f" % (max(abs(dm)), cells[int(np.argmax(abs(dm)))],
          max(r)))


if __name__ == "__main__":
    main()