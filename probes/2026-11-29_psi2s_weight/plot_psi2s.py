"""Figure for the first pass of the psi(2S) weight.

(a) the window's background from the same-sign template and from the two sidebands, per cell;
(b) the window's composition: signal and background per cell, the four cells where the two estimates agree marked.

Reads psi2s_weight.json only.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-11-29_psi2s_weight")
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
IETA = {2: 1, 3: 2, 7: 1, 8: 2, 12: 1, 13: 2, 17: 1, 18: 2}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    r = json.load(open(os.path.join(HERE, "psi2s_weight.json"), encoding="utf-8"))
    cells = [c for c in CELLS if str(c) in r["cells"]]
    B = np.array([r["cells"][str(c)]["B"] for c in cells])
    Bh = np.array([r["cells"][str(c)]["B_half_bands"] for c in cells])
    sig = np.array([r["cells"][str(c)]["signal"] for c in cells])
    share = B / (B + sig)
    agree = np.abs(B - Bh) / Bh < 0.10

    os.makedirs(FIG, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13.4, 5.0))
    x = np.arange(len(cells))
    w = 0.38
    ax[0].bar(x - w / 2, B, w, color="#2a6fbb", label="same-sign template (k linear)")
    ax[0].bar(x + w / 2, Bh, w, color="#e07b39", label="two sidebands, straight line")
    for i, c in enumerate(cells):
        d = (B[i] - Bh[i]) / Bh[i]
        ax[0].text(i, max(B[i], Bh[i]) * 1.05, "template %+.0f%%" % (100 * d), ha="center", fontsize=8.5,
                   color="#b03030" if abs(d) > 0.10 else "#2a6fbb")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(["cell %d\n|eta| %.1f-%.1f" % (c, 0.6 * (IETA[c] - 1), 0.6 * IETA[c]) for c in cells],
                          fontsize=8.5)
    ax[0].set_ylabel("background pairs in the window")
    ax[0].set_title("(a) template and sidebands, per cell")
    ax[0].legend(frameon=False, fontsize=9)
    ax[0].grid(axis="y", alpha=0.3)

    ax[1].bar(x, sig, 0.6, color="#2a6fbb", label="signal (template total)")
    ax[1].bar(x, B, 0.6, bottom=sig, color="#e07b39", label="background (template)")
    for i, c in enumerate(cells):
        ax[1].text(i, (sig[i] + B[i]) * 1.02, "%.0f%%" % (100 * share[i]), ha="center", fontsize=9)
        if not agree[i]:
            ax[1].plot([i - 0.32, i + 0.32], [(sig[i] + B[i]) * 0.90] * 2, color="#b03030", lw=2.0)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(["cell %d" % c for c in cells], fontsize=9)
    ax[1].set_ylabel("pairs above the trigger steps in the window")
    ax[1].set_title("(b) background share of the window")
    ax[1].legend(frameon=False, fontsize=9)
    ax[1].grid(axis="y", alpha=0.3)

    fig.suptitle("The psi(2S) weight: the window's background is not settled in four of the eight cells", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(FIG, "weight_first_pass.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
