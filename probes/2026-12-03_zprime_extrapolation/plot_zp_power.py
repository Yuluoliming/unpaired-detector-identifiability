# -*- coding: utf-8 -*-
"""Figure of zp_power.json (probe; not a result).
usage: python -B plot_zp_power.py -> figures/2026-12-03_zprime_extrapolation/zprime_power.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_zprime_extrapolation")
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SEQ = {"0.80": "#a9c8f0", "1.00": "#5b9be3", "1.17": "#2466bd", "1.30": "#0d366b"}      # one hue, light to dark with p
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 9.3, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def main():
    d = json.load(open(os.path.join(HERE, "zp_power.json"), encoding="utf-8"))
    masses = [int(m) for m in d["masses"]]
    x = np.arange(len(masses))
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.45, 1.0]})
    note = {"0.80": "p = 0.8", "1.00": "p = 1  (written into the term table)", "1.17": "p = 1.17  (profiled on Z and J/psi rows)", "1.30": "p = 1.3"}
    for ax, key, title, ylab in ((axs[0], "rms_all", "a  Mass smearing made by the learned phi structure alone", "rms of the field-made relative mass shift (%)"),
                                 (axs[1], "modulation_ptp_both_below_1.2", "b  Peak-to-peak swing of the mean mass with the muon's phi\n    (both muons at |eta| < 1.2)", "peak to peak of the mean mass shift over phi (%)")):
        first = key == "rms_all"
        for p, col in SEQ.items():
            v = [100 * d["masses"][str(m)]["powers"][p][key] for m in masses]
            ax.plot(x, v, color=col, lw=2.0, marker="o", ms=6.5, mfc=col, mec=SURF, mew=1.2, zorder=3)
            ax.annotate(note[p] if first else note[p].split("  ")[0], (x[-1], v[-1]), xytext=(8, 6 if (first and p == "1.17") else 0), textcoords="offset points",
                        va="center", fontsize=8.4, color=INK)
        if first:
            k = [100 * d["masses"][str(m)]["kernel_pass"]["V0_half68_all"] for m in masses]
            ax.plot(x, k, color=INK2, lw=1.3, ls=(0, (4, 3)), marker="s", ms=5, mfc=SURF, mec=INK2, mew=1.3, zorder=2)
            ax.annotate("the kernel's own resolution (68% half-width)", (x[-1], k[-1]), xytext=(8, -9), textcoords="offset points", va="center", fontsize=8.4, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(["%d\n(%.0f)" % (m, d["masses"][str(m)]["median_muon_pt"]) for m in masses])
        ax.set_xlabel("mass of the Z-prime in GeV   (median muon pT in GeV)")
        ax.set_xlim(-0.25, len(masses) - 1 + (1.75 if first else 0.6))
        ax.set_ylim(0, None)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Extrapolating the charge-odd field q (pT / 45 GeV)^p O(eta, phi) to a Z-prime: the answer hangs on the power p, fixed by muons of 8 to 60 GeV.  Probe; not a result.",
                 x=0.012, ha="left", fontsize=10, color=INK, y=0.985)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.84, bottom=0.17, wspace=0.16)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "zprime_power.png"), dpi=165)
    print("wrote zprime_power.png")


if __name__ == "__main__":
    main()
