# -*- coding: utf-8 -*-
"""Figure of the phi-binned sandbox: figures/2026-12-03_phi_binning/phi_profiles.png (probe; not to be quoted)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_phi_binning")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def main():
    a = json.load(open(os.path.join(HERE, "phi_analysis.json"), encoding="utf-8"))
    prof, per = a["profiles"], a["per_group_chi2"]
    phi = -np.pi + (np.arange(12) + 0.5) * np.pi / 6

    def chi(res, stat, cells, classes):
        c2 = n = 0
        for k, v in per.items():
            r, s, c, cl = k.split("|")
            if r == res and s == stat and int(c) in cells and int(cl) in classes:
                c2, n = c2 + v[0], n + v[1]
        return c2, n

    panels = [("Z class 0 (both |eta|<1.2)", "Z, both muons |η| < 1.2", "Z", "mean", (4, 8, 9, 13, 14), (0,), 1e3, "window mean mass, data − model (MeV)"),
              ("Z class 3 (both |eta|>=1.2)", "Z, both muons |η| ≥ 1.2", "Z", "mean", (4, 8, 9, 13, 14), (3,), 1e3, None),
              ("Z classes 1, 2 (one each)", "Z, one muon on each side of |η| = 1.2", "Z", "mean", (4, 8, 9, 13, 14), (1, 2), 1e3, None),
              ("J/psi cells 2, 3, 7, 8", "J/ψ, pair |η| < 1.2 (cells 2, 3, 7, 8)", "J", "charge", (2, 3, 7, 8), (0,), 1e4, "charge statistic Q, data − model (10⁻⁴ GeV⁻¹)"),
              ("J/psi cells 12, 13, 17, 18", "J/ψ, pair |η| ≥ 1.2 (cells 12, 13, 17, 18)", "J", "charge", (12, 13, 17, 18), (0,), 1e4, None)]
    fig, axs = plt.subplots(2, 3, figsize=(13.0, 7.4))
    for ax, (key, title, res, stat, cells, classes, scale, ylab) in zip(axs.flat, panels):
        p = prof[key]
        y, e, f = (scale * np.array(p[k]) for k in ("data_minus_model", "error", "first_harmonic_fit"))
        ax.axhline(0, color=INK2, lw=0.6)
        xx = np.linspace(-np.pi, np.pi, 200)
        # the fitted first harmonic, drawn through the bin values by its own cos/sin projection
        A = np.stack([np.cos(phi), np.sin(phi)], axis=1)
        co, *_ = np.linalg.lstsq(A, f, rcond=None)
        ax.plot(xx, co[0] * np.cos(xx) + co[1] * np.sin(xx), color=ORANGE, lw=2, solid_capstyle="round",
                label="first harmonic fitted (c, s of the two |η| groups)", zorder=2)
        ax.errorbar(phi, y, yerr=e, fmt="o", ms=6, color=BLUE, mec=SURF, mew=1.2, elinewidth=1.2, capsize=0,
                    label="data − model, each (cell, class) group's own average removed", zorder=3)
        c2, n = chi(res, stat, cells, classes)
        ax.set_title(title, loc="left")
        ax.text(0.99, 0.97, "χ² after the fit: %.0f for %d rows" % (c2, n), transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=8.5)
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax.set_xticklabels(["−π", "−π/2", "0", "π/2", "π"])
        ax.set_xlabel("φ of the positive muon (reconstructed)")
        if ylab:
            ax.set_ylabel(ylab)
        lim = 1.25 * max(np.max(np.abs(y) + e), np.max(np.abs(f)))
        ax.set_ylim(-lim, lim)
        style(ax)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(0.045, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.6)

    # the errors of c and s: phi-binned against the phi-integrated baseline and the prior
    ax = axs[1, 2]
    names = ["c  (|η| < 1.2)", "s  (|η| < 1.2)", "c  (|η| ≥ 1.2)", "s  (|η| ≥ 1.2)"]
    new = np.array(a["fits"]["all mean+charge"]["sigma"])
    old = np.array(a["kbase3"]["sigma_cs"])
    prior = np.array([0.002, 0.002, 0.008, 0.008])
    yy = np.arange(4)[::-1]
    for vals, col, lab in ((prior, AQUA, "prior width"), (old, ORANGE, "error, statistics summed over φ (kbase3)"),
                           (new, BLUE, "error, statistics in 12 φ bins (this probe)")):
        ax.plot(vals, yy, "o", ms=8, color=col, mec=SURF, mew=1.5, label=lab, zorder=3)
    for i in range(4):
        ax.plot([new[i], prior[i]], [yy[i], yy[i]], color=GRID, lw=1.2, zorder=1)
        ax.text(new[i] * 0.82, yy[i], "%.1e" % new[i], ha="right", va="center", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(1.2e-5, 2e-2)
    ax.set_yticks(yy)
    ax.set_yticklabels(names)
    ax.set_ylim(-0.6, 4.6)
    ax.set_xlabel("one standard deviation")
    ax.set_title("Errors of the first-harmonic parameters", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=8, bbox_to_anchor=(0.0, 1.0), handletextpad=0.3)
    style(ax)
    fig.tight_layout(w_pad=2.0, h_pad=2.2, rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(OUT, "phi_profiles.png"), dpi=150)
    print("wrote", os.path.join(OUT, "phi_profiles.png"))


if __name__ == "__main__":
    main()
