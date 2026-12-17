# -*- coding: utf-8 -*-
"""Figure of the per-muon map probe: figures/2026-12-03_phi_map/why_not_closed.png (probe; not to be quoted)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-03_phi_map")
os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
NE, NP = 8, 12
PHI_C = -np.pi + (np.arange(NP) + 0.5) * np.pi / 6.0
ETA_C = -2.4 + (np.arange(NE) + 0.5) * 0.6


def style(ax, axis="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def sim_harmonics():
    cmap = np.load(os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    m = cmap.reshape(NE, 6, NP, 8).mean(axis=(1, 3))
    h = lambda n, f: (2.0 / NP) * (m * f(n * PHI_C)[None, :]).sum(axis=1)
    return h(1, np.cos), h(1, np.sin), np.hypot(h(2, np.cos), h(2, np.sin))


def main():
    a = json.load(open(os.path.join(HERE, "map_analysis.json"), encoding="utf-8"))
    sm = json.load(open(os.path.join(HERE, "sim_map_decomp.json"), encoding="utf-8"))
    own = a["against_model_without_map"]
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.2))

    # A: the ladder
    ax = axs[0, 0]
    L = a["ladder"]
    rows = [("nothing", a["F0"]["chi2"] / a["F0"]["ndf"], 0),
            ("the family: c, s in two |η| groups", L["F1 family (c, s of two groups)"]["chi2"] / L["F1 family (c, s of two groups)"]["ndf"], 4),
            ("c, s in four |η| groups", L["F2 four |eta| groups"]["chi2"] / L["F2 four |eta| groups"]["ndf"], 8),
            ("strength of the simulation's map", L["FL strength of the simulation's map"]["chi2"] / L["FL strength of the simulation's map"]["ndf"], 1),
            ("strength + the family", L["FL1 strength and family"]["chi2"] / L["FL1 strength and family"]["ndf"], 5),
            ("strength + four groups", L["FL2 strength and four groups"]["chi2"] / L["FL2 strength and four groups"]["ndf"], 9),
            ("general map per muon (charge, η, φ)", L["F3 general per-muon map"]["chi2"] / L["F3 general per-muon map"]["ndf"], L["F3 general per-muon map"]["rank"])]
    yy = np.arange(len(rows))[::-1]
    ax.barh(yy, [r[1] for r in rows], height=0.5, color=INK2)
    ax.axvline(1.0, color=INK, lw=0.8)
    for y_, (name, v, npar) in zip(yy, rows):
        ax.text(v + 0.07, y_, "%.2f   (%d parameter%s)" % (v, npar, "" if npar == 1 else "s"), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 7.6)
    ax.set_xlabel("χ² per degree of freedom of the Z rows in (η⁺, φ⁺, η⁻, φ⁻)   (%d rows)" % a["n_rows"])
    ax.set_title("What it takes to describe the φ structure of the Z rows", loc="left")
    style(ax, "x")

    # B: how much of a map the layer's form can describe
    ax = axs[0, 1]
    sim = [1 - sm["groups"]["|eta| < 1.2"]["left"]["layer"], 1 - sm["groups"]["|eta| >= 1.2"]["left"]["layer"]]
    dat = [1 - own["O_left_after_layer_form"]["|eta| < 1.2"]["left_after_one_first_harmonic"],
           1 - own["O_left_after_layer_form"]["|eta| >= 1.2"]["left_after_one_first_harmonic"]]
    xx = np.arange(2)
    for off, vals, col, lab in ((-0.17, sim, ORANGE, "the simulation's map (in the kernel)"), (0.17, dat, BLUE, "the data's own map (this probe)")):
        ax.bar(xx + off, [100 * v for v in vals], width=0.3, color=col, label=lab)
        for x_, v in zip(xx + off, vals):
            ax.text(x_, 100 * v + 2, "%.0f%%" % (100 * v), ha="center", fontsize=9, color=INK2)
    ax.set_xticks(xx)
    ax.set_xticklabels(["|η| < 1.2", "|η| ≥ 1.2"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("share of the map's variance described (%)")
    ax.set_title("Share of a map that the family's form can describe", loc="left")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    style(ax, "y")

    # C, D: harmonics of the charge-odd part per eta bin
    c_s, s_s, a2_s = sim_harmonics()
    h = own["odd_harmonics"]
    fam = own["ladder"]["family"]["x"]
    ax = axs[1, 0]
    ax.axhline(0, color=INK2, lw=0.6)
    ax.step([-2.4, -1.2, 1.2, 2.4], [1e3 * fam[2], 1e3 * fam[0], 1e3 * fam[2], 1e3 * fam[2]], where="post", color=AQUA, lw=2,
            label="the family's best fit to the data's own map (one value per |η| group)")
    ax.plot(ETA_C, 1e3 * c_s, "o-", color=ORANGE, lw=2, ms=6, mec=SURF, mew=1.2, label="the simulation's map")
    ax.errorbar(ETA_C, [1e3 * r["cos1"] for r in h], yerr=[1e3 * r["e_cos1"] for r in h], fmt="o-", color=BLUE, lw=2, ms=6, mec=SURF, mew=1.2,
                elinewidth=1.2, label="the data's own map")
    ax.set_ylabel("cos φ amplitude of the charge-odd part (c, 10⁻³)")
    ax.set_ylim(-6.5, 14.5)
    ax.set_title("First harmonic: uniform out to |η| = 1.8, opposite sign beyond", loc="left")
    ax.legend(loc="upper center", frameon=False, fontsize=8.5)
    ax = axs[1, 1]
    ax.plot(ETA_C, 1e3 * a2_s, "o-", color=ORANGE, lw=2, ms=6, mec=SURF, mew=1.2, label="the simulation's map")
    ax.errorbar(ETA_C, [1e3 * r["amp2"] for r in h], yerr=[1e3 * r["e_amp2"] for r in h], fmt="o-", color=BLUE, lw=2, ms=6, mec=SURF, mew=1.2,
                elinewidth=1.2, label="the data's own map")
    ax.set_ylim(0, 14.5)
    ax.set_ylabel("amplitude of the second harmonic (10⁻³)")
    ax.set_title("Second harmonic: not in the family at all", loc="left")
    ax.legend(loc="upper center", frameon=False, fontsize=8.5)
    for ax in axs[1]:
        ax.set_xticks(np.arange(-2.4, 2.41, 0.6))
        ax.set_xlabel("η of the muon")
        style(ax)
    fig.tight_layout(w_pad=2.5, h_pad=2.5)
    fig.savefig(os.path.join(OUT, "why_not_closed.png"), dpi=150)
    print("wrote", os.path.join(OUT, "why_not_closed.png"))


if __name__ == "__main__":
    main()
