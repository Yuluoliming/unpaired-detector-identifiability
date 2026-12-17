# -*- coding: utf-8 -*-
"""Figure of the scale-prior probe: the closed world (old prior, wide prior, what the prior of L does) and the data.

Reads sp_closed.json, sp_bias.json, sp_data.json; writes figures/2026-12-04_scale_prior/scale_prior.png.
Probe; data readings are not results.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures", "2026-12-04_scale_prior")
BLUE, ORANGE, MUTE, SURF, INK, INK2, GRID = "#2a78d6", "#eb6834", "#8a8984", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ETA = -2.1 + 0.6 * np.arange(8)
J = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))


def style(ax, title, ylabel):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.set_xticks(ETA)
    ax.set_xticklabels(["%+.1f" % e for e in ETA])


def series(ax, y, e, color, label, dx):
    ax.errorbar(ETA + dx, y, yerr=e, fmt="o", ms=5, color=color, ecolor=color, elinewidth=1.4, capsize=0, label=label, zorder=3)


def main():
    os.makedirs(FIG, exist_ok=True)
    c, b, d = J("sp_closed.json"), J("sp_bias.json"), J("sp_data.json")
    so, sw = c["fits"]["no noise, old"], c["fits"]["no noise, wide"]
    tr = np.array(so["truth"])
    E, SD = (lambda s: np.array(s["est"])), (lambda s: np.array(s["sd"]))
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained")
    fig.patch.set_facecolor(SURF)
    # closed world: the scale
    a = ax[0, 0]
    style(a, "Closed world, no noise: scale minus truth", "estimate $-$ truth  [$10^{-3}$]")
    a.axhline(0, color=INK2, lw=0.8)
    series(a, 1e3 * (E(so) - tr)[0:8], 1e3 * SD(so)[0:8], MUTE, "old prior of the scale (taken over from version 1)", -0.07)
    series(a, 1e3 * (E(sw) - tr)[0:8], 1e3 * SD(sw)[0:8], BLUE, "the scale's own prior (0 $\\pm$ 2$\\times10^{-3}$ per bin)", +0.07)
    w = b["priors"]["wide"]
    a.plot(ETA + 0.07, 1e3 * np.array(w["by_term_in_errors"]["L"])[0:8] * np.array(w["sd"])[0:8], ls="none", marker="_", ms=16, mew=2.2, color=ORANGE,
           label="computed: what the prior of $L$ alone does", zorder=4)
    a.legend(fontsize=8, frameon=False, loc="upper center")
    # closed world: L
    a = ax[0, 1]
    style(a, "Closed world, no noise: $L$ minus truth", "estimate $-$ truth  [MeV]")
    a.axhline(0, color=INK2, lw=0.8)
    series(a, 1e3 * (E(so) - tr)[24:32], 1e3 * SD(so)[24:32], MUTE, "old prior of the scale", -0.07)
    series(a, 1e3 * (E(sw) - tr)[24:32], 1e3 * SD(sw)[24:32], BLUE, "the scale's own prior", +0.07)
    a.plot(ETA, -1e3 * tr[24:32], ls="none", marker="_", ms=16, mew=1.6, color=INK2, label="$-$truth: where the prior of $L$ (0 $\\pm$ 3 MeV) pulls to", zorder=2)
    a.legend(fontsize=8, frameon=False, loc="upper center")
    # data
    ro, rw = d["runs"]["old_n2.0"], d["runs"]["wide_n2.0"]
    a = ax[1, 0]
    style(a, "Data (probe), window 2 $\\sigma_{68}$: scale", "scale  [$10^{-3}$]")
    series(a, 1e3 * E(ro)[0:8], 1e3 * SD(ro)[0:8], MUTE, "old prior of the scale", -0.07)
    series(a, 1e3 * E(rw)[0:8], 1e3 * SD(rw)[0:8], BLUE, "the scale's own prior", +0.07)
    a.legend(fontsize=8, frameon=False, loc="upper center")
    a.set_xlabel("$\\eta$ of the muon (bins of 0.6)", fontsize=9, color=INK2)
    a = ax[1, 1]
    style(a, "Data (probe), window 2 $\\sigma_{68}$: $L$", "$L$  [MeV]")
    a.axhline(0, color=INK2, lw=0.8)
    series(a, 1e3 * E(ro)[24:32], 1e3 * SD(ro)[24:32], MUTE, "old prior of the scale", -0.07)
    series(a, 1e3 * E(rw)[24:32], 1e3 * SD(rw)[24:32], BLUE, "the scale's own prior", +0.07)
    a.legend(fontsize=8, frameon=False, loc="lower center")
    a.set_xlabel("$\\eta$ of the muon (bins of 0.6)", fontsize=9, color=INK2)
    fig.suptitle("Step two of the network route: the prior of the scale widened (error bars: posterior errors)", fontsize=11, color=INK, x=0.01, ha="left")
    out = os.path.join(FIG, "scale_prior.png")
    fig.savefig(out, dpi=140, facecolor=SURF)
    print(out)


if __name__ == "__main__":
    main()
