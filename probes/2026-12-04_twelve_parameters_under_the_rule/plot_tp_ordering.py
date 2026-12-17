# -*- coding: utf-8 -*-
"""Figure: the two charge orderings of the J/psi pairs, data signal against the model (probe).

Reads tp_ordering.json and tp_dtable_scaled.json; writes figures/2026-12-04_twelve_parameters_under_the_rule/
charge_orderings.png.  Probe-level numbers, not results.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "figures", "2026-12-04_twelve_parameters_under_the_rule")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREEN, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
ETA = ("0-0.6", "0.6-1.2", "1.2-1.8", "1.8-2.4")
LAB = ["%s\n%s" % (ETA[c // 5], "8-15" if c % 5 == 2 else "15-40") for c in CELLS]


def main():
    o = json.load(open(os.path.join(HERE, "tp_ordering.json"), encoding="utf-8"))["rows"]
    t = json.load(open(os.path.join(HERE, "tp_dtable_scaled.json"), encoding="utf-8"))
    x = np.arange(8)
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.6), layout="constrained")
    fig.suptitle("J/psi pairs by charge ordering: the data's signal against the model with the pass weight\n"
                 "D = phi(mu-) - phi(mu+);  D < 0: the two muons bend towards each other.  Probe, CMS 2012 open data, not a result",
                 fontsize=11, color=INK, x=0.01, ha="left")
    # (a) share of D >= 0
    a = ax[0, 0]
    g = lambda k: np.array([r[k] for r in o])
    a.axhline(0.5, color=INK2, lw=0.8)
    a.plot(x - 0.15, g("data_share_before_drop"), "o", mfc=SURF, mec=BLUE, mew=1.6, ms=7, label="data signal, all pairs")
    a.errorbar(x - 0.05, g("data_share_kept"), yerr=g("data_share_kept_error"), fmt="o", color=BLUE, ms=7, lw=1.2, label="data signal, kept under the rule")
    a.plot(x + 0.05, g("model_share_before_pass"), "s", mfc=SURF, mec=ORANGE, mew=1.6, ms=6.5, label="model, before the pass weight")
    a.plot(x + 0.15, g("model_share_kept"), "s", color=ORANGE, ms=6.5, label="model, with the pass weight")
    a.set_ylabel("share of pairs with D >= 0 in the window")
    a.set_ylim(0.45, 0.90)
    a.set_title("(a) Before the drop the data already hold more D >= 0 pairs", loc="left", fontsize=10, color=INK)
    h, l = a.get_legend_handles_labels()
    order = [l.index(k) for k in ("data signal, all pairs", "data signal, kept under the rule", "model, before the pass weight", "model, with the pass weight")]
    a.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=8.5, loc="upper left")
    # (b) kept share per ordering
    b = ax[0, 1]
    dk, mk, ek = np.array([r["data_kept"] for r in o]), np.array([r["model_pass"] for r in o]), np.array([r["data_kept_error"] for r in o])
    b.errorbar(x - 0.12, dk[:, 1], yerr=ek[:, 1], fmt="o", mfc=SURF, mec=BLUE, ecolor=BLUE, mew=1.6, ms=7, lw=1.2, label="data signal, D >= 0")
    b.plot(x - 0.04, mk[:, 1], "s", mfc=SURF, mec=ORANGE, mew=1.6, ms=6.5, label="model (pass map), D >= 0")
    b.errorbar(x + 0.04, dk[:, 0], yerr=ek[:, 0], fmt="o", color=BLUE, ms=7, lw=1.2, label="data signal, D < 0")
    b.plot(x + 0.12, mk[:, 0], "s", color=ORANGE, ms=6.5, label="model (pass map), D < 0")
    b.set_ylabel("share kept (both muons with a global track)")
    b.set_ylim(0.3, 1.02)
    b.set_title("(b) The map loses 1 to 7 points too many D < 0 pairs", loc="left", fontsize=10, color=INK)
    h, l = b.get_legend_handles_labels()
    order = [l.index(k) for k in ("data signal, D >= 0", "model (pass map), D >= 0", "data signal, D < 0", "model (pass map), D < 0")]
    b.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=8.5, loc="lower left")
    for q in (a, b):
        q.set_xticks(x)
        q.set_xticklabels(LAB, fontsize=8.5)
        q.set_xlabel("cell: mean |eta| of the pair, mean pT of the two muons [GeV]")
        q.grid(axis="x", visible=False)
    # (c), (d) the table
    e = np.clip(np.array(t["edges"]), -0.6, 0.6)
    STEP = {"(c)": 0.022, "(d)": 0.11}
    cols = (BLUE, ORANGE, GREEN, INK2)
    for q, cells, ttl in ((ax[1, 0], CELLS[:4], "(c) The weight table, cells with mean |eta| < 1.2"), (ax[1, 1], CELLS[4:], "(d) The weight table, cells with mean |eta| >= 1.2")):
        q.axhline(1.0, color=INK2, lw=0.8)
        q.axvline(0.0, color=GRID, lw=1.0)
        ends = []
        for c, col in zip(cells, cols):
            T = np.array(t["T"][str(c)])
            sig = np.array(t["detail"][str(c)]["signal"])
            show = sig > 0
            lo, hi = np.flatnonzero(show)[0], np.flatnonzero(show)[-1]
            q.stairs(T[lo:hi + 1], e[lo:hi + 2], color=col, lw=2.0, baseline=None)
            q.plot([e[hi + 1] - 0.004], [T[hi]], "o", color=col, ms=5)
            ends.append([T[hi], e[hi + 1], "|eta| %s, pT %s" % (ETA[c // 5], "8-15" if c % 5 == 2 else "15-40"), col])
        gap = 0.055 * (q.get_ylim()[1] - q.get_ylim()[0]) if False else None
        q.set_xlim(-0.52, 0.80)
        ends.sort(key=lambda v: v[0])
        ypos = [v[0] for v in ends]
        step = STEP[ttl[:3]]
        for i in range(1, len(ypos)):                              # labels at least one step apart
            ypos[i] = max(ypos[i], ypos[i - 1] + step)
        for (y0, x0, txt, col), y in zip(ends, ypos):
            q.plot([x0, 0.40, 0.42], [y0, y, y], color=col, lw=0.8)
            q.text(0.43, y, txt, color=INK, fontsize=8.5, va="center")
        q.set_xlabel("signed opening angle D [rad]   (bins that hold signal pairs)")
        q.set_ylabel("weight on the model's pairs")
        q.set_title(ttl, loc="left", fontsize=10, color=INK)
    ax[1, 0].set_ylim(0.8, 1.2)
    ax[1, 1].set_ylim(0.0, 1.9)
    fig.savefig(os.path.join(OUT, "charge_orderings.png"), dpi=170)
    print("written", os.path.join(OUT, "charge_orderings.png"))


if __name__ == "__main__":
    main()
