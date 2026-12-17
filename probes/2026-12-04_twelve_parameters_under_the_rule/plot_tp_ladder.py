# -*- coding: utf-8 -*-
"""Figure: the ladder of the twelve-parameter fit under the rule (probe).

Reads tp_ladder.json, tp_closure_<name>.json, kbase4.json (when it exists: its "adopted_from" names the rung drawn as
the new baseline) and kbase3.json; writes figures/2026-12-04_twelve_parameters_under_the_rule/ladder.png.
Probe-level numbers, not results.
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
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
SHORT = {"V0": "kbase3", "Va": "rule on the data", "Vb": "+ pass weight", "Vc": "+ direction term", "Vd": "+ model's share", "Ve": "+ opening-angle table",
         "Vf": "tables re-expanded (linear)", "Vq": "second-order form in c, s", "Vg3": "re-expanded at the solution", "Vg4": "re-expanded again",
         "Vzh": "c = s = 0 exactly",
         "Vt": "term, no pass weight", "Ve2": "angle table in 2 bins", "Ves": "symmetric pass map", "Vk": "kept same-sign template", "Vfu": "unscaled side bands", "Vfh": "c and s held"}
MAIN = ("V0", "Va", "Vb", "Vc", "Vd", "Ve", "Vf", "Vq")
CTRL = ("Vt", "Ve2", "Ves", "Vk", "Vfu", "Vfh", "Vg3", "Vg4", "Vzh")
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]


def main():
    L = json.load(open(os.path.join(HERE, "tp_ladder.json"), encoding="utf-8"))
    R = L["rungs"]
    final = "Vf"
    pk = os.path.join(HERE, "kbase4.json")
    if os.path.exists(pk):
        final = json.load(open(pk, encoding="utf-8")).get("adopted_from", final)
    main_r = [n for n in MAIN if n in R]
    ctrl_r = [n for n in CTRL if n in R]
    xs = {n: i for i, n in enumerate(main_r)}
    xs.update({n: len(main_r) + 0.8 + i for i, n in enumerate(ctrl_r)})
    order = main_r + ctrl_r
    fig, ax = plt.subplots(2, 2, figsize=(13.2, 9.0), layout="constrained")
    fig.suptitle("The twelve-parameter fit with the J/psi data under the rule (phi moved to the decay point, pairs that cannot be moved dropped)\n"
                 "One thing added per rung; hollow markers are controls.  Probe, CMS 2012 open data, sandbox numbers, not a result",
                 fontsize=11, color=INK, x=0.01, ha="left")
    # (a) the two kappa
    a = ax[0, 0]
    for k, col, lab in ((1, BLUE, "kappa, |eta| < 1.2"), (7, ORANGE, "kappa, |eta| 1.2 to 2.4")):
        y = [R[n]["theta"][k] for n in main_r]
        e = [R[n]["sigma"][k] for n in main_r]
        a.errorbar([xs[n] for n in main_r], y, yerr=e, fmt="o-", color=col, ms=6, lw=1.6, capsize=0, label=lab)
        a.errorbar([xs[n] for n in ctrl_r], [R[n]["theta"][k] for n in ctrl_r], yerr=[R[n]["sigma"][k] for n in ctrl_r], fmt="o", mfc=SURF, mec=col, ecolor=col, mew=1.6, ms=6, lw=1.2)
    a.axvline(len(main_r) - 0.1, color=GRID, lw=1.2)
    a.set_ylabel("resolution stretch kappa")
    a.set_title("(a) The resolution stretch along the ladder", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=8.5, loc="lower left")
    # (b) J/psi row blocks
    b = ax[0, 1]
    b.axhline(8.0, color=INK2, lw=0.8)
    b.text(len(main_r) - 0.02, 7.6, "expected: 8", color=INK2, fontsize=8.5, va="top", ha="left")
    for key, col, lab in (("J_mean_ss", BLUE, "window mean"), ("J_variance_ss", ORANGE, "window variance"), ("J_charge_ss", GREEN, "charge statistic")):
        b.plot([xs[n] for n in main_r], [R[n][key] for n in main_r], "o-", color=col, ms=6, lw=1.6, label=lab)
        b.plot([xs[n] for n in ctrl_r], [R[n][key] for n in ctrl_r], "o", mfc=SURF, mec=col, mew=1.6, ms=6)
    b.axvline(len(main_r) - 0.1, color=GRID, lw=1.2)
    b.set_ylim(0, 30)
    b.set_ylabel("sum of squared residuals of the 8 J/psi rows")
    b.set_title("(b) The J/psi window rows", loc="left", fontsize=10, color=INK)
    b.legend(frameon=False, fontsize=8.5, loc="upper right")
    for q in (a, b):
        q.axvspan(xs[final] - 0.38, xs[final] + 0.38, color=BAND, lw=0, zorder=0)
        q.text(xs[final], q.get_ylim()[1], "baseline", color=INK2, fontsize=8, ha="center", va="top")
        q.set_xticks([xs[n] for n in order])
        q.set_xticklabels([SHORT[n] for n in order], fontsize=8, rotation=32, ha="right", rotation_mode="anchor")
        q.set_xlim(-0.6, max(xs.values()) + 0.6)
        q.grid(axis="x", visible=False)
    # (c) closure of the linear tables at the solution
    c = ax[1, 0]
    c.axhspan(-0.3, 0.3, color=BAND, lw=0)
    c.axhline(0.0, color=INK2, lw=0.8)
    shown = [n for n in ("Ve", "Vf", "Vg3", final) if os.path.exists(os.path.join(HERE, "tp_closure_%s.json" % n))]
    shown = list(dict.fromkeys(shown))
    cols = {shown[i]: col for i, col in enumerate((ORANGE, MUTE, GREEN, BLUE)[:len(shown)])}
    labs = {"Ve": "linear tables at the first point", "Vf": "linear tables re-expanded, c and s kept", "Vg3": "linear tables re-expanded at the full solution",
            "Vq": "tables at c = s = 0 plus the second-order form (the baseline)"}
    xt, xl = [], []
    for i, n in enumerate(shown):
        cl = json.load(open(os.path.join(HERE, "tp_closure_%s.json" % n), encoding="utf-8"))["cells"]
        pos = 0
        for tag, cells in (("J", ("2", "3", "7", "8", "12", "13", "17", "18")), ("Z", ("4", "8", "9", "13", "14"))):
            v = [cl[tag][cc]["var"]["in_data_errors"] for cc in cells]
            x = pos + np.arange(len(cells)) + (i - (len(shown) - 1) / 2) * 0.19
            c.plot(x, np.clip(v, -4.6, 4.6), "o", color=cols[n], ms=6, label=labs.get(n, n) if tag == "J" else None)
            for xx, vv in zip(x, v):
                if abs(vv) > 4.6:
                    c.annotate("%.1f" % vv, (xx, np.sign(vv) * 4.6), textcoords="offset points", xytext=((-11, 6), (0, 15), (11, 6), (0, 6))[i % 4], ha="center", fontsize=8, color=INK)
            if i == 0:
                xt += list(pos + np.arange(len(cells)))
                xl += ["%s\n%s" % ("J/psi" if tag == "J" else "Z", cc) for cc in cells]
            pos += len(cells) + 1
    c.set_xticks(xt)
    c.set_xticklabels(xl, fontsize=7.6)
    c.set_ylim(-5, 5.4)
    c.set_ylabel("window variance: exact pass - the fit's model\n[data errors]")
    c.set_xlabel("cell")
    c.grid(axis="x", visible=False)
    c.set_title("(c) Does the fit's model hold at its own fitted point?  (band: 0.3 data errors)", loc="left", fontsize=10, color=INK)
    c.legend(frameon=False, fontsize=8.5, loc="upper left")
    # (d) error over prior
    d = ax[1, 1]
    kb3 = json.load(open(os.path.join(os.path.dirname(HERE), "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    P = np.array(kb3["sigma"][:12]) / np.array(kb3["rho"]) if "rho" in kb3 else None
    x = np.arange(12)
    d.axhline(0.316, color=INK2, lw=0.8)
    d.axhline(0.949, color=INK2, lw=0.8)
    d.text(5.45, 0.30, "fixed by the data below this line", color=INK2, fontsize=8, va="top", ha="left")
    d.text(11.5, 0.97, "back to the prior above this line", color=INK2, fontsize=8, va="bottom", ha="right")
    if P is not None:
        d.plot(x - 0.12, np.array(kb3["sigma"][:12]) / P, "o", mfc=SURF, mec=MUTE, mew=1.6, ms=7, label="kbase3 (2026-12-03)")
    d.plot(x + 0.12, R[final]["rho"], "o", color=BLUE, ms=7, label="under the rule (%s)" % SHORT[final])
    d.set_xlim(-0.6, 11.6)
    d.set_yscale("log")
    d.set_ylim(0.015, 1.4)
    d.set_xticks(x)
    d.set_xticklabels([n.replace("kappa", "kap") for n in NAMES], fontsize=8, rotation=40, ha="right")
    d.set_ylabel("statistical error / prior width")
    d.grid(axis="x", visible=False)
    d.set_title("(d) What the data fix: before and after", loc="left", fontsize=10, color=INK)
    d.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.savefig(os.path.join(OUT, "ladder.png"), dpi=170)
    print("written", os.path.join(OUT, "ladder.png"), "final =", final)


if __name__ == "__main__":
    main()
