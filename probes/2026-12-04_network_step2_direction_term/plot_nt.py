# -*- coding: utf-8 -*-
"""Figures of the probe 2026-12-04_network_step2_direction_term (reads the stored json files only).
usage: python -B plot_nt.py [data] [closed] [ten] -> ../../figures/2026-12-04_network_step2_direction_term/*.png
       NT_PLOT_TAG=_smoke reads the smoke files (a dry run of the script; those figures are not kept)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
TAG = os.environ.get("NT_PLOT_TAG", "")
OUT = os.path.join(os.path.dirname(PROBES), "figures", "2026-12-04_network_step2_direction_term" + TAG)
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREEN, VIOLET, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#9a5fd0", "#8a8984"
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
load = lambda n: json.load(open(os.path.join(HERE, n.replace(".json", TAG + ".json")), encoding="utf-8"))
RECORD = os.path.join(PROBES, "2026-12-03_decay_point_selection", "ds_apply%s.json" % TAG)
ETA = np.array([-2.1, -1.5, -0.9, -0.3, 0.3, 0.9, 1.5, 2.1])
INNER = [2, 3, 4, 5]
WIN = (("n1.5", "1.5 σ68"), ("n2.0", "2 σ68"), ("n2.5", "2.5 σ68"), ("frozen", "frozen\n±150 MeV"))
K = lambda s: np.array(s["est"])[16:24]
KS = lambda s: np.array(s["sd"])[16:24]
title = lambda a, t: a.set_title(t, loc="left", fontsize=9.5, color=INK)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print("wrote", p)


def fig_data():
    A, D = load("nt_ka.json"), load("nt_data.json")
    rec = json.load(open(RECORD, encoding="utf-8"))["runs"]
    R = D["runs"]
    wins = [(k, lab) for k, lab in WIN if "main_%s" % k in R]
    fig, ax = plt.subplots(2, 2, figsize=(13.6, 9.0))

    # (a) what is written in: the direction noise of a pair
    a = ax[0, 0]
    bars = (("kernel_own", "kernel as it is", MUTE), ("counted_twice", "term added on top\n(direction counted twice)", VIOLET), ("written_in", "written in: kernel's own\nshrunk, then the term", BLUE))
    ticks = []
    for i, (res, lab) in enumerate((("J", "J/ψ pairs"), ("Z", "Z pairs"))):
        dn = A["pool"][res]["direction_noise"]
        for j, (key, _, col) in enumerate(bars):
            x = i * 4.0 + j
            a.bar(x, dn[key], width=0.82, color=col, lw=0)
            a.annotate("%.3f" % dn[key], (x, dn[key]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ticks.append("%s\n(the kernel's own part times %.2f on average)" % (lab, dn["split_factor_weighted_mean"]))
    line = a.axhline(1.0, color=INK2, lw=0.8, ls="--")
    a.set_xticks([1.0, 5.0])
    a.set_xticklabels(ticks, fontsize=8.5)
    a.tick_params(axis="x", length=0)
    a.set_xlim(-0.7, 6.7)
    a.set_ylim(0.0, 1.68)
    a.grid(axis="x", visible=False)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in bars] + [line], labels=[b[1] for b in bars] + ["the full simulation's total\n(from the map)"],
             loc="upper left", frameon=False, fontsize=7.8, ncol=2, handlelength=1.3, columnspacing=1.6)
    a.set_ylabel("spread of the opening angle's error in φ\n[units of the full simulation's total]")
    title(a, "(a) the kernel already carries the simulation's total direction spread;\nthe term goes in by splitting it, not by adding to it")

    # (b) the J/psi group rows, per window
    b = ax[0, 1]
    xs = np.arange(len(wins))
    r_v = [rec["eps_%s" % k]["chi2"][1][2] for k, _ in wins]
    m_v = [R["main_%s" % k]["chi2"][1][2] for k, _ in wins]
    nrow = [R["main_%s" % k]["info"][1]["groups_used"] for k, _ in wins]
    b.bar(xs - 0.2, r_v, width=0.38, color=MUTE, lw=0, label="model of record (no term)")
    b.bar(xs + 0.2, m_v, width=0.38, color=BLUE, lw=0, label="term written in")
    for x, v in zip(xs - 0.2, r_v):
        b.annotate("%.0f" % v, (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    for x, v in zip(xs + 0.2, m_v):
        b.annotate("%.0f" % v, (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    for k, (x, n) in enumerate(zip(xs, nrow)):
        b.plot([x - 0.42, x + 0.42], [n, n], color=INK, lw=1.2, label="number of rows" if k == 0 else None)
    try:                                                     # the yardstick: the closed world with the term in the fit and noise of the data's size
        W = load("nt_closed.json")["worlds"]
        rep = [W[k]["J"]["chi2"][2] for k in W if k.startswith("W1 seed")]
        i2 = [k for k, _ in wins].index("n2.0")
        b.plot([xs[i2] + 0.2] * len(rep), rep, "D", color=GREEN, ms=5.5, mec=SURF, mew=0.7, zorder=5,
               label="closed world, term in the fit, noise of the data's size\n(%d replicas, 2 σ68 only)" % len(rep))
    except (OSError, ValueError, KeyError):
        pass
    b.set_yscale("log")
    b.set_ylim(20, 9000)
    b.set_xticks(xs)
    b.set_xticklabels([lab for _, lab in wins])
    b.grid(axis="x", visible=False)
    b.legend(loc="upper left", frameon=False, fontsize=7.8, ncol=2, columnspacing=1.4)
    b.set_xlabel("mass window of the group rows")
    b.set_ylabel("χ² of the J/ψ group variance rows")
    ratio = [m_ / r_ for m_, r_ in zip(m_v, r_v)]
    title(b, "(b) J/ψ, width of the peak per charge ordering: χ² falls to %.0f%%–%.0f%% of the record's;\nit stays above the level of a closed world where the model is right" % (100 * min(ratio), 100 * max(ratio)))

    # (c) K per eta bin at n = 2
    c = ax[1, 0]
    m = R["main_n2.0"]
    c.plot(ETA, K(rec["eps_n2.0"]), "s--", color=MUTE, ms=5, lw=1.1, mec=SURF, mew=0.6, label="model of record (no term)")
    c.errorbar(ETA, K(m), yerr=KS(m), fmt="o-", color=BLUE, ms=5.5, lw=1.6, mec=SURF, mew=0.6, elinewidth=1.0, capsize=2.5, label="term written in (main)", zorder=4)
    for key, lab, col, mk, dx in (("control_n2.0", "control: only the kernel's own random part turns it", ORANGE, "D", 0.07), ("no_split_n2.0", "control: term added on top (no split)", VIOLET, "^", -0.07)):
        if key in R:
            c.plot(ETA + dx, K(R[key]), mk, color=col, ms=4.5, mec=SURF, mew=0.5, label=lab, zorder=5)
    c.set_xticks(ETA)
    c.set_xlabel("η bin of the muon (centre)")
    c.set_ylabel("K: extra relative smearing of the data over the kernel")
    c.legend(loc="upper center", frameon=False, fontsize=7.8)
    c.set_ylim(0.055, 0.165)
    title(c, "(c) resolution stretch K, window 2 σ68: lower by %.4f on average\nfor |η| < 1.2 (bars: posterior error)" % (K(rec["eps_n2.0"])[INNER].mean() - K(m)[INNER].mean()))

    # (d) K inner four against the window
    d = ax[1, 1]
    kr = [K(rec["eps_%s" % k])[INNER].mean() for k, _ in wins]
    km = [K(R["main_%s" % k])[INNER].mean() for k, _ in wins]
    em = [np.sqrt(np.mean(KS(R["main_%s" % k])[INNER] ** 2)) / 2.0 for k, _ in wins]
    d.plot(xs, kr, "s--", color=MUTE, ms=5.5, lw=1.1, mec=SURF, mew=0.6, label="model of record (no term)")
    d.errorbar(xs, km, yerr=em, fmt="o-", color=BLUE, ms=6, lw=1.6, mec=SURF, mew=0.6, elinewidth=1.0, capsize=2.5, label="term written in (main)")
    d.set_xticks(xs)                                         # the numbers go under the ticks: no label on a line or an error bar
    d.set_xticklabels(["%s\n%.4f → %.4f" % (lab.replace("\n", " "), vr, vm) for (_, lab), vr, vm in zip(wins, kr, km)])
    d.set_xlim(-0.4, len(wins) - 0.6)
    d.grid(axis="x", visible=False)
    d.set_xlabel("mass window of the group rows   (below each: record → term written in)")
    d.set_ylabel("K averaged over the four bins with |η| < 1.2")
    d.legend(loc="upper left", frameon=False, fontsize=8)
    i15, i25 = [k for k, _ in wins].index("n1.5"), [k for k, _ in wins].index("n2.5")
    title(d, "(d) K still grows with the window: +%.4f from 1.5 to 2.5 σ68 (record: +%.4f)\n(bars: posterior error of the average, bins taken as independent)"
          % (km[i25] - km[i15], kr[i25] - kr[i15]))
    fig.tight_layout(h_pad=2.2, w_pad=2.2)
    save(fig, "direction_term_written_in.png")


def fig_closed():
    C = load("nt_closed.json")
    W = C["worlds"]
    fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.7), gridspec_kw={"width_ratios": [1.1, 1.0, 0.95]}, layout="constrained")

    # (a) K per eta bin
    a = ax[0]
    tr = np.array(W["W1"]["truth"])[16:24]
    a.plot(ETA, tr, "-", color=INK, lw=1.0, label="truth of the closed world")
    for key, lab, col, mk, dx in (("W0", "no term anywhere", MUTE, "s", -0.09), ("W1", "term in the world and in the fit", BLUE, "o", 0.0), ("W2", "term in the world, fit without it", ORANGE, "D", 0.09)):
        a.errorbar(ETA + dx, K(W[key]), yerr=KS(W[key]), fmt=mk, color=col, ms=5, mec=SURF, mew=0.6, elinewidth=0.9, capsize=2, label=lab, zorder=4)
    a.set_xticks(ETA)
    a.set_xlabel("η bin of the muon (centre)")
    a.set_ylabel("K recovered (no noise; bars: posterior error)")
    a.legend(loc="upper center", frameon=False, fontsize=8)
    lo, hi = min(tr.min(), K(W["W1"]).min(), K(W["W2"]).min()), max(tr.max(), K(W["W2"]).max())
    a.set_ylim(lo - 0.006, hi + 0.012)
    title(a, "(a) a fit without the term on a world that has it\nreads K high by %.4f for |η| < 1.2" % (K(W["W2"])[INNER].mean() - K(W["W1"])[INNER].mean()))

    # (b) the symptom: asymmetry and split, closed world against the data
    b = ax[1]
    A = load("nt_ka.json")["forward_at_the_fields_of_record"]["off"]["J"]
    items = [("data, fit without the term\n(model of record)", A["asymmetry"], A["split_MeV"], A["split_error_MeV"], INK),
             ("closed world with the term,\nfit without it", W["W2"]["J"]["asymmetry"], W["W2"]["J"]["split_MeV"], W["W2"]["J"]["split_error_MeV"], ORANGE),
             ("closed world with the term,\nterm in the fit", W["W1"]["J"]["asymmetry"], W["W1"]["J"]["split_MeV"], W["W1"]["J"]["split_error_MeV"], BLUE)]
    try:                                                     # the data with the term written in, once the data stage has run
        Jm = load("nt_data.json")["runs"]["main_n2.0"]["J"]
        items.insert(1, ("data, term written in", Jm["asymmetry"], Jm["split_MeV"], Jm["split_error_MeV"], INK))
    except (OSError, KeyError):
        pass
    for k, (lab, asy, sp, spe, col) in enumerate(items):
        y = len(items) - 1 - k
        b.barh(y, asy, height=0.5, color=col, lw=0)
        b.annotate("%+.4f      peak difference %+.2f ± %.2f MeV" % (asy, sp, spe), (max(asy, 0.0), y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    b.axvline(0.0, color=INK2, lw=0.6)
    b.set_yticks(range(len(items)))
    b.set_yticklabels([it[0] for it in items][::-1], fontsize=8)
    b.set_xlim(-0.03, 0.4)
    b.set_xticks([0.0, 0.05, 0.1, 0.15])
    b.set_ylim(-0.6, len(items) - 0.4)
    b.grid(axis="y", visible=False)
    b.set_xlabel("ln( variance ratio data/model, μ⁻ one φ bin above  ÷  one below )\npeak difference: mean mass residual, μ⁻ one φ bin above minus one below")
    title(b, "(b) the closed world reproduces the data's symptom\nwhen the fit leaves the term out (window 2 σ68)")

    # (c) pulls of the noise replicas
    c = ax[2]
    noisy = [W[k] for k in W if k.startswith("W1 seed")]
    rng = np.random.default_rng(1)
    for i, (lab, sl, col) in enumerate((("scale", slice(0, 8), BLUE), ("K", slice(16, 24), ORANGE), ("L", slice(24, 32), GREEN))):
        v = np.array([p for r in noisy for p in r["pull"][sl]])
        c.plot(i + rng.uniform(-0.16, 0.16, v.size), v, "o", color=col, ms=4.5, mec=SURF, mew=0.5)
        c.annotate("rms %.2f" % np.sqrt(np.mean(v ** 2)), (i, 3.25), ha="center", fontsize=8.5, color=INK)
    c.axhspan(-1.0, 1.0, color=BAND, zorder=0)
    c.axhline(0.0, color=INK2, lw=0.6)
    c.set_xticks([0, 1, 2])
    c.set_xticklabels(["scale", "K", "L"])
    c.set_xlim(-0.6, 2.6)
    c.set_ylim(-3.6, 3.8)
    c.grid(axis="x", visible=False)
    c.set_ylabel("(estimate − truth) / posterior error")
    title(c, "(c) %d noise replicas of the data's size,\n8 η bins each (grey: ±1)" % len(noisy))
    save(fig, "closed_world.png")


def fig_ten():
    T = load("nt_ten.json")
    D = T["data"]["points"]
    old = json.load(open(os.path.join(PROBES, "2026-12-04_fullsim_direction_curvature", "fd_tenpoints.json"), encoding="utf-8"))
    names = (("main, fields of record", BLUE, "o", "term written in (main)"), ("control, fields of record", ORANGE, "s", "control: only the kernel's own random part"),
             ("no split, fields of record", VIOLET, "^", "control: term added on top (no split)"))
    fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.7), gridspec_kw={"width_ratios": [1.0, 1.0, 0.92]}, layout="constrained")
    for i, (a, key, ttl) in enumerate(zip(ax[:2], ("chi2_inner_class", "chi2_outer_class"), ("(a) outermost muon |η| < 0.6", "(b) outermost muon |η| 0.6–1.2"))):
        sl = slice(5 * i, 5 * i + 5)
        off = old["model"]["off"]["points"][sl]
        a.plot([p["mean_abs_w"] for p in off], [p["R"] for p in off], "--", color=INK2, lw=1.1, label="model of record, no term (χ² %.0f)" % old["model"]["off"][key])
        for name, col, mk, lab in names:
            pts = T["model"][name]["points"][sl]
            a.plot([p["mean_abs_w"] for p in pts], [p["R"] for p in pts], "-", color=col, lw=1.6, marker=mk, ms=5.0, mec=SURF, mew=0.6, label="%s (χ² %.1f)" % (lab, T["model"][name][key]))
        a.errorbar([p["mean_abs_w"] for p in D[sl]], [p["R"] for p in D[sl]], yerr=[p["R_error"] for p in D[sl]], fmt="o", color=INK, ms=4.8, capsize=2.5, elinewidth=1.0, zorder=5, label="data")
        a.axhline(1.0, color=INK2, lw=0.6)
        a.set_xlim(0.0, 0.72)
        a.set_ylim(0.95, 1.76)
        a.set_xlabel("mean |w| of the class,   w = (pT₁ + pT₂) sin D / m²   [1/GeV]")
        a.set_ylabel("variance of the mass, D > 0 over D < 0")
        a.legend(loc="upper left", frameon=False, fontsize=7.8, handletextpad=0.4, title="χ² of the data's 5 points against the model", title_fontsize=7.8, alignment="left")
        title(a, ttl)
    c = ax[2]
    one = lambda n: (T["model"][n]["fits"]["one_parameter"]["r_p_cm"], T["model"][n]["fits"]["one_parameter"]["r_p_error_cm"])
    dat = (T["data"]["one_parameter"]["r_p_cm"], T["data"]["one_parameter"]["r_p_error_cm"])
    items = [("data", dat, INK, "o")] + [(lab.replace(": ", ":\n"), one(n), col, mk) for n, col, mk, lab in names]
    if "main, its own solution" in T["model"]:
        items.append(("term written in (main),\nat its own solution", one("main, its own solution"), GREEN, "o"))
    c.axvspan(dat[0] - dat[1], dat[0] + dat[1], color=BAND, zorder=0)
    for k, (lab, (v, e), col, mk) in enumerate(items):
        y = len(items) - 1 - k
        c.errorbar([v], [y], xerr=[e], fmt=mk, color=col, ms=6.5, mec=SURF, mew=0.6, elinewidth=1.2, capsize=3, zorder=4)
        c.annotate("%.2f ± %.2f cm" % (v, e), (v, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK)
    c.set_yticks(range(len(items)))
    c.set_yticklabels([it[0] for it in items][::-1], fontsize=8)
    c.set_ylim(-0.6, len(items) - 0.3)
    c.set_xlim(10.4, 13.4)
    c.grid(axis="y", visible=False)
    c.set_xlabel("one lever arm fitted to the ten points   [cm]")
    title(c, "(c) the same statistic on every source\n(grey: the data's ±1 error)")
    save(fig, "ten_points_written_in.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["data", "closed", "ten"]
    if "data" in which:
        fig_data()
    if "closed" in which:
        fig_closed()
    if "ten" in which:
        fig_ten()
