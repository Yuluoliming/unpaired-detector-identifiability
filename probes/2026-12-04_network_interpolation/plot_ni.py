# -*- coding: utf-8 -*-
"""Figures of the interpolation with the network alone (probe; numbers are not results).

Reads ni_fit_results.json and ni_fit_curves.npz; writes to figures/2026-12-04_network_interpolation/
  interpolation_spectra.png   the two held-out regions: data against three predictions, templates fixed
  interpolation_summary.png   what the data still ask of each prediction: a shift of the peak and a stretch of the width
  width_by_cell.png           the stretch cell by cell
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_heldout_interpolation"))
import ho_common as H  # noqa: E402

FIG = os.path.join(ROOT, "figures", "2026-12-04_network_interpolation")
BLUE, ORANGE, GREEN, MUTE, SURF, INK, INK2, GRID, BAND = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#e9e8e3"
R = json.load(open(os.path.join(HERE, "ni_fit_results.json"), encoding="utf-8"))
C = R["configurations"]
Z = np.load(os.path.join(HERE, "ni_fit_curves.npz"))
INNER, OUTER = (2, 3, 7, 8), (12, 13, 17, 18)


def style(ax, grid="both"):
    ax.set_facecolor(SURF)
    ax.grid(True, axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8.5)


def summed(conf, variant, cells, what):
    ci = C[conf]["index"]
    return sum(Z["%d|%s|%d|%s" % (ci, variant, c, what)] for c in cells)


def data_of(conf, cells):
    ci = C[conf]["index"]
    return sum(Z["%d|os|%d" % (ci, c)] for c in cells)


def spectra():
    rows = (("psi2S", r"$\psi$(2S) region (held out).  Data under the rule: moved to the decay point; pairs that cannot be moved dropped", "pairs per 5 MeV",
             (("psi2S|rule, SS all", "B", MUTE, "kernel alone"), ("psi2S|rule, SS all", "V1p", ORANGE, "kernel + twelve parameters"),
              ("psi2S|rule, SS all", "N", BLUE, "kernel + fields of the network route (solved on a fine grid)"))),
            ("Ups", r"$\Upsilon$ region (held out).  Three lines fitted together", "pairs per 20 MeV",
             (("Ups|weighted", "B", MUTE, "kernel alone"), ("Ups|weighted, reference V1", "V1", ORANGE, "kernel + twelve parameters"),
              ("Ups|weighted", "N", BLUE, "kernel + fields of the network route (solved on a fine grid)"))))
    fig = plt.figure(figsize=(12.0, 11.6), layout="constrained")
    fig.patch.set_facecolor(SURF)
    subs = fig.subfigures(2, 1)
    handles = None
    for ri, (reg, title, ylab, series) in enumerate(rows):
        sf = subs[ri]
        sf.patch.set_facecolor(SURF)
        gs = sf.add_gridspec(2, 2, height_ratios=[3, 1.2])
        ed = H.edges(reg)
        xc = 0.5 * (ed[1:] + ed[:-1])
        for gi, (cells, gl) in enumerate(((INNER, r"mean $|\eta|$ of the pair below 1.2 (cells 2, 3, 7, 8)"), (OUTER, r"mean $|\eta|$ of the pair above 1.2 (cells 12, 13, 17, 18)"))):
            a, p = sf.add_subplot(gs[0, gi]), sf.add_subplot(gs[1, gi])
            style(a), style(p)
            d = data_of(series[2][0], cells)
            a.plot(xc, summed(series[2][0], "N", cells, "bkg"), color=INK2, lw=1.0, ls=(0, (4, 3)), label="background of the fit (same-sign pairs times a straight line)")
            chis = []
            for conf, v, col, lab in series:
                mu, var = summed(conf, v, cells, "mu"), summed(conf, v, cells, "var")
                chis.append("%s %.0f" % (lab.split(" (")[0].replace("kernel + ", ""), float(((d - mu) ** 2 / var).sum())))
                a.plot(xc, mu, color=col, lw=2.0 if v == "N" else 1.4, label=lab, zorder=3 if v == "N" else 2)
                p.plot(xc, (d - mu) / np.sqrt(var), color=col, lw=1.5 if v == "N" else 1.1, zorder=3 if v == "N" else 2)
            a.errorbar(xc, d, yerr=np.sqrt(np.maximum(d, 1.0)), fmt="o", ms=2.6, color=INK, elinewidth=0.7, label="data (opposite sign)", zorder=4)
            a.set_title(gl, fontsize=9.5, color=INK, loc="left")
            a.set_ylabel(ylab, fontsize=9, color=INK2)
            a.set_xticklabels([])
            a.set_ylim(0, None)
            p.axhline(0, color=INK2, lw=0.8)
            p.set_ylim(-9, 9)
            p.set_ylabel("(data $-$ model) / error", fontsize=8.5, color=INK2)
            p.set_xlabel("pair mass [GeV]", fontsize=9, color=INK2)
            p.set_title(r"$\chi^2$ over %d bins:  " % xc.size + ",  ".join(chis), fontsize=8.4, color=INK2, loc="left")
            if handles is None:
                handles = a.get_legend_handles_labels()
        sf.suptitle(title, fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.legend(handles[0], handles[1], loc="outside lower center", ncol=3, fontsize=8.6, frameon=False)
    fig.suptitle(r"The fields fixed by J/$\psi$ and Z predict the spectra of the resonances in between (templates fixed: no shift, no stretch; probe, numbers are not results)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    out = os.path.join(FIG, "interpolation_spectra.png")
    fig.savefig(out, dpi=140, facecolor=SURF)
    print(out)


def all_cells():
    """One view of the four regions with every cell summed (the fits are made cell by cell; the sum is for display)."""
    onia, zc = INNER + OUTER, (4, 8, 9, 13, 14)
    rows = ((r"Held out: not used to fix the fields",
             (("psi2S", r"$\psi$(2S), data under the rule", "pairs per 5 MeV", onia,
               (("psi2S|rule, SS all", "B"), ("psi2S|rule, SS all", "V1p"), ("psi2S|rule, SS all", "N"))),
              ("Ups", r"$\Upsilon$(1S), (2S), (3S), fitted together", "pairs per 20 MeV", onia,
               (("Ups|weighted", "B"), ("Ups|weighted, reference V1", "V1"), ("Ups|weighted", "N"))))),
            (r"Used in training: the fields were fixed on these two (rows of mean mass and variance, not these spectra)",
             (("Jpsi", r"J/$\psi$, data under the rule", "pairs per 5 MeV", onia,
               (("Jpsi|rule, SS all", "B"), ("Jpsi|rule, SS all", "V1p"), ("Jpsi|rule, SS all", "N"))),
              ("Z", "Z", "pairs per 0.5 GeV", zc, (("Z", "B"), ("Z", "V1"), ("Z", "N"))))))
    look = {"B": (MUTE, 1.4, "kernel alone"), "V1": (ORANGE, 1.4, "kernel + twelve parameters"), "V1p": (ORANGE, 1.4, "kernel + twelve parameters"),
            "N": (BLUE, 2.0, "kernel + fields of the network route (solved on a fine grid)")}
    fig = plt.figure(figsize=(12.0, 11.6), layout="constrained")
    fig.patch.set_facecolor(SURF)
    subs = fig.subfigures(2, 1)
    handles = None
    for sf, (rowtitle, regs) in zip(subs, rows):
        sf.patch.set_facecolor(SURF)
        gs = sf.add_gridspec(2, 2, height_ratios=[3, 1.2])
        for gi, (reg, title, ylab, cells, series) in enumerate(regs):
            ed = H.edges(reg)
            xc = 0.5 * (ed[1:] + ed[:-1])
            a, p = sf.add_subplot(gs[0, gi]), sf.add_subplot(gs[1, gi])
            style(a), style(p)
            d = data_of(series[2][0], cells)
            a.plot(xc, summed(series[2][0], "N", cells, "bkg"), color=INK2, lw=1.0, ls=(0, (4, 3)), label="background of the fit (same-sign pairs times a straight line)")
            chis = []
            for conf, v in series:
                col, lw, lab = look[v]
                mu, var = summed(conf, v, cells, "mu"), summed(conf, v, cells, "var")
                chis.append("%s %.0f" % (lab.split(" (")[0].replace("kernel + ", ""), float(((d - mu) ** 2 / var).sum())))
                a.plot(xc, mu, color=col, lw=lw, label=lab, zorder=3 if v == "N" else 2)
                p.plot(xc, (d - mu) / np.sqrt(var), color=col, lw=1.5 if v == "N" else 1.1, zorder=3 if v == "N" else 2)
            a.errorbar(xc, d, yerr=np.sqrt(np.maximum(d, 1.0)), fmt="o", ms=2.6, color=INK, elinewidth=0.7, label="data (opposite sign)", zorder=4)
            a.set_title("%s  (all %d cells summed)" % (title, len(cells)), fontsize=9.5, color=INK, loc="left")
            a.set_ylabel(ylab, fontsize=9, color=INK2)
            a.set_xticklabels([])
            a.set_ylim(0, None)
            p.axhline(0, color=INK2, lw=0.8)
            lim = 9 if reg in ("psi2S", "Ups") else 30
            p.set_ylim(-lim, lim)
            p.set_ylabel("(data $-$ model) / error", fontsize=8.5, color=INK2)
            p.set_xlabel("pair mass [GeV]", fontsize=9, color=INK2)
            p.set_title(r"$\chi^2$ over %d bins:  " % xc.size + ",  ".join(chis), fontsize=8.4, color=INK2, loc="left")
            if handles is None:
                handles = a.get_legend_handles_labels()
        sf.suptitle(rowtitle, fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.legend(handles[0], handles[1], loc="outside lower center", ncol=3, fontsize=8.6, frameon=False)
    fig.suptitle("All cells together: data against three predictions (templates fixed: no shift, no stretch; probe, numbers are not results)\n"
                 "'under the rule': each muon's direction moved to the decay point, pairs that cannot be moved dropped",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    out = os.path.join(FIG, "interpolation_all_cells.png")
    fig.savefig(out, dpi=140, facecolor=SURF)
    print(out)


REG = (("J/$\\psi$", "used in training", "Jpsi|rule, SS all", "V1p", "Jpsi|rule, SS all"), ("$\\psi$(2S)", "held out", "psi2S|rule, SS all", "V1p", "psi2S|rule, SS all"),
       ("$\\Upsilon$ (three lines)", "held out", "Ups|weighted", "V1", "Ups|weighted, reference V1"), ("Z", "used in training", "Z", "V1", "Z"))


def val(conf, v, key):
    c = C[conf]["variants"][v][key]
    return c["mean"], c["err"]


def summary():
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.6), layout="constrained")
    fig.patch.set_facecolor(SURF)
    x = np.arange(4)
    for a in ax:
        style(a, "y")
        for k in (1, 2):
            a.axvspan(k - 0.5, k + 0.5, color=BAND, lw=0, zorder=0)
        a.set_xlim(-0.62, 3.62)
        a.set_xticks(x)
        a.set_xticklabels(["%s\n%s" % (r[0], r[1]) for r in REG], fontsize=8.5)
    # ---- the shift of the peak
    a = ax[0]
    a.axhline(0, color=INK2, lw=0.9)
    for dx, col, lab, pick in ((-0.09, ORANGE, "kernel + twelve parameters", lambda r: (r[4], r[3])), (+0.09, BLUE, "kernel + fields of the network route", lambda r: (r[2], "N"))):
        m, e = zip(*[val(*pick(r), "combined_delta1e4") for r in REG])
        a.errorbar(x + dx, m, yerr=e, fmt="o", ms=6, color=col, elinewidth=1.6, label=lab, zorder=3)
        for xi, mi in zip(x + dx, m):
            a.annotate("%+.2f" % mi, (xi, mi), textcoords="offset points", xytext=(-7 if dx < 0 else 7, 8 if abs(mi) < 0.1 else 0),
                       ha="right" if dx < 0 else "left", va="center", fontsize=7.8, color=INK2)
    b = [val(r[2], "B", "combined_delta1e4")[0] for r in REG]
    a.text(0.02, 0.03, "kernel alone (off scale): " + ", ".join("%+.1f" % v for v in b), transform=a.transAxes, fontsize=8, color=INK2)
    a.set_ylim(-1.2, 2.2)
    a.set_ylabel("shift of the peak the data still ask for, $\\delta$  [$10^{-4}$]", fontsize=9, color=INK2)
    a.set_title("Peak position: 0 means the prediction is right", fontsize=10, color=INK, loc="left")
    a.legend(fontsize=8.2, frameon=False, loc="upper left")
    # ---- the stretch of the width
    a = ax[1]
    a.axhline(1, color=INK2, lw=0.9)
    for dx, col, lab, pick in ((-0.18, MUTE, "kernel alone", lambda r: (r[2], "B")), (0.0, ORANGE, "kernel + twelve parameters", lambda r: (r[4], r[3])),
                               (+0.18, BLUE, "kernel + fields of the network route", lambda r: (r[2], "N"))):
        m, e = zip(*[val(*pick(r), "combined_s") for r in REG])
        a.errorbar(x + dx, m, yerr=e, fmt="o", ms=6, color=col, elinewidth=1.6, label=lab, zorder=3)
        for xi, mi in zip(x + dx, m):
            a.annotate("%.3f" % mi, (xi, mi), textcoords="offset points", xytext=(0, 8 if mi > 1 else -12), ha="center", fontsize=7.6, color=INK2)
    a.set_ylim(0.93, 1.135)
    a.set_ylabel("stretch of the width the data still ask for, $s$", fontsize=9, color=INK2)
    a.set_title("Width: 1 means the prediction is right", fontsize=10, color=INK, loc="left")
    a.legend(fontsize=8.2, frameon=False, loc="upper right", ncol=1)
    # ---- the window in which the network's width field was trained
    a = ax[2]
    a.axhline(1, color=INK2, lw=0.9)
    wins = (("N15", "1.5 $\\sigma_{68}$"), ("N", "2 $\\sigma_{68}$ (main)"), ("N25", "2.5 $\\sigma_{68}$"), ("Nfz", "frozen $\\pm$150 MeV"))
    for wi, (v, lab) in enumerate(wins):
        m, e = zip(*[val(r[2], v, "combined_s") for r in REG])
        dx = (wi - 1.5) * 0.14
        main = v == "N"
        a.errorbar(x + dx, m, yerr=e, fmt="o", ms=6 if main else 5, color=BLUE, mfc=BLUE if main else SURF, mew=1.4, elinewidth=1.4, label=lab, zorder=3)
    a.set_ylim(0.955, 1.02)
    a.set_ylabel("stretch of the width, $s$ (fields of the network route)", fontsize=9, color=INK2)
    a.set_title("Network route: window used to fix $K$ (width)", fontsize=10, color=INK, loc="left")
    a.legend(fontsize=8.2, frameon=False, loc="lower left", ncol=2, title="left to right in each group", title_fontsize=7.8)
    fig.suptitle("Fits of the spectra with the templates free to shift and stretch (shaded: the two resonances not used in training; error bars: statistical; probe)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    out = os.path.join(FIG, "interpolation_summary.png")
    fig.savefig(out, dpi=140, facecolor=SURF)
    print(out)


def by_cell():
    fig, ax = plt.subplots(1, 4, figsize=(13.6, 4.3), layout="constrained", sharey=True, gridspec_kw={"width_ratios": [8, 8, 8, 5]})
    fig.patch.set_facecolor(SURF)
    eta = {0: "0-0.6", 1: "0.6-1.2", 2: "1.2-1.8", 3: "1.8-2.4"}
    for a, r in zip(ax, REG):
        style(a, "y")
        a.axhline(1, color=INK2, lw=0.9)
        cells = [c for c in C[r[2]]["variants"]["N"]["cells"]]
        x = np.arange(len(cells))
        for dx, col, lab, conf, v in ((-0.13, ORANGE, "kernel + twelve parameters", r[4], r[3]), (+0.13, BLUE, "kernel + fields of the network route", r[2], "N")):
            cc = C[conf]["variants"][v]["cells"]
            s = np.array([cc[c]["s"] for c in cells])
            e = np.array([cc[c]["err_s"] if cc[c]["err_s"] is not None else np.nan for c in cells], dtype=float)
            bad = np.array([bool(cc[c]["at_bound"]) or not np.isfinite(ee) for c, ee in zip(cells, e)])
            a.errorbar((x + dx)[~bad], s[~bad], yerr=e[~bad], fmt="o", ms=5, color=col, elinewidth=1.4, label=lab, zorder=3)
        lab = []
        for c in cells:
            c = int(c)
            pt = {2: "8-15", 3: "15-40", 4: "40-200"}[c % 5]
            lab.append("%s\n%s" % (eta[c // 5], pt))
        a.set_xticks(x)
        a.set_xticklabels(lab, fontsize=7.2)
        a.set_xlim(-0.6, len(cells) - 0.4)
        a.set_ylim(0.90, 1.08)
        a.set_title("%s  (%s)" % (r[0], r[1]), fontsize=9.8, color=INK, loc="left")
        if r[0].startswith("$\\psi"):
            a.text(0.98, 0.03, "two cells at a bound of the fit: not shown", transform=a.transAxes, fontsize=7.6, color=INK2, ha="right")
    ax[0].set_ylabel("stretch of the width the data still ask for, $s$", fontsize=9, color=INK2)
    ax[0].legend(fontsize=8.2, frameon=False, loc="upper left")
    fig.supxlabel("cell: mean $|\\eta|$ of the two muons (upper line) and their mean $p_T$ in GeV (lower line)", fontsize=8.8, color=INK2)
    fig.suptitle("The same fits cell by cell: the width (1 means the prediction is right; error bars: statistical; probe)", fontsize=10.5, color=INK, x=0.01, ha="left")
    out = os.path.join(FIG, "width_by_cell.png")
    fig.savefig(out, dpi=140, facecolor=SURF)
    print(out)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    all_cells()
    spectra()
    summary()
    by_cell()
